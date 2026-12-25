#!/usr/bin/env python3
"""Étalonnage de la crête des puits sulcaux (`surfx pits`) par leur reproductibilité, sur des données réelles.

Deux mesures, pour chaque valeur de `--ridges` :
- entre segmentations : puits de la blanche BOUNTI-19 et de la blanche multi-BOUNTI-43 d'une même séance, appariés
  (plus proches voisins réciproques à moins de `--match-mm`) ; score F1 = 2 × appariés / (n₁ + n₂) ;
- entre séances : puits de deux séances d'un sujet appariés par la correspondance longitudinale (`surfx pits-match`,
  correspondance de `surfx longitudinal`), sur les paires à moins de `--max-weeks` semaines d'écart.

    python3 scripts/pits_repro.py --validation ~/scratch/surfoxide-validation-17 \\
        --pairs ~/scratch/i4-paires.tsv --longitudinal ~/scratch/i4-longitudinal-v2-direct --out ~/scratch/i5-pits-repro
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SURFX = Path(os.environ.get("SURFX", REPO / "target/release/surfx"))
TABLES = ("bounti19", "multibounti43")


def truthy(x):
    return str(x).strip().lower() in ("1", "true", "yes", "oui", "ok")


def stem(sub, ses, hemi):
    sub = sub if sub.startswith("sub-") else f"sub-{sub}"
    ses = ses if ses.startswith("ses-") else f"ses-{ses}"
    return f"{sub}_{ses}_hemi-{hemi}"


def pits(surface, out, ridge):
    js = Path(f"{out}_pits.json")
    if not js.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(SURFX), "pits", str(surface), "--ridge", repr(ridge), "--out", str(out)], check=True,
                       capture_output=True)
    return js


def positions(js):
    return np.array([p["position"] for p in json.loads(Path(js).read_text())["pits"]])


def f1(a, b, limit):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    ab, ba = d.argmin(1), d.argmin(0)
    m = sum(1 for i, j in enumerate(ab) if ba[j] == i and d[i, j] <= limit)
    return 2 * m / (len(a) + len(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True, help="table des paires (hors dépôt)")
    ap.add_argument("--longitudinal", type=Path, required=True, help="sorties du banc I4 (affinage direct)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ridges", type=float, nargs="+", default=[0.001, 0.0022, 0.005, 0.01])
    ap.add_argument("--match-mm", type=float, default=5.0)
    ap.add_argument("--max-weeks", type=float, default=6.0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.pairs) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    hemi = lambda r: r["hemi"].strip().upper()[0]
    # Séances présentes dans les deux tables, et paires courtes.
    sessions = set()
    for r in rows:
        for ses in (r["ses_from"], r["ses_to"]):
            sessions.add((r["subject_id"], ses, hemi(r)))
    v = lambda t, s: a.validation / "surfoxide" / t / f"{s}_white.surf.gii"
    both = sorted(s for s in sessions if all(v(t, stem(*s)).exists() for t in TABLES))
    short = [r for r in rows if float(r["ga_to"]) - float(r["ga_from"]) < a.max_weeks]
    result = {}
    for ridge in a.ridges:
        tag = f"ridge{ridge:g}"

        def seg(s):
            st = stem(*s)
            js = [pits(v(t, st), a.out / tag / t / st, ridge) for t in TABLES]
            p0, p1 = positions(js[0]), positions(js[1])
            return {"session": st, "n": [len(p0), len(p1)], "f1": f1(p0, p1, a.match_mm)}

        def lon(r):
            out = []
            for t in TABLES:
                if not truthy(r.get(f"{t}_ok", "")):
                    continue
                s0, s1 = stem(r["subject_id"], r["ses_from"], hemi(r)), stem(r["subject_id"], r["ses_to"], hemi(r))
                corresp = a.longitudinal / t / f"{s0}_to-{r['ses_to']}_desc-corresp_white.surf.gii"
                if not corresp.exists():
                    continue
                j0 = pits(v(t, s0), a.out / tag / t / s0, ridge)
                j1 = pits(v(t, s1), a.out / tag / t / s1, ridge)
                mj = a.out / tag / t / f"{s0}_to-{r['ses_to']}_match.json"
                subprocess.run([str(SURFX), "pits-match", "--from-pits", str(j0), "--to-pits", str(j1), "--corresp",
                                str(corresp), "--max-mm", repr(a.match_mm), "--out", str(mj)], check=True,
                               capture_output=True)
                m = json.loads(mj.read_text())
                out.append({"table": t, "pair": f"{s0}_to-{r['ses_to']}", "n": [m["n_from"], m["n_to"]],
                            "f1": 2 * m["matched"] / max(m["n_from"] + m["n_to"], 1),
                            "distance_median_mm": m["distance_median_mm"]})
            return out

        with ThreadPoolExecutor(a.jobs) as ex:
            segs = list(ex.map(seg, both))
            lons = [x for xs in ex.map(lon, short) for x in xs]
        result[tag] = {
            "segmentations": {"sessions": len(segs), "f1_median": statistics.median(s["f1"] for s in segs) if segs else None,
                              "pits_median": statistics.median(s["n"][0] for s in segs) if segs else None},
            "sessions": {t: {"pairs": len(ls), "f1_median": statistics.median(x["f1"] for x in ls) if ls else None}
                         for t in TABLES for ls in [[x for x in lons if x["table"] == t]]},
        }
        (a.out / f"{tag}.json").write_text(json.dumps({"segmentations": segs, "sessions": lons}, indent=1))
        print(tag, json.dumps(result[tag], ensure_ascii=False))
    (a.out / "resume.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
