#!/usr/bin/env python3
"""Banc de la sphère conforme (plan d'intégration, I2) : `surfx sphere` sur les blanches conformes d'une validation
(folds 0 à 3 de subjects.csv, chaque table à part) et sur les blanches de l'atlas fœtal dHCP, dont la sphère fournie
est mesurée par le même code (`--reference`).

Critères (ROADMAP, I2) : aucun triangle retourné sur 100 % des hémisphères ; distorsion d'aire médiane rapportée et au
plus celle des sphères de l'atlas ; temps ≤ 30 s pour une blanche de 36 SA (machine au repos).

    python3 scripts/sphere_bench.py --validation ~/scratch/surfoxide-validation-17 --out ~/scratch/i2-sphere
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent
SURFX = Path(os.environ.get("SURFX", REPO / "target/release/surfx"))
DATA = Path(os.environ.get("SURFOXIDE_DATA", HOME / ".cache/surfoxide/data"))
SUBJECTS = Path(os.environ.get("OXIDE_SUBJECTS", DATA / "subjects.csv"))
ATLAS = Path(os.environ.get("OXIDE_DHCP_ATLAS", REPO.parent / "gyroxide/data/atlas_dhcp"))


def sphere(surface, out_json, reference=None):
    cmd = [str(SURFX), "sphere", str(surface), "--json", str(out_json)]
    if reference:
        cmd += ["--reference", str(reference)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not out_json.exists():
        return {"surface": str(surface), "error": (p.stdout + p.stderr)[-500:]}
    return json.loads(out_json.read_text())


def summary(rows, key="sphere"):
    ok = [r for r in rows if key in r]
    if not ok:
        return {"n": 0, "errors": len(rows)}
    med = lambda k: statistics.median(r[key][k] for r in ok)
    return {
        "n": len(ok),
        "errors": len(rows) - len(ok),
        "hemispheres_with_flips": sum(1 for r in ok if r[key]["flipped"] > 0),
        "flipped_total": sum(r[key]["flipped"] for r in ok),
        "area_log_median": med("area_log_median"),
        "area_log_p95": med("area_log_p95"),
        "angle_mean_deg": med("angle_mean_deg"),
        **({"seconds_median": statistics.median(r["seconds"] for r in ok),
            "seconds_max": max(r["seconds"] for r in ok)} if key == "sphere" else {}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--validation", type=Path, required=True, help="dossier d'une validation (scripts/validate.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="au plus N hémisphères par table (essai)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(SUBJECTS) as f:
        split = {(r["subject_id"], r["session_id"]): (float(r["ga_weeks"]), r["split"]) for r in csv.DictReader(f)}
    jobs = []
    for labels in ("bounti19", "multibounti43"):
        n = 0
        for rep in sorted((a.validation / "surfoxide" / labels).glob("*_hemi-?_report.json")):
            stem = rep.name[: -len("_report.json")]
            sub, ses = stem.split("_")[:2]
            ga, fold = split.get((sub, ses), (None, "?"))
            if fold in ("fold_4", "?") or not json.loads(rep.read_text()).get("valid"):
                continue
            jobs.append((labels, stem, ga, rep.with_name(f"{stem}_white.surf.gii")))
            n += 1
            if a.limit and n >= a.limit:
                break
    for week in range(21, 37):
        for hemi in ("left", "right"):
            wm = ATLAS / f"fetal.week{week}.{hemi}.wm.surf.gii"
            if wm.exists():
                jobs.append(("atlas", f"week{week}_{hemi}", float(week), wm))

    def one(job):
        labels, stem, ga, surface = job
        ref = surface.with_name(surface.name.replace(".wm.", ".sphere.")) if labels == "atlas" else None
        r = sphere(surface, a.out / f"{labels}_{stem}.json", ref)
        r.update({"labels": labels, "name": stem, "ga": ga})
        return r

    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    result = {}
    for labels in ("bounti19", "multibounti43", "atlas"):
        rs = [r for r in rows if r["labels"] == labels]
        result[labels] = {"conforme": summary(rs)}
        late = [r for r in rs if r.get("ga") and r["ga"] >= 35 and "seconds" in r]
        if late:
            result[labels]["seconds_median_35sa_plus"] = statistics.median(r["seconds"] for r in late)
        if labels == "atlas":
            result[labels]["sphere_dhcp"] = summary(rs, "reference")
    (a.out / "resume.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (a.out / "lignes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
