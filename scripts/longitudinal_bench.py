#!/usr/bin/env python3
"""Banc de la correspondance longitudinale (plan d'intégration, I4) : `surfx longitudinal` sur des paires de séances
d'un même sujet (sphères recalées par le banc d'I3) et sur les paires de semaines consécutives de l'atlas fœtal dHCP
(correspondance vraie : l'identité, triangulation commune).

Critères (ROADMAP, I4) : (2) paires de semaines de l'atlas, erreur médiane rapportée ; (3) aucun retournement,
expansion totale à 5 % du rapport des aires mesurées ; le critère (1) (vérité synthétique) est mesuré à part.

    python3 scripts/longitudinal_bench.py --pairs ~/scratch/i4-paires.tsv \\
        --validation ~/scratch/surfoxide-validation-17 --register ~/scratch/i3-register --out ~/scratch/i4-longitudinal

La table des paires (hors dépôt : codes sujets) a une ligne par paire × hémisphère, colonnes `subject_id`, `ses_from`,
`ses_to`, `ga_from`, `ga_to`, `hemi` (L ou R), et `<table>_ok` par table (`bounti19`, `multibounti43`). Sans
`--pairs`, seules les paires de l'atlas sont calculées. newMSM : `newmsm` dans le PATH ou $SURFX_NEWMSM ; atlas :
$OXIDE_DHCP_ATLAS. Bibliothèque standard seulement.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SURFX = Path(os.environ.get("SURFX", REPO / "target/release/surfx"))
ATLAS = Path(os.environ.get("OXIDE_DHCP_ATLAS", REPO.parent / "gyroxide/data/atlas_dhcp"))
TABLES = ("bounti19", "multibounti43")


def week(ga):
    return min(36, max(21, round(float(ga))))


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "oui", "yes", "ok", "valide")


def hemi_letter(h):
    h = h.strip().upper()
    return {"G": "L", "D": "R", "LEFT": "L", "RIGHT": "R"}.get(h, h)


def stem(sub, ses, hemi):
    sub = sub if sub.startswith("sub-") else f"sub-{sub}"
    ses = ses if ses.startswith("ses-") else f"ses-{ses}"
    return f"{sub}_{ses}_hemi-{hemi}"


# Sphères propres (`surfx sphere`) de chaque paire, pour l'affinage direct (défaut).
extra_spheres = {}


def run_job(job, a):
    name, args, extra = job
    out = a.out / name
    out.parent.mkdir(parents=True, exist_ok=True)
    js = Path(f"{out}_longitudinal.json")
    row = {"name": name, **extra}
    if not js.exists():
        cmd = [str(SURFX), "longitudinal", *[str(x) for x in args], "--threads", str(a.threads), "--out", str(out)]
        if a.no_refine:
            cmd.append("--no-refine")
        if a.via_atlas:
            cmd.append("--via-atlas")
        elif not a.no_refine:
            cmd += ["--from-sphere", str(extra_spheres[name][0]), "--to-sphere", str(extra_spheres[name][1])]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not js.exists():
            row["error"] = (p.stdout + p.stderr)[-800:]
            return row
    r = json.loads(js.read_text())
    row.update({
        "flipped": r["flipped"],
        "composed_flipped": r["composed_flipped"],
        "displacement_median": r["displacement"]["median"],
        "displacement_p95": r["displacement"]["p95"],
        "expansion_total_mapped": r["expansion"]["total_mapped"],
        "expansion_total_measured": r["expansion"]["total_measured"],
        "expansion_gap": r["expansion"]["relative_gap"],
        "seconds": r["seconds"],
    })
    if "direct_rotation_deg" in r:
        row["direct_rotation_deg"] = r["direct_rotation_deg"]
    if "identity_error" in r:
        row.update({f"identity_{k}": v for k, v in r["identity_error"].items()})
    return row


def summary(rows):
    ok = [r for r in rows if "error" not in r]
    s = {"n": len(rows), "done": len(ok), "errors": len(rows) - len(ok)}
    if not ok:
        return s
    med = lambda k: statistics.median(r[k] for r in ok)
    s.update({
        "flipped_pairs": sum(1 for r in ok if r["flipped"] > 0),
        "expansion_within_5pct": sum(1 for r in ok if r["expansion_gap"] <= 0.05),
        # Une paire en erreur compte comme un échec du critère.
        "criterion_3": len(ok) == len(rows) and all(r["flipped"] == 0 and r["expansion_gap"] <= 0.05 for r in ok),
        "expansion_gap_median": med("expansion_gap"),
        "displacement_median": med("displacement_median"),
        "seconds_median": med("seconds"),
        "seconds_max": max(r["seconds"] for r in ok),
    })
    if "identity_median" in ok[0]:
        s["identity_error_median"] = med("identity_median")
        s["identity_error_p95_median"] = med("identity_p95")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=Path, help="table des paires de séances (hors dépôt)")
    ap.add_argument("--validation", type=Path, help="dossier de la validation (blanches, sulc)")
    ap.add_argument("--register", type=Path, help="dossier du banc d'I3 (sphères recalées)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-refine", action="store_true", help="composition à travers l'atlas seule")
    ap.add_argument("--no-atlas", action="store_true", help="pas de paires de semaines de l'atlas")
    ap.add_argument("--via-atlas", action="store_true",
                    help="affinage depuis la composition par l'atlas, au lieu de l'affinage direct entre les sphères "
                         "propres des séances (`<stem>_sphere.surf.gii` du banc d'I3, défaut)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OXIDE_DHCP_ATLAS", str(ATLAS))
    atlas = Path(os.environ["OXIDE_DHCP_ATLAS"])
    jobs = []
    if not a.no_atlas:
        for w in range(21, 36):
            for side, h in (("left", "L"), ("right", "R")):
                f = lambda wk, n: atlas / f"fetal.week{wk}.{side}.{n}"
                args = ["--from-surface", f(w, "wm.surf.gii"), "--from-reg", f(w, "sphere.surf.gii"),
                        "--from-sulc", f(w, "sulc.shape.gii"), "--from-week", w,
                        "--to-surface", f(w + 1, "wm.surf.gii"), "--to-reg", f(w + 1, "sphere.surf.gii"),
                        "--to-sulc", f(w + 1, "sulc.shape.gii"), "--to-week", w + 1, "--hemi", h, "--identity-truth"]
                name = f"atlas/week{w}-{w + 1}_hemi-{h}"
                extra_spheres[name] = (f(w, "sphere.surf.gii"), f(w + 1, "sphere.surf.gii"))
                jobs.append((name, args, {"labels": "atlas", "ga_from": w, "ga_to": w + 1}))
    if a.pairs:
        with open(a.pairs) as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        for r in rows:
            h = hemi_letter(r["hemi"])
            for t in TABLES:
                if not truthy(r.get(f"{t}_ok", "")):
                    continue
                s0, s1 = stem(r["subject_id"], r["ses_from"], h), stem(r["subject_id"], r["ses_to"], h)
                v, g = a.validation / "surfoxide" / t, a.register / t
                args = ["--from-surface", v / f"{s0}_white.surf.gii", "--from-reg", g / f"{s0}_sphere.reg.surf.gii",
                        "--from-sulc", v / f"{s0}_sulc.shape.gii", "--from-week", week(r["ga_from"]),
                        "--to-surface", v / f"{s1}_white.surf.gii", "--to-reg", g / f"{s1}_sphere.reg.surf.gii",
                        "--to-sulc", v / f"{s1}_sulc.shape.gii", "--to-week", week(r["ga_to"]), "--hemi", h]
                extra = {"labels": t, "ga_from": float(r["ga_from"]), "ga_to": float(r["ga_to"])}
                name = f"{t}/{s0}_to-{r['ses_to']}"
                extra_spheres[name] = (g / f"{s0}_sphere.surf.gii", g / f"{s1}_sphere.surf.gii")
                jobs.append((name, args, extra))
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda j: run_job(j, a), jobs))
    labels = sorted({r["labels"] for r in rows})
    result = {lab: summary([r for r in rows if r["labels"] == lab]) for lab in labels}
    (a.out / "resume.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (a.out / "lignes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
