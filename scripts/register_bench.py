#!/usr/bin/env python3
"""Banc du recalage sur l'atlas fœtal dHCP (plan d'intégration, I3) : pour chaque blanche conforme d'une validation
(folds 0 à 3 de subjects.csv, chaque table à part), `surfx sphere` puis `surfx register` sur l'atlas de la semaine la
plus proche de l'âge gestationnel (21 à 36). Une sphère non valide (triangles retournés, I2) n'est pas écrite : son
hémisphère est exclu et compté.

Critères (ROADMAP, I3) : (2) corrélation du sulc sujet / atlas après recalage supérieure à celle d'avant sur ≥ 95 %
des hémisphères, par table (« avant » : sphère orientée, juste avant newMSM ; la corrélation de la sphère brute est
aussi rapportée) ; (3) aucun triangle retourné, distorsion d'aire rapportée ; (4) temps rapporté.

    python3 scripts/register_bench.py --validation ~/scratch/surfoxide-validation-17 --out ~/scratch/i3-register

newMSM : `newmsm` dans le PATH ou $SURFX_NEWMSM ; atlas : $OXIDE_DHCP_ATLAS (défaut data/atlas_dhcp/ du clone de
gyroxide voisin). Bibliothèque standard seulement.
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


def run(cmd):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-800:]


def one(job, a):
    labels, stem, ga, folder = job
    out = a.out / labels
    out.mkdir(parents=True, exist_ok=True)
    row = {"labels": labels, "name": stem, "ga": ga}
    sphere, sjson = out / f"{stem}_sphere.surf.gii", out / f"{stem}_sphere.json"
    if not sjson.exists():
        code, log = run([SURFX, "sphere", folder / f"{stem}_white.surf.gii", "--out", sphere, "--json", sjson])
        if code != 0:
            row["error"] = "sphere: " + log
            return row
    s = json.loads(sjson.read_text())
    row["sphere_seconds"] = s.get("seconds")
    if not s.get("valid") or not sphere.exists():
        row["excluded"] = "sphère non valide"
        return row
    week = min(36, max(21, round(ga)))
    rjson = out / f"{stem}_register.json"
    if not rjson.exists():
        cmd = [SURFX, "register", "--surface", folder / f"{stem}_white.surf.gii", "--sphere", sphere,
               "--sulc", folder / f"{stem}_sulc.shape.gii", "--curv", folder / f"{stem}_curv.shape.gii",
               "--atlas", week, "--threads", a.threads, "--out", out / stem]
        if a.with_curv:
            cmd.append("--with-curv")
        code, log = run(cmd)
        if code != 0 or not rjson.exists():
            row["error"] = "register: " + log
            return row
    r = json.loads(rjson.read_text())
    unfold = next((x["unfold"] for x in r["stages"] if "unfold" in x), {})
    row.update({
        "week": week,
        "sulc_raw": r["correlation"]["sulc_raw"],
        "sulc_before": r["correlation"]["sulc_before"],
        "sulc_after": r["correlation"]["sulc_after"],
        "curv_before": r["correlation"].get("curv_before"),
        "curv_after": r["correlation"].get("curv_after"),
        "rotation_deg": r["orientation"]["rotation_deg"],
        "flipped_newmsm": unfold.get("flipped_newmsm", 0),
        "flipped": r["registered"]["flipped"],
        "unfold_moved_max_mm": unfold.get("moved_max_mm", 0.0),
        "unfold_moved_median_mm": unfold.get("moved_median_mm", 0.0),
        "unfold_moved_vertices": unfold.get("moved_vertices", 0),
        "flipped_after_local": unfold.get("flipped_after_local"),
        "area_log_median": r["registered"]["area_log_median"],
        "seconds": r["seconds"],
    })
    return row


def summary(rows):
    ok = [r for r in rows if "sulc_after" in r]
    s = {
        "n": len(rows),
        "registered": len(ok),
        "excluded_sphere": sum(1 for r in rows if "excluded" in r),
        "errors": sum(1 for r in rows if "error" in r),
    }
    if not ok:
        return s
    better = sum(1 for r in ok if r["sulc_after"] > r["sulc_before"])
    med = lambda k: statistics.median(r[k] for r in ok)
    s.update({
        "sulc_after_gt_before": better,
        "sulc_after_gt_before_share": better / len(ok),
        "criterion_2": better / len(ok) >= 0.95,
        "sulc_after_gt_raw": sum(1 for r in ok if r["sulc_after"] > r["sulc_raw"]),
        "sulc_raw_median": med("sulc_raw"),
        "sulc_before_median": med("sulc_before"),
        "sulc_after_median": med("sulc_after"),
        "hemispheres_flipped_by_newmsm": sum(1 for r in ok if r["flipped_newmsm"] > 0),
        "flipped_newmsm_total": sum(r["flipped_newmsm"] for r in ok),
        "hemispheres_flipped_final": sum(1 for r in ok if r["flipped"] > 0),
        "unfold_moved_max_mm": max(r["unfold_moved_max_mm"] for r in ok),
        "unfold_moved_max_mm_median": med("unfold_moved_max_mm"),
        "unfold_moved_vertices_median": med("unfold_moved_vertices"),
        "area_log_median": med("area_log_median"),
        "seconds_median": med("seconds"),
        "seconds_max": max(r["seconds"] for r in ok),
    })
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--validation", type=Path, required=True, help="dossier d'une validation (scripts/validate.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4, help="hémisphères en parallèle")
    ap.add_argument("--threads", type=int, default=4, help="fils de newMSM par hémisphère")
    ap.add_argument("--with-curv", action="store_true", help="étape de courbure après la profondeur sulcale")
    ap.add_argument("--limit", type=int, default=0, help="au plus N hémisphères par table (essai)")
    ap.add_argument("--only", type=Path, help="fichier de noms d'hémisphères (un par ligne, « table/nom » pour une seule table) : banc restreint à eux")
    a = ap.parse_args()
    only = set(a.only.read_text().split()) if a.only else None
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OXIDE_DHCP_ATLAS", str(ATLAS))
    with open(SUBJECTS) as f:
        split = {(r["subject_id"], r["session_id"]): (float(r["ga_weeks"]), r["split"]) for r in csv.DictReader(f)}
    jobs = []
    for labels in ("bounti19", "multibounti43"):
        n = 0
        for rep in sorted((a.validation / "surfoxide" / labels).glob("*_hemi-?_report.json")):
            stem = rep.name[: -len("_report.json")]
            sub, ses = stem.split("_")[:2]
            ga, fold = split.get((sub, ses), (None, "?"))
            if only is not None and stem not in only and f"{labels}/{stem}" not in only:
                continue
            if fold in ("fold_4", "?") or ga is None or not json.loads(rep.read_text()).get("valid"):
                continue
            jobs.append((labels, stem, ga, rep.parent))
            n += 1
            if a.limit and n >= a.limit:
                break
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda j: one(j, a), jobs))
    result = {labels: summary([r for r in rows if r["labels"] == labels]) for labels in ("bounti19", "multibounti43")}
    (a.out / "resume.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (a.out / "lignes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
