#!/usr/bin/env python3
"""Puits sulcaux de `surfx pits` contre ceux de `slam` (code de référence d'Auzias et al. 2015), sur l'atlas fœtal dHCP.

Pour chaque surface blanche : DPF* de slam et de surfx (corrélation, pente), puits de slam (sa DPF*, son
`watershed`), puits de surfx sur la DPF* de slam (même profondeur : écarts dus à la seule ligne de partage des eaux)
puis sur sa propre profondeur (`slam_depth` : DPF* de α_ref = 125 divisée par 8, censée égaler celle de slam ; mêmes
seuils). Appariement des puits : plus proche voisin réciproque à
moins de `--match-mm`. Environnement : `pip install brain-slam potpourri3d nibabel trimesh` (hors dépôt).

    python3 scripts/pits_slam.py --out ~/scratch/i5-pits-slam [--weeks 28 32 36]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SURFX = Path(os.environ.get("SURFX", REPO / "target/release/surfx"))
ATLAS = Path(os.environ.get("OXIDE_DHCP_ATLAS", Path.home() / "Exp/oxide/gyroxide/data/atlas_dhcp"))


def write_field(path, values):
    arr = nib.gifti.GiftiDataArray(np.asarray(values, dtype=np.float32), intent="NIFTI_INTENT_SHAPE")
    nib.save(nib.gifti.GiftiImage(darrays=[arr]), str(path))


def surfx_pits(surface, out, depth=None, ridge=None):
    cmd = [str(SURFX), "pits", str(surface), "--out", str(out)]
    if depth is not None:
        cmd += ["--depth", str(depth)]
    if ridge is not None:
        cmd += ["--ridge", repr(ridge)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(Path(f"{out}_pits.json").read_text())


def match(a, b, limit):
    """Plus proches voisins réciproques à moins de `limit` (mm) entre deux listes de positions."""
    if len(a) == 0 or len(b) == 0:
        return [], np.array([])
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    ab, ba = d.argmin(1), d.argmin(0)
    pairs = [(i, j) for i, j in enumerate(ab) if ba[j] == i and d[i, j] <= limit]
    return pairs, np.array([d[i, j] for i, j in pairs])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weeks", type=int, nargs="+", default=[28, 32, 36])
    ap.add_argument("--match-mm", type=float, default=5.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from slam import io as sio
    from slam import watershed as swat

    # Seuils de surfx (sa sortie JSON) traduits dans la sémantique de slam (crête déjà en DPF* de slam).
    rows = []
    for w in a.weeks:
        for side, h in (("left", "L"), ("right", "R")):
            surface = ATLAS / f"fetal.week{w}.{side}.wm.surf.gii"
            stem = a.out / f"week{w}_hemi-{h}"
            ours = surfx_pits(surface, f"{stem}_surfx")
            p = ours["params"]
            mesh = sio.load_mesh(str(surface))
            _, dpf_slam, voronoi = swat.compute_mesh_features(mesh)
            # Profondeur de surfx à l'échelle de slam (α_ref = 125, divisée par 8), pour la pente.
            subprocess.run([str(SURFX), "depth", str(surface), "--alpha", "125", "--out", str(stem)], check=True,
                           capture_output=True)
            dpf_sx = nib.load(f"{stem}_dpfstar.shape.gii").darrays[0].data.astype(float) / 8.0
            slope = float(np.polyfit(dpf_sx, dpf_slam, 1)[0])
            corr = float(np.corrcoef(dpf_sx, dpf_slam)[0, 1])
            ridge_slam = p["ridge"]
            basins, _, _ = swat.watershed(mesh, voronoi, dpf_slam, 100 * p["distance_fraction"], ridge_slam,
                                          100 * p["area_fraction"])
            slam_pits = np.array([mesh.vertices[b["pit_index"]] for b in basins.values()])
            write_field(f"{stem}_slam_dpfstar.shape.gii", dpf_slam)
            same = surfx_pits(surface, f"{stem}_surfx-slamdpf", depth=f"{stem}_slam_dpfstar.shape.gii", ridge=ridge_slam)
            row = {"week": w, "hemi": h, "dpf_corr": corr, "dpf_slope": slope, "ridge_surfx": p["ridge"],
                   "ridge_slam": ridge_slam, "distance_mm": p["distance_mm"], "area_mm2": p["area_mm2"],
                   "n_slam": len(slam_pits)}
            for key, res in (("same_depth", same), ("own_depth", ours)):
                pos = np.array([q["position"] for q in res["pits"]])
                pairs, d = match(slam_pits, pos, a.match_mm)
                row[key] = {"n": len(pos), "matched": len(pairs),
                            "recall": len(pairs) / max(len(slam_pits), 1), "precision": len(pairs) / max(len(pos), 1),
                            "distance_median_mm": float(np.median(d)) if len(d) else None}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    (a.out / "pits_slam.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
