//! `surfx pits` : puits sulcaux et bassins sur la DPF* (Auzias et al. 2015 ; plan d'intégration, I5).
//!
//! Sorties de `--out <préfixe>` :
//! - `<préfixe>_pits.shape.gii` : `pits` (1 au sommet d'un puits, 0 ailleurs) et `basins` (rang du puits du bassin,
//!   du plus profond, 0, au moins profond) ;
//! - `<préfixe>_pits.json` : longueur caractéristique, seuils (relatifs et en mm), puits (sommet, position, DPF*,
//!   aire du bassin en mm²). Profondeur : DPF* de `slam`, code de référence des puits.

use std::path::PathBuf;

use surfoxide_core::VertexField;
use surfoxide_io::gifti::{self, SurfaceMeta};
use surfoxide_metrics::{Length, PitParams};

use crate::register::{read_field, write_json};

#[derive(clap::Args)]
pub struct PitsArgs {
    /// Surface fermée (blanche ; GIfTI, VTP, PLY, STL, FreeSurfer)
    pub surface: PathBuf,
    /// Profondeur déjà calculée, à l'échelle de la DPF* de slam ; sans elle, celle de slam est calculée ici (DPF* de
    /// α_ref = 125 divisée par 8 ; `surfx depth`, α_ref = 500, n'a pas cette échelle)
    #[arg(long)]
    pub depth: Option<PathBuf>,
    /// Hauteur de crête sous laquelle deux bassins proches fusionnent (unités de la DPF* de slam ; provisoire)
    #[arg(long, default_value_t = PitParams::default().ridge)]
    pub ridge: f64,
    /// Aire au plus de laquelle un bassin rejoint un voisin, en fraction de l'aire de la surface (0,4 % : réglage
    /// fœtal ; `--adult` pour celui de l'article)
    #[arg(long, default_value_t = PitParams::default().area)]
    pub area: f64,
    /// Distance entre puits sous laquelle deux bassins à crête basse fusionnent, en fraction de L (1 : sans condition)
    #[arg(long, default_value_t = PitParams::default().distance)]
    pub distance: f64,
    /// Réglages adultes de l'article (aire minimale 0,055 % au lieu de 0,4 %), à la place des défauts fœtaux
    #[arg(long)]
    pub adult: bool,
    /// Masque des sommets gardés (`.shape.gii`, valeur > 0,5), par exemple `_cortex.shape.gii` de `surfx run` pour
    /// exclure la paroi médiale ; les sommets exclus n'ont ni puits ni bassin (-1)
    #[arg(long)]
    pub mask: Option<PathBuf>,
    /// Préfixe des sorties
    #[arg(long, short)]
    pub out: PathBuf,
}

/// Profondeur des puits : le champ donné, sinon la DPF* de slam.
fn depth_of(mesh: &surfoxide_core::TriMesh, path: Option<&PathBuf>) -> Result<Vec<f64>, String> {
    match path {
        Some(p) => read_field(p, mesh.n_vertices()),
        None => Ok(surfoxide_metrics::slam_depth(mesh)),
    }
}

pub fn run(args: &PitsArgs) -> Result<(), String> {
    let mesh = surfoxide_io::read_mesh(&args.surface).map_err(|e| format!("{}: {e}", args.surface.display()))?;
    let length = Length::ConvexHull.of(&mesh);
    let depth = depth_of(&mesh, args.depth.as_ref())?;
    let params = if args.adult {
        PitParams::adult()
    } else {
        PitParams {
            ridge: args.ridge,
            area: args.area,
            distance: args.distance,
        }
    };
    let keep: Option<Vec<bool>> = match &args.mask {
        Some(p) => Some(read_field(p, mesh.n_vertices())?.into_iter().map(|v| v > 0.5).collect()),
        None => None,
    };
    let r = surfoxide_metrics::sulcal_pits_masked(&mesh, &depth, length, &params, keep.as_deref());
    let mut marks = vec![0.0; mesh.n_vertices()];
    for p in &r.pits {
        marks[p.vertex] = 1.0;
    }
    let basins: Vec<f64> = r
        .basin
        .iter()
        .map(|&b| {
            if b == surfoxide_metrics::pits::EXCLUDED {
                -1.0
            } else {
                b as f64
            }
        })
        .collect();
    let p = format!("{}_pits.shape.gii", args.out.display());
    gifti::write_fields(
        &p,
        &[VertexField::new("pits", marks), VertexField::new("basins", basins)],
        &SurfaceMeta::default(),
    )
    .map_err(|e| format!("{p}: {e}"))?;
    let v = mesh.vertices();
    let value = serde_json::json!({
        "surface": args.surface.display().to_string(),
        "characteristic_length_mm": length,
        "params": {
            "ridge": params.ridge,
            "area_fraction": params.area,
            "distance_fraction": params.distance,
            "area_mm2": params.area * mesh.area(),
            "distance_mm": params.distance * length,
        },
        "mask": args.mask.as_ref().map(|p| p.display().to_string()),
        "n_pits": r.pits.len(),
        "pits": r.pits.iter().map(|p| serde_json::json!({
            "vertex": p.vertex,
            "position": v[p.vertex],
            "depth_slam": p.depth,
            "basin_area_mm2": p.basin_area,
        })).collect::<Vec<_>>(),
    });
    let j = PathBuf::from(format!("{}_pits.json", args.out.display()));
    write_json(&j, &value)?;
    println!(
        "{} : {} puits (L = {length:.1} mm, crête {:.4}, aire {:.1} mm², distance {:.1} mm) ; écrit : {p}",
        args.surface.display(),
        r.pits.len(),
        params.ridge,
        params.area * mesh.area(),
        params.distance * length
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    #[test]
    fn profondeur_par_defaut_celle_de_slam() {
        let s = icosphere(3, 1.0);
        let m = surfoxide_core::TriMesh::new(
            s.vertices()
                .iter()
                .map(|p| [30.0 * p[0], 20.0 * p[1] * (1.0 + 0.1 * p[0]), 15.0 * p[2]])
                .collect(),
            s.faces().to_vec(),
        )
        .unwrap();
        assert_eq!(depth_of(&m, None).unwrap(), surfoxide_metrics::slam_depth(&m));
    }
}
