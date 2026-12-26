//! `surfx regions` : régions corticales d'une blanche tirées d'une segmentation (plan d'intégration, I5) ; avec
//! multi-BOUNTI-43, les six régions corticales de l'hémisphère (labels 1 à 12 : impairs à droite, pairs à gauche).
//!
//! Sorties de `--out <préfixe>` :
//! - `<préfixe>_desc-<table>_regions.shape.gii` : champ `regions`, label de la segmentation par sommet (0 : exclu) ;
//! - `<préfixe>_desc-<table>_regions.json` : table, hémisphère, sommets étiquetés directement ou par voisinage, aire
//!   (mm²) et part de la surface de chaque région. Les chemins d'entrée y sont recopiés tels quels (ils peuvent
//!   contenir le code du sujet).

use std::collections::BTreeMap;
use std::path::PathBuf;

use surfoxide_core::{Hemisphere, VertexField};
use surfoxide_io::gifti::{self, SurfaceMeta};
use surfoxide_mask::{LabelTable, Side, Tissue};
use surfoxide_metrics::RegionParams;

use crate::register::{read_field, read_surface, write_json};

#[derive(clap::Args)]
pub struct RegionsArgs {
    /// Blanche de l'hémisphère (GIfTI)
    pub surface: PathBuf,
    /// Segmentation de la séance (NIfTI), dans le même repère que la surface
    #[arg(long)]
    pub seg: PathBuf,
    /// Table de labels de la segmentation : seuls ses labels corticaux de l'hémisphère comptent
    #[arg(long, default_value = "multibounti43")]
    pub labels: LabelTable,
    /// Hémisphère (L ou R) ; par défaut, celui de la métadonnée `AnatomicalStructurePrimary` de la surface
    #[arg(long)]
    pub hemi: Option<Hemisphere>,
    /// Masque des sommets gardés (`.shape.gii`, valeur > 0,5), par exemple `_cortex.shape.gii` de `surfx run` :
    /// la paroi médiale reste à 0
    #[arg(long)]
    pub mask: Option<PathBuf>,
    /// Préfixe des sorties
    #[arg(long, short)]
    pub out: PathBuf,
}

/// Hémisphère d'une surface d'après sa métadonnée GIfTI.
fn hemi_of(meta: &SurfaceMeta) -> Option<Hemisphere> {
    match meta.primary.as_deref() {
        Some("CortexLeft") => Some(Hemisphere::Left),
        Some("CortexRight") => Some(Hemisphere::Right),
        _ => None,
    }
}

pub fn run(args: &RegionsArgs) -> Result<(), String> {
    let (mesh, meta) = read_surface(&args.surface)?;
    let hemi = args
        .hemi
        .or_else(|| hemi_of(&meta))
        .ok_or("hémisphère inconnu : --hemi L ou R (la surface n'a pas d'AnatomicalStructurePrimary)")?;
    let side = match hemi {
        Hemisphere::Left => Side::Left,
        Hemisphere::Right => Side::Right,
    };
    let (seg, _) = surfoxide_io::nifti::read_labels(&args.seg).map_err(|e| format!("{}: {e}", args.seg.display()))?;
    let keep: Option<Vec<bool>> = match &args.mask {
        Some(p) => Some(read_field(p, mesh.n_vertices())?.into_iter().map(|v| v > 0.5).collect()),
        None => None,
    };
    let table = &args.labels;
    let accept = |l: i32| table.get(l) == Some((Tissue::CorticalGm, side));
    let r = surfoxide_metrics::project_labels(&mesh, &seg, accept, keep.as_deref(), &RegionParams::default());

    let areas = vertex_areas(&mesh);
    let total: f64 = areas.iter().sum();
    let mut per: BTreeMap<i32, (usize, f64)> = BTreeMap::new();
    for (&l, &a) in r.labels.iter().zip(&areas) {
        let e = per.entry(l).or_default();
        e.0 += 1;
        e.1 += a;
    }
    let name = table.name;
    let p = format!("{}_desc-{name}_regions.shape.gii", args.out.display());
    let values: Vec<f64> = r.labels.iter().map(|&l| l as f64).collect();
    gifti::write_fields(&p, &[VertexField::new("regions", values)], &SurfaceMeta::default())
        .map_err(|e| format!("{p}: {e}"))?;
    let regions: Vec<serde_json::Value> = per
        .iter()
        .map(|(l, (n, a))| serde_json::json!({ "label": l, "vertices": n, "area_mm2": a, "fraction": a / total }))
        .collect();
    let value = serde_json::json!({
        "surface": args.surface.display().to_string(),
        "segmentation": args.seg.display().to_string(),
        "labels": name,
        "hemi": if hemi == Hemisphere::Left { "L" } else { "R" },
        "mask": args.mask.as_ref().map(|p| p.display().to_string()),
        "vertices": mesh.n_vertices(),
        "direct": r.direct,
        "islands": r.islands,
        "regions": regions,
    });
    let j = format!("{}_desc-{name}_regions.json", args.out.display());
    write_json(std::path::Path::new(&j), &value)?;
    let labelled = r.labels.iter().filter(|&&l| l != 0).count();
    println!(
        "{} : {} régions, {} sommets étiquetés dont {} directement ; écrit : {p}",
        args.surface.display(),
        per.keys().filter(|&&l| l != 0).count(),
        labelled,
        r.direct
    );
    Ok(())
}

/// Aire de Voronoï barycentrique de chaque sommet (un tiers des faces voisines).
fn vertex_areas(mesh: &surfoxide_core::TriMesh) -> Vec<f64> {
    let v = mesh.vertices();
    let mut w = vec![0.0; v.len()];
    for f in mesh.faces() {
        let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let t = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            u[1] * t[2] - u[2] * t[1],
            u[2] * t[0] - u[0] * t[2],
            u[0] * t[1] - u[1] * t[0],
        ];
        let area = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        for &k in f {
            w[k as usize] += area / 3.0;
        }
    }
    w
}
