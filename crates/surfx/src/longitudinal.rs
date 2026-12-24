//! `surfx longitudinal` : correspondance sommet à sommet entre deux séances d'un même sujet (plan d'intégration, I4).
//!
//! Par défaut, affinage direct entre les sphères propres des deux séances (`surfx sphere`, `--from-sphere`,
//! `--to-sphere`), orientées par leurs blanches : la composition à travers l'atlas (étape 1) ne fixe que la rotation
//! globale de départ, et newMSM recale la sphère de la séance k sur celle de la séance k+1. Sur une vérité synthétique
//! (séance simulée par une expansion connue), c'est la seule variante qui tient le critère 1 sur tous les cas essayés ;
//! sur des paires réelles, elle fait jeu égal avec `--via-atlas` sans aucun échec. Avec `--via-atlas` :
//! 1. chaque sommet de la séance k est placé, par sa sphère recalée (`surfx register`), dans la sphère de l'atlas de la
//!    semaine k ; ses coordonnées barycentriques y sont reportées sur la sphère de l'atlas de la semaine k+1 (les
//!    semaines de l'atlas partagent la même triangulation : le sommet i d'une semaine correspond au sommet i de
//!    l'autre) ; c'est la position dans l'espace de la sphère recalée de la séance k+1 ;
//! 2. sauf `--no-refine`, newMSM recale directement cette sphère composée sur la sphère recalée de la séance k+1
//!    (profondeur sulcale des deux séances, trois niveaux discrets, régularisation « strain », sans étape affine), puis
//!    les retournés sont dépliés comme dans `surfx register` ;
//! 3. chaque sommet est localisé dans la sphère recalée de la séance k+1 et reporté sur sa blanche.
//!
//! Sorties de `--out <préfixe>` :
//! - `<préfixe>_desc-corresp_white.surf.gii` : la blanche de la séance k+1 vue par la triangulation de la séance k
//!   (sommet i : point correspondant au sommet i de la séance k) ;
//! - `<préfixe>_desc-longitudinal.shape.gii` : `displacement` (mm, après retrait du mouvement rigide entre séances),
//!   `expansion` (rapport des aires de sommet, séance k+1 sur séance k) ;
//! - `<préfixe>_longitudinal.json` : bilan (retournements, expansion totale contre rapport des aires mesurées,
//!   déplacement, temps) ; avec `--identity-truth` (deux surfaces de même triangulation dont la correspondance vraie
//!   est l'identité, comme deux semaines de l'atlas), l'erreur par rapport à cette vérité.

use std::path::PathBuf;
use std::time::Instant;

use surfoxide_core::{TriMesh, VertexField};
use surfoxide_io::gifti::{self, SurfaceMeta};
use surfoxide_sphere::SphereLocator;

use crate::register::{
    apply, best_rotation, directions, flipped, load_atlas, newmsm_stage, on_sphere, parse_hemi, quantiles, read_field,
    read_surface, sphere_meta, standardize, unfold_sphere, with_suffix, write_field, write_json, NewMsmArgs, M3,
};

type V3 = [f64; 3];

/// Réglage de newMSM de l'affinage direct entre séances : trois niveaux discrets (pas d'étape affine : la
/// composition à travers l'atlas place déjà les sommets), régularisation « strain ».
pub const CONF_REFINE: &str = "--simval=2,2,2
--sigma_in=4,2,1
--sigma_ref=2,1,1
--lambda=0.3,0.3,0.3
--it=20,25,25
--opt=DISCRETE,DISCRETE,DISCRETE
--CPgrid=2,3,4
--SGgrid=4,5,6
--datagrid=4,5,6
--regoption=3
--regexp=2
--dopt=HOCR
--IN
--k_exponent=2
--bulkmod=1.6
--shearmod=0.4
--rescaleL
";

#[derive(clap::Args)]
pub struct LongitudinalArgs {
    /// Blanche de la séance k
    #[arg(long)]
    pub from_surface: PathBuf,
    /// Sphère recalée de la séance k (`surfx register`, `_sphere.reg.surf.gii`)
    #[arg(long)]
    pub from_reg: PathBuf,
    /// Profondeur sulcale de la séance k
    #[arg(long)]
    pub from_sulc: PathBuf,
    /// Semaine de l'atlas du recalage de la séance k
    #[arg(long, value_parser = clap::value_parser!(u32).range(21..=36))]
    pub from_week: u32,
    /// Blanche de la séance k+1
    #[arg(long)]
    pub to_surface: PathBuf,
    /// Sphère recalée de la séance k+1
    #[arg(long)]
    pub to_reg: PathBuf,
    /// Profondeur sulcale de la séance k+1
    #[arg(long)]
    pub to_sulc: PathBuf,
    /// Semaine de l'atlas du recalage de la séance k+1
    #[arg(long, value_parser = clap::value_parser!(u32).range(21..=36))]
    pub to_week: u32,
    /// Hémisphère (L ou R)
    #[arg(long)]
    pub hemi: String,
    /// Composition à travers l'atlas seule, sans affinage direct par newMSM
    #[arg(long)]
    pub no_refine: bool,
    /// Affinage depuis la composition à travers l'atlas (sphères recalées des deux séances) au lieu des sphères
    /// propres : reprend les erreurs locales des deux recalages sur l'atlas
    #[arg(long)]
    pub via_atlas: bool,
    /// Sphère propre de la séance k (`surfx sphere`), pour l'affinage direct (défaut)
    #[arg(long, required_unless_present_any = ["via_atlas", "no_refine"])]
    pub from_sphere: Option<PathBuf>,
    /// Sphère propre de la séance k+1, pour l'affinage direct (défaut)
    #[arg(long, required_unless_present_any = ["via_atlas", "no_refine"])]
    pub to_sphere: Option<PathBuf>,
    /// Réglage de newMSM de l'affinage, à la place de celui de surfx
    #[arg(long)]
    pub conf_refine: Option<PathBuf>,
    /// La correspondance vraie est l'identité (deux surfaces de même triangulation, comme deux semaines de l'atlas) :
    /// rapporter l'erreur
    #[arg(long)]
    pub identity_truth: bool,
    /// Préfixe des fichiers écrits
    #[arg(long, short)]
    pub out: PathBuf,
    #[command(flatten)]
    pub msm: NewMsmArgs,
}

fn dist(a: V3, b: V3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Aire de sommet : un tiers des aires des faces incidentes.
pub(crate) fn vertex_areas(points: &[V3], faces: &[[u32; 3]]) -> Vec<f64> {
    let mut a = vec![0.0; points.len()];
    for f in faces {
        let (p, q, r) = (points[f[0] as usize], points[f[1] as usize], points[f[2] as usize]);
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        let c = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let t = 0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() / 3.0;
        for &i in f {
            a[i as usize] += t;
        }
    }
    a
}

/// Mouvement rigide (R, t) qui amène au mieux `from` sur `to` (moindres carrés, méthode de Horn).
pub(crate) fn rigid(from: &[V3], to: &[V3]) -> (M3, V3) {
    let n = from.len().max(1) as f64;
    let ca: V3 = std::array::from_fn(|k| from.iter().map(|p| p[k]).sum::<f64>() / n);
    let cb: V3 = std::array::from_fn(|k| to.iter().map(|p| p[k]).sum::<f64>() / n);
    let a: Vec<V3> = from.iter().map(|p| std::array::from_fn(|k| p[k] - ca[k])).collect();
    let b: Vec<V3> = to.iter().map(|p| std::array::from_fn(|k| p[k] - cb[k])).collect();
    let r = best_rotation(&a, &b);
    let rc = apply(&r, ca);
    (r, std::array::from_fn(|k| cb[k] - rc[k]))
}

/// Correspondance de deux séances ; renvoie la blanche k+1 vue par la triangulation k et le bilan.
pub fn correspond(args: &LongitudinalArgs) -> Result<(TriMesh, serde_json::Value), String> {
    let t0 = Instant::now();
    let left = parse_hemi(&args.hemi)?;
    let (from_surface, _) = read_surface(&args.from_surface)?;
    let (from_reg, _) = read_surface(&args.from_reg)?;
    let (to_surface, _) = read_surface(&args.to_surface)?;
    let (to_reg, _) = read_surface(&args.to_reg)?;
    if from_surface.faces() != from_reg.faces() || to_surface.faces() != to_reg.faces() {
        return Err("chaque blanche doit avoir la triangulation de sa sphère recalée".into());
    }
    let atlas_from = load_atlas(&args.msm.atlas_dir, args.from_week, left)?;
    let atlas_to = load_atlas(&args.msm.atlas_dir, args.to_week, left)?;
    if atlas_from.sphere.faces() != atlas_to.sphere.faces() {
        return Err("les deux semaines de l'atlas n'ont pas la même triangulation".into());
    }

    // 1. Composition à travers l'atlas.
    let loc = SphereLocator::new(&atlas_from.sphere);
    let to_atlas = on_sphere(&atlas_to.sphere);
    let composed: Vec<V3> = loc
        .locate_all(on_sphere(&from_reg).vertices())
        .iter()
        .map(|l| loc.point_on(l, to_atlas.vertices()))
        .collect();
    let composed =
        on_sphere(&TriMesh::new(composed, from_reg.faces().to_vec()).map_err(|e| format!("sphère composée : {e:?}"))?);
    let composed_flipped = flipped(composed.vertices(), composed.faces()).len();
    let mut value = serde_json::json!({
        "from_week": args.from_week,
        "to_week": args.to_week,
        "hemi": if left { "L" } else { "R" },
        "vertices_from": from_surface.n_vertices(),
        "vertices_to": to_surface.n_vertices(),
        "composed_flipped": composed_flipped,
    });

    // 2. Affinage direct. `space` : sphère de la séance k+1 dans laquelle `sphere` est exprimée.
    let mut space = on_sphere(&to_reg);
    let mut sphere = composed;
    if !args.via_atlas && !args.no_refine {
        let (Some(fs), Some(ts)) = (&args.from_sphere, &args.to_sphere) else {
            return Err("affinage direct : --from-sphere et --to-sphere requis (ou --via-atlas)".into());
        };
        let (from_own, _) = read_surface(fs)?;
        let (to_own, _) = read_surface(ts)?;
        if from_own.faces() != from_surface.faces() || to_own.faces() != to_surface.faces() {
            return Err("affinage direct : chaque sphère propre doit avoir la triangulation de sa blanche".into());
        }
        let self_oriented = |sph: &TriMesh, surf: &TriMesh| {
            let r = best_rotation(&directions(sph), &directions(surf));
            on_sphere(
                &TriMesh::new(
                    sph.vertices().iter().map(|&p| apply(&r, p)).collect(),
                    sph.faces().to_vec(),
                )
                .unwrap(),
            )
        };
        let uk = self_oriented(&from_own, &from_surface);
        let u1 = self_oriented(&to_own, &to_surface);
        // Rotation globale : celle qui amène au mieux uk sur l'image de la composition dans u1.
        let to_loc = SphereLocator::new(&space);
        let target: Vec<V3> = to_loc
            .locate_all(sphere.vertices())
            .iter()
            .map(|l| to_loc.point_on(l, u1.vertices()))
            .collect();
        let r = best_rotation(
            &directions(&uk),
            &directions(&on_sphere(&TriMesh::new(target, uk.faces().to_vec()).unwrap())),
        );
        sphere = on_sphere(
            &TriMesh::new(
                uk.vertices().iter().map(|&p| apply(&r, p)).collect(),
                uk.faces().to_vec(),
            )
            .unwrap(),
        );
        value["direct_rotation_deg"] = (((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees())
        .into();
        space = u1;
    }
    if !args.no_refine {
        let work = with_suffix(&args.out, "_newmsm");
        std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
        let w = |p: &str| work.join(p);
        // newMSM part d'une sphère sans retournement : la composition peut en laisser quelques-uns.
        let (start, start_unfold) = unfold_sphere(sphere)?;
        sphere = start;
        value["composed_unfold"] = start_unfold;
        for (name, m) in [("in.sphere.surf.gii", &sphere), ("ref.sphere.surf.gii", &space)] {
            gifti::write_surface(w(name), m, &sphere_meta(left)).map_err(|e| format!("{}: {e}", w(name).display()))?;
        }
        let sulc_from = read_field(&args.from_sulc, from_surface.n_vertices())?;
        let sulc_to = read_field(&args.to_sulc, to_surface.n_vertices())?;
        write_field(&w("in.sulc.func.gii"), "sulc", standardize(&sulc_from), left)?;
        write_field(&w("ref.sulc.func.gii"), "sulc", standardize(&sulc_to), left)?;
        let conf = match &args.conf_refine {
            Some(p) => std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?,
            None => CONF_REFINE.to_string(),
        };
        let (out, secs) = newmsm_stage(
            &args.msm,
            &work,
            "refine",
            &conf,
            &w("in.sulc.func.gii"),
            &w("ref.sulc.func.gii"),
            None,
        )?;
        println!("newMSM, affinage entre séances : {secs:.1} s");
        let (reg, _) = read_surface(&out)?;
        if reg.faces() != from_surface.faces() {
            return Err(format!("{} : triangulation différente de la séance k", out.display()));
        }
        let (reg, unfold) = unfold_sphere(reg)?;
        value["refine"] = serde_json::json!({ "seconds": secs, "unfold": unfold["unfold"] });
        sphere = reg;
        if !args.msm.keep {
            let _ = std::fs::remove_dir_all(&work);
        }
    }

    // 3. Report sur la blanche de la séance k+1.
    let flips = flipped(sphere.vertices(), sphere.faces()).len();
    let to_loc = SphereLocator::new(&space);
    let mapped: Vec<V3> = to_loc
        .locate_all(sphere.vertices())
        .iter()
        .map(|l| to_loc.point_on(l, to_surface.vertices()))
        .collect();
    let corresp =
        TriMesh::new(mapped.clone(), from_surface.faces().to_vec()).map_err(|e| format!("correspondance : {e:?}"))?;

    // Déplacement après retrait du mouvement rigide entre séances ; expansion par sommet et totale.
    let src = from_surface.vertices();
    let (r, t) = rigid(src, &mapped);
    let displacement: Vec<f64> = src
        .iter()
        .zip(&mapped)
        .map(|(p, q)| {
            let x = apply(&r, *p);
            dist([x[0] + t[0], x[1] + t[1], x[2] + t[2]], *q)
        })
        .collect();
    let (a0, a1) = (
        vertex_areas(src, from_surface.faces()),
        vertex_areas(&mapped, from_surface.faces()),
    );
    let expansion: Vec<f64> = a0
        .iter()
        .zip(&a1)
        .map(|(x, y)| if *x > 0.0 { y / x } else { 0.0 })
        .collect();
    let mapped_ratio = a1.iter().sum::<f64>() / a0.iter().sum::<f64>();
    let measured_ratio = to_surface.area() / from_surface.area();
    let (d50, d95, dmax) = quantiles(displacement.clone());
    let (e50, e95, _) = quantiles(expansion.clone());
    value["flipped"] = flips.into();
    value["valid"] = (flips == 0).into();
    value["displacement"] = serde_json::json!({ "median": d50, "p95": d95, "max": dmax });
    value["expansion"] = serde_json::json!({
        "vertex_median": e50,
        "vertex_p95": e95,
        "total_mapped": mapped_ratio,
        "total_measured": measured_ratio,
        "relative_gap": (mapped_ratio / measured_ratio - 1.0).abs(),
    });
    println!(
        "correspondance : {flips} triangles retournés, déplacement médian {d50:.2} mm (95e centile {d95:.2}), expansion totale {mapped_ratio:.3} contre {measured_ratio:.3} mesurée"
    );
    if args.identity_truth {
        if to_surface.n_vertices() != from_surface.n_vertices() {
            return Err("--identity-truth : les deux surfaces n'ont pas le même nombre de sommets".into());
        }
        let err: Vec<f64> = mapped
            .iter()
            .zip(to_surface.vertices())
            .map(|(a, b)| dist(*a, *b))
            .collect();
        let (m, p, x) = quantiles(err);
        println!("erreur par rapport à l'identité : médiane {m:.2} mm (95e centile {p:.2}, max {x:.2})");
        value["identity_error"] = serde_json::json!({ "median": m, "p95": p, "max": x });
    }
    value["seconds"] = t0.elapsed().as_secs_f64().into();

    let fm = SurfaceMeta::hemisphere(left, "GrayWhite");
    gifti::write_fields(
        with_suffix(&args.out, "_desc-longitudinal.shape.gii"),
        &[
            VertexField {
                name: "displacement".into(),
                values: displacement,
            },
            VertexField {
                name: "expansion".into(),
                values: expansion,
            },
        ],
        &fm,
    )
    .map_err(|e| e.to_string())?;
    Ok((corresp, value))
}

pub fn run(args: &LongitudinalArgs) -> Result<(), String> {
    let (corresp, value) = correspond(args)?;
    let left = parse_hemi(&args.hemi)?;
    let p = with_suffix(&args.out, "_desc-corresp_white.surf.gii");
    gifti::write_surface(&p, &corresp, &SurfaceMeta::hemisphere(left, "GrayWhite"))
        .map_err(|e| format!("{}: {e}", p.display()))?;
    write_json(&with_suffix(&args.out, "_longitudinal.json"), &value)?;
    println!("écrit : {}", p.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    #[test]
    fn mouvement_rigide_et_aires() {
        let s = icosphere(3, 30.0);
        let (r, _) = (crate::register::IDENTITY, ());
        let moved: Vec<V3> = s
            .vertices()
            .iter()
            .map(|p| {
                let x = apply(&r, *p);
                [x[1] + 5.0, -x[0] - 2.0, x[2] + 1.0]
            })
            .collect();
        let (rr, t) = rigid(s.vertices(), &moved);
        for (p, q) in s.vertices().iter().zip(&moved) {
            let x = apply(&rr, *p);
            assert!(dist([x[0] + t[0], x[1] + t[1], x[2] + t[2]], *q) < 1e-9);
        }
        let a = vertex_areas(s.vertices(), s.faces());
        assert!((a.iter().sum::<f64>() - s.area()).abs() < 1e-9 * s.area());
    }
}
