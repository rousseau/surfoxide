//! `surfx longitudinal-synthetic` : vérité synthétique de la correspondance longitudinale (plan d'intégration, I4,
//! critère 1).
//!
//! La séance k+1 est simulée à partir d'une séance réelle k : sa blanche est déformée par un champ d'expansion lisse
//! et connu (homothétie autour du centre de gravité dont le facteur varie lentement avec la direction, plus une petite
//! rotation), réglé pour une expansion totale donnée (+20 à +40 %), puis remaillée pour casser la triangulation. La
//! chaîne entière tourne sur la séance simulée comme sur une vraie : courbure et DPF*, sphère (`surfx sphere`),
//! recalage sur l'atlas (`surfx register`), puis `surfx longitudinal` de k vers k+1, avec et sans affinage. L'erreur
//! d'un sommet de la séance k est la distance entre le point que la correspondance lui donne et son image vraie par la
//! déformation (qui est sur la surface déformée, que le remaillage approche).

use std::path::PathBuf;
use std::time::Instant;

use surfoxide_core::{topology_report, TriMesh, VertexField};
use surfoxide_io::gifti::{self, SurfaceMeta};

use crate::longitudinal::{correspond, LongitudinalArgs};
use crate::register::{parse_hemi, quantiles, read_surface, with_suffix, write_json, NewMsmArgs, RegisterArgs};

type V3 = [f64; 3];

#[derive(clap::Args)]
pub struct SyntheticArgs {
    /// Blanche de la séance réelle k
    #[arg(long)]
    pub surface: PathBuf,
    /// Sphère recalée de la séance k (`surfx register`)
    #[arg(long)]
    pub reg: PathBuf,
    /// Profondeur sulcale de la séance k
    #[arg(long)]
    pub sulc: PathBuf,
    /// Sphère propre de la séance k (`surfx sphere`) : ajoute la variante d'affinage direct (défaut de `surfx longitudinal`)
    #[arg(long)]
    pub sphere: Option<PathBuf>,
    /// Semaine de l'atlas du recalage de la séance k
    #[arg(long, value_parser = clap::value_parser!(u32).range(21..=36))]
    pub week: u32,
    /// Semaine de l'atlas de la séance simulée (défaut : semaine k + 2, au plus 36)
    #[arg(long, value_parser = clap::value_parser!(u32).range(21..=36))]
    pub week_to: Option<u32>,
    /// Hémisphère (L ou R)
    #[arg(long)]
    pub hemi: String,
    /// Expansion surfacique totale simulée (0,3 : +30 %)
    #[arg(long, default_value_t = 0.3)]
    pub expansion: f64,
    /// Non-uniformité de l'expansion : amplitude relative des variations du facteur d'échelle selon la direction
    #[arg(long, default_value_t = 0.08)]
    pub nonuniform: f64,
    /// Rotation simulée (degrés), retirée par la mesure du déplacement mais pas par l'erreur
    #[arg(long, default_value_t = 5.0)]
    pub rotation: f64,
    /// Préfixe des fichiers écrits (séance simulée, sphères, correspondances, bilan)
    #[arg(long, short)]
    pub out: PathBuf,
    #[command(flatten)]
    pub msm: NewMsmArgs,
}

fn unit(p: V3) -> V3 {
    let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-300);
    p.map(|x| x / n)
}

/// Facteur d'échelle relatif selon la direction : six bosses gaussiennes de signes alternés.
fn bumps(u: V3, amplitude: f64) -> f64 {
    const CENTRES: [V3; 6] = [
        [0.8, 0.5, 0.3],
        [-0.6, 0.7, -0.4],
        [0.2, -0.9, 0.4],
        [-0.3, -0.4, -0.85],
        [0.5, 0.1, -0.85],
        [-0.9, -0.2, 0.4],
    ];
    let mut s = 0.0;
    for (k, c) in CENTRES.iter().enumerate() {
        let c = unit(*c);
        let d = [u[0] - c[0], u[1] - c[1], u[2] - c[2]];
        let w = (-(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / 0.5).exp();
        s += if k % 2 == 0 { w } else { -w };
    }
    1.0 + amplitude * s
}

/// Déformation de la séance simulée : x ↦ c + R (s0 · bosses(u) · (x − c)), u direction de x vu de c.
pub(crate) struct Warp {
    centre: V3,
    scale: f64,
    amplitude: f64,
    rotation: [[f64; 3]; 3],
}

impl Warp {
    fn raw(&self, p: V3, scale: f64) -> V3 {
        let d = [p[0] - self.centre[0], p[1] - self.centre[1], p[2] - self.centre[2]];
        let f = scale * bumps(unit(d), self.amplitude);
        let d = d.map(|x| x * f);
        let r = &self.rotation;
        std::array::from_fn(|i| self.centre[i] + r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2])
    }

    pub fn apply(&self, p: V3) -> V3 {
        self.raw(p, self.scale)
    }

    /// Déformation dont l'expansion surfacique totale de `mesh` vaut `1 + expansion`.
    pub fn new(mesh: &TriMesh, expansion: f64, amplitude: f64, rotation_deg: f64) -> Self {
        let v = mesh.vertices();
        let n = v.len().max(1) as f64;
        let centre = std::array::from_fn(|k| v.iter().map(|p| p[k]).sum::<f64>() / n);
        let (s, c) = rotation_deg.to_radians().sin_cos();
        // Rotation autour de l'axe (0, 0, 1) puis petite inclinaison : assez pour qu'elle ne soit pas triviale.
        let rotation = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let mut w = Self {
            centre,
            scale: 1.0,
            amplitude,
            rotation,
        };
        let area = |w: &Self| {
            let p: Vec<V3> = v.iter().map(|&x| w.raw(x, 1.0)).collect();
            TriMesh::new(p, mesh.faces().to_vec())
                .map(|m| m.area())
                .unwrap_or(f64::NAN)
        };
        // Aire homogène de degré 2 en l'échelle globale.
        w.scale = ((1.0 + expansion) * mesh.area() / area(&w)).sqrt();
        w
    }
}

pub fn run(args: &SyntheticArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let left = parse_hemi(&args.hemi)?;
    let hemi = if left { "L" } else { "R" };
    let week_to = args.week_to.unwrap_or((args.week + 2).min(36));
    let (white, _) = read_surface(&args.surface)?;
    let warp = Warp::new(&white, args.expansion, args.nonuniform, args.rotation);
    let truth: Vec<V3> = white.vertices().iter().map(|&p| warp.apply(p)).collect();
    let warped = TriMesh::new(truth.clone(), white.faces().to_vec()).map_err(|e| format!("{e:?}"))?;
    // Remaillage : arêtes visées 10 % plus longues que celles de la séance k.
    let mean_edge = {
        let (mut s, mut n) = (0.0, 0usize);
        for f in warped.faces() {
            for k in 0..3 {
                let (a, b) = (
                    warped.vertices()[f[k] as usize],
                    warped.vertices()[f[(k + 1) % 3] as usize],
                );
                s += ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                n += 1;
            }
        }
        s / n.max(1) as f64
    };
    let next = surfoxide_remesh::remesh(&warped, &surfoxide_remesh::RemeshParams::new(1.1 * mean_edge))
        .map_err(|e| format!("remaillage : {e:?}"))?;
    let topo = topology_report(&next);
    if !topo.is_sphere_like() || !topo.is_closed_oriented_manifold() {
        return Err("séance simulée : le remaillage n'a pas gardé une sphère topologique".into());
    }
    println!(
        "séance simulée : expansion {:.3} (visée {:.3}), {} → {} sommets",
        warped.area() / white.area(),
        1.0 + args.expansion,
        white.n_vertices(),
        next.n_vertices()
    );
    // Profondeur sulcale (DPF*) et sphère de la séance simulée, comme `surfx run` et `surfx sphere`.
    let curv = surfoxide_metrics::curvature(&next);
    let dpf = surfoxide_metrics::dpf_star(
        &next,
        &curv.mean,
        surfoxide_metrics::depth::ALPHA_REF,
        surfoxide_metrics::Length::ConvexHull,
    );
    let (sphere, report, _) = surfoxide_sphere::relaxed_sphere(
        &next,
        &surfoxide_sphere::SphereParams::default(),
        &surfoxide_sphere::RelaxParams::default(),
    )?;
    if report.flipped > 0 {
        return Err(format!(
            "séance simulée : sphère non valide ({} retournés)",
            report.flipped
        ));
    }
    let meta = SurfaceMeta::hemisphere(left, "GrayWhite");
    let p_white = with_suffix(&args.out, &format!("_sim_hemi-{hemi}_white.surf.gii"));
    let p_sulc = with_suffix(&args.out, &format!("_sim_hemi-{hemi}_sulc.shape.gii"));
    let p_sphere = with_suffix(&args.out, &format!("_sim_hemi-{hemi}_sphere.surf.gii"));
    gifti::write_surface(&p_white, &next, &meta).map_err(|e| e.to_string())?;
    gifti::write_fields(&p_sulc, &[VertexField::new("sulc", dpf.depth)], &meta).map_err(|e| e.to_string())?;
    let mut sm = meta.clone();
    sm.geometric_type = Some("Spherical".into());
    gifti::write_surface(&p_sphere, &sphere, &sm).map_err(|e| e.to_string())?;

    // Recalage de la séance simulée sur l'atlas.
    let reg_prefix = with_suffix(&args.out, &format!("_sim_hemi-{hemi}"));
    crate::register::run(&RegisterArgs {
        sphere: p_sphere.clone(),
        surface: p_white.clone(),
        sulc: p_sulc.clone(),
        curv: None,
        atlas: week_to,
        hemi: Some(hemi.into()),
        out: reg_prefix.clone(),
        msm: args.msm.clone(),
    })?;
    let p_reg = with_suffix(&reg_prefix, "_sphere.reg.surf.gii");

    // Correspondance k → k+1, sans puis avec affinage ; erreur par rapport à l'image vraie.
    let mut value = serde_json::json!({
        "week": args.week,
        "week_to": week_to,
        "hemi": hemi,
        "expansion_target": 1.0 + args.expansion,
        "expansion_warp": warped.area() / white.area(),
        "nonuniform": args.nonuniform,
        "rotation_deg": args.rotation,
        "vertices_from": white.n_vertices(),
        "vertices_to": next.n_vertices(),
    });
    let mut variants = vec![("composed", true, true), ("refined", false, true)];
    if args.sphere.is_some() {
        variants.push(("direct", false, false));
    }
    for (key, no_refine, via_atlas) in variants {
        let largs = LongitudinalArgs {
            from_surface: args.surface.clone(),
            from_reg: args.reg.clone(),
            from_sulc: args.sulc.clone(),
            from_week: args.week,
            to_surface: p_white.clone(),
            to_reg: p_reg.clone(),
            to_sulc: p_sulc.clone(),
            to_week: week_to,
            hemi: hemi.into(),
            no_refine,
            via_atlas,
            from_sphere: args.sphere.clone(),
            to_sphere: Some(p_sphere.clone()),
            conf_refine: None,
            identity_truth: false,
            out: with_suffix(&args.out, &format!("_{key}")),
            msm: args.msm.clone(),
        };
        let r = correspond(&largs);
        let (corresp, mut report) = match r {
            Ok(x) => x,
            Err(e) => {
                println!("{key} : échec : {e}");
                value[key] = serde_json::json!({ "error": e });
                continue;
            }
        };
        let p = with_suffix(&args.out, &format!("_{key}_desc-corresp_white.surf.gii"));
        gifti::write_surface(&p, &corresp, &meta).map_err(|e| format!("{}: {e}", p.display()))?;
        let err: Vec<f64> = corresp
            .vertices()
            .iter()
            .zip(&truth)
            .map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt())
            .collect();
        let p_err = with_suffix(&args.out, &format!("_{key}_desc-erreur.shape.gii"));
        gifti::write_fields(&p_err, &[VertexField::new("erreur", err.clone())], &meta).map_err(|e| e.to_string())?;
        let (m, p, x) = quantiles(err);
        println!("{key} : erreur par rapport à la vérité médiane {m:.2} mm (95e centile {p:.2}, max {x:.2})");
        report["truth_error"] = serde_json::json!({
            "median": m, "p95": p, "max": x,
            "criterion_1": m <= 0.5 && p <= 1.5,
        });
        value[key] = report;
    }
    value["seconds"] = t0.elapsed().as_secs_f64().into();
    write_json(&with_suffix(&args.out, "_longsynth.json"), &value)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    #[test]
    fn expansion_reglee_et_non_uniforme() {
        let s = icosphere(4, 30.0);
        let w = Warp::new(&s, 0.3, 0.08, 5.0);
        let p: Vec<V3> = s.vertices().iter().map(|&x| w.apply(x)).collect();
        let m = TriMesh::new(p.clone(), s.faces().to_vec()).unwrap();
        assert!((m.area() / s.area() - 1.3).abs() < 1e-9);
        // Non uniforme : les distances au centre varient.
        let r: Vec<f64> = p
            .iter()
            .map(|q| (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt())
            .collect();
        let (lo, hi) = r.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(hi / lo > 1.1, "{lo} {hi}");
    }
}
