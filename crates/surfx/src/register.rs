//! `surfx register` : recalage de la sphère d'un sujet sur celle de l'atlas fœtal dHCP de la semaine la plus proche,
//! par newMSM (plan d'intégration, I3) ; `surfx register-synthetic` : le même recalage sur une vérité synthétique.
//!
//! newMSM (FSL, `fsl-newmsm`) recale la profondeur sulcale (une étape affine puis trois discrètes) ; avec `--with-curv`,
//! une seconde étape sur la courbure suit, initialisée par la première (`--trans`), à une grille plus fine. Les réglages
//! sont écrits ici ([`CONF_SULC`], [`CONF_CURV`]) : le paquet de newMSM n'en livre aucun et la configuration dHCP du
//! recalage de l'atlas n'est pas publiée avec lui ; ils reprennent l'exemple de la documentation de newMSM
//! (régularisation « strain », `--regoption=3`) et se remplacent par `--conf-sulc` et `--conf-curv`. Les données sont
//! centrées réduites avant newMSM : notre `sulc` est la DPF* sans dimension, celui de l'atlas est en mm, et l'étape
//! affine compare des carrés d'écarts.
//!
//! La paramétrisation sphérique n'est définie qu'à une rotation près : avant newMSM, la sphère du sujet est orientée
//! comme celle de l'atlas par ses directions anatomiques (`--surface`, la blanche dont elle est issue ; voir
//! `orient`), l'étape affine de newMSM ne rattrapant pas une rotation de l'ordre de 100°.
//!
//! Sorties de `surfx register --out <préfixe>` :
//! - `<préfixe>_sphere.reg.surf.gii` : sphère recalée (triangulation du sujet, dans l'espace de la sphère de l'atlas) ;
//! - `<préfixe>_desc-atlas.shape.gii` : champs de l'atlas (`sulc`, `curvature`) rééchantillonnés sur les sommets du
//!   sujet ;
//! - `<préfixe>_space-dhcpweekNN.shape.gii` : champs du sujet (`sulc`, `curv`) rééchantillonnés sur les sommets de
//!   l'atlas ;
//! - `<préfixe>_register.json` : bilan (corrélations avant et après, retournements, distorsion d'aire, temps).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rayon::prelude::*;
use surfoxide_core::{TriMesh, VertexField};
use surfoxide_io::gifti::{self, SurfaceMeta};
use surfoxide_sphere::{pearson, smooth_warp, SphereLocator};

type V3 = [f64; 3];

/// Réglage de newMSM de l'étape sur la profondeur sulcale (exemple de la documentation de newMSM : affine puis trois
/// niveaux discrets, régularisation « strain »).
pub const CONF_SULC: &str = "--simval=1,2,2,2
--sigma_in=2,4,2,1
--sigma_ref=2,2,1,1
--lambda=0,0.2,0.2,0.2
--it=50,20,25,25
--opt=AFFINE,DISCRETE,DISCRETE,DISCRETE
--CPgrid=0,2,3,4
--SGgrid=0,4,5,6
--datagrid=4,4,5,6
--regoption=3
--regexp=2
--dopt=HOCR
--IN
--k_exponent=2
--bulkmod=1.6
--shearmod=0.4
--rescaleL
";

/// Réglage de newMSM de l'étape sur la courbure (initialisée par l'étape sur la profondeur sulcale) : deux niveaux
/// discrets plus fins.
pub const CONF_CURV: &str = "--simval=2,2
--sigma_in=1,1
--sigma_ref=1,1
--lambda=0.2,0.2
--it=25,25
--opt=DISCRETE,DISCRETE
--CPgrid=4,5
--SGgrid=6,7
--datagrid=6,7
--regoption=3
--regexp=2
--dopt=HOCR
--IN
--k_exponent=2
--bulkmod=1.6
--shearmod=0.4
--rescaleL
";

/// Rayon des sphères de newMSM et de l'atlas dHCP.
pub(crate) const RADIUS: f64 = 100.0;

#[derive(clap::Args, Clone)]
pub struct NewMsmArgs {
    /// Dossier de l'atlas fœtal dHCP de surfaces (fichiers fetal.weekNN.left.sphere.surf.gii…)
    #[arg(long, env = "OXIDE_DHCP_ATLAS")]
    pub atlas_dir: PathBuf,
    /// Exécutable de newMSM
    #[arg(long, env = "SURFX_NEWMSM", default_value = "newmsm")]
    pub newmsm: PathBuf,
    /// Fils de calcul de newMSM (OpenMP)
    #[arg(long, default_value_t = 1)]
    pub threads: usize,
    /// Réglage de newMSM pour l'étape sur la profondeur sulcale, à la place de celui de surfx
    #[arg(long)]
    pub conf_sulc: Option<PathBuf>,
    /// Réglage de newMSM pour l'étape sur la courbure, à la place de celui de surfx
    #[arg(long)]
    pub conf_curv: Option<PathBuf>,
    /// Ajouter l'étape sur la courbure après la profondeur sulcale (par défaut, profondeur sulcale seule : sur un
    /// sujet de 28 SA, la courbure n'améliorait pas la corrélation du sulc et prenait 5,6 fois plus de temps)
    #[arg(long)]
    pub with_curv: bool,
    /// Garder le dossier de travail de newMSM (fichiers d'entrée, journaux, sorties brutes)
    #[arg(long)]
    pub keep: bool,
}

#[derive(clap::Args)]
pub struct RegisterArgs {
    /// Sphère du sujet (`surfx sphere`), GIfTI
    #[arg(long)]
    pub sphere: PathBuf,
    /// Surface blanche du sujet dont la sphère est issue (même triangulation) : sert à orienter la sphère comme
    /// l'anatomie avant newMSM
    #[arg(long)]
    pub surface: PathBuf,
    /// Profondeur sulcale du sujet sur les sommets de la sphère (`.shape.gii`)
    #[arg(long)]
    pub sulc: PathBuf,
    /// Courbure du sujet sur les mêmes sommets (`.shape.gii`) ; sans elle, profondeur sulcale seule
    #[arg(long)]
    pub curv: Option<PathBuf>,
    /// Semaine de l'atlas (21 à 36), en général l'âge gestationnel arrondi
    #[arg(long, value_parser = clap::value_parser!(u32).range(21..=36))]
    pub atlas: u32,
    /// Hémisphère (L ou R) ; à défaut, lu dans la sphère (AnatomicalStructurePrimary) ou son nom (hemi-L, hemi-R)
    #[arg(long)]
    pub hemi: Option<String>,
    /// Préfixe des fichiers écrits
    #[arg(long, short)]
    pub out: PathBuf,
    #[command(flatten)]
    pub msm: NewMsmArgs,
}

#[derive(clap::Args)]
pub struct SyntheticArgs {
    /// Semaine de l'atlas (21 à 36)
    #[arg(long, value_parser = clap::value_parser!(u32).range(21..=36))]
    pub atlas: u32,
    /// Hémisphère (L ou R)
    #[arg(long, default_value = "L")]
    pub hemi: String,
    /// Amplitude des tourbillons de la déformation (radians)
    #[arg(long, default_value_t = 0.25)]
    pub amplitude: f64,
    /// Rotation globale de la déformation (degrés)
    #[arg(long, default_value_t = 10.0)]
    pub rotation: f64,
    /// Préfixe des fichiers écrits (sphère déformée, sphère recalée, bilan JSON)
    #[arg(long, short)]
    pub out: PathBuf,
    #[command(flatten)]
    pub msm: NewMsmArgs,
}

/// Atlas d'une semaine et d'un hémisphère.
pub(crate) struct Atlas {
    pub sphere: TriMesh,
    pub sulc: Vec<f64>,
    pub curv: Vec<f64>,
    pub midthickness: TriMesh,
    pub white: TriMesh,
}

pub(crate) fn atlas_file(dir: &Path, week: u32, left: bool, name: &str) -> PathBuf {
    dir.join(format!(
        "fetal.week{week}.{}.{name}",
        if left { "left" } else { "right" }
    ))
}

pub(crate) fn read_surface(path: &Path) -> Result<(TriMesh, SurfaceMeta), String> {
    gifti::read_surface(path).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn read_field(path: &Path, n: usize) -> Result<Vec<f64>, String> {
    let f = gifti::read_fields(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let f = f
        .into_iter()
        .next()
        .ok_or_else(|| format!("{} : aucun champ", path.display()))?;
    if f.values.len() != n {
        return Err(format!(
            "{} : {} valeurs pour {n} sommets",
            path.display(),
            f.values.len()
        ));
    }
    Ok(f.values)
}

pub(crate) fn load_atlas(dir: &Path, week: u32, left: bool) -> Result<Atlas, String> {
    let (sphere, _) = read_surface(&atlas_file(dir, week, left, "sphere.surf.gii"))?;
    let n = sphere.n_vertices();
    let sulc = read_field(&atlas_file(dir, week, left, "sulc.shape.gii"), n)?;
    let curv = read_field(&atlas_file(dir, week, left, "curvature.shape.gii"), n)?;
    let (midthickness, _) = read_surface(&atlas_file(dir, week, left, "midthickness.surf.gii"))?;
    if midthickness.faces() != sphere.faces() {
        return Err(format!(
            "atlas semaine {week} : sphère et surface médiane de triangulations différentes"
        ));
    }
    let (white, _) = read_surface(&atlas_file(dir, week, left, "wm.surf.gii"))?;
    if white.faces() != sphere.faces() {
        return Err(format!(
            "atlas semaine {week} : sphère et blanche de triangulations différentes"
        ));
    }
    Ok(Atlas {
        sphere,
        sulc,
        curv,
        midthickness,
        white,
    })
}

pub(crate) fn parse_hemi(s: &str) -> Result<bool, String> {
    match s {
        "L" | "l" | "left" => Ok(true),
        "R" | "r" | "right" => Ok(false),
        _ => Err(format!("hémisphère {s:?} : L ou R attendu")),
    }
}

/// Sommets ramenés sur la sphère de rayon 100 centrée en 0.
pub(crate) fn on_sphere(mesh: &TriMesh) -> TriMesh {
    let v = mesh
        .vertices()
        .iter()
        .map(|p| {
            let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            [p[0] * RADIUS / n, p[1] * RADIUS / n, p[2] * RADIUS / n]
        })
        .collect();
    TriMesh::new(v, mesh.faces().to_vec()).expect("même triangulation")
}

/// Champ centré réduit.
pub(crate) fn standardize(v: &[f64]) -> Vec<f64> {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt();
    v.iter().map(|x| if s > 0.0 { (x - m) / s } else { 0.0 }).collect()
}

pub(crate) fn sphere_meta(left: bool) -> SurfaceMeta {
    let mut m = SurfaceMeta::hemisphere(left, "GrayWhite");
    m.geometric_type = Some("Spherical".into());
    m
}

pub(crate) fn write_field(path: &Path, name: &str, values: Vec<f64>, left: bool) -> Result<(), String> {
    gifti::write_fields(
        path,
        &[VertexField {
            name: name.into(),
            values,
        }],
        &SurfaceMeta::hemisphere(left, "GrayWhite"),
    )
    .map_err(|e| format!("{}: {e}", path.display()))
}

/// Une étape de newMSM ; renvoie la sphère recalée et la durée.
#[allow(clippy::too_many_arguments)]
pub(crate) fn newmsm_stage(
    args: &NewMsmArgs,
    work: &Path,
    name: &str,
    conf: &str,
    indata: &Path,
    refdata: &Path,
    trans: Option<&Path>,
) -> Result<(PathBuf, f64), String> {
    let conf_path = work.join(format!("{name}.conf"));
    // `--numthreads` n'est accepté que dans le fichier de réglage (newMSM sort en erreur sans message en ligne de
    // commande).
    let conf = format!("{}\n--numthreads={}\n", conf.trim_end(), args.threads.max(1));
    std::fs::write(&conf_path, conf).map_err(|e| format!("{}: {e}", conf_path.display()))?;
    let base = work.join(format!("{name}."));
    let mut cmd = Command::new(&args.newmsm);
    cmd.arg(format!("--inmesh={}", work.join("in.sphere.surf.gii").display()))
        .arg(format!("--refmesh={}", work.join("ref.sphere.surf.gii").display()))
        .arg(format!("--indata={}", indata.display()))
        .arg(format!("--refdata={}", refdata.display()))
        .arg(format!("--conf={}", conf_path.display()))
        .arg(format!("--out={}", base.display()));
    if let Some(t) = trans {
        cmd.arg(format!("--trans={}", t.display()));
    }
    let t0 = Instant::now();
    let output = cmd
        .output()
        .map_err(|e| format!("newMSM ({}) : lancement impossible : {e}", args.newmsm.display()))?;
    let secs = t0.elapsed().as_secs_f64();
    let log = work.join(format!("{name}.log"));
    let mut text = output.stdout.clone();
    text.extend_from_slice(&output.stderr);
    std::fs::write(&log, &text).map_err(|e| format!("{}: {e}", log.display()))?;
    let sphere = work.join(format!("{name}.sphere.reg.surf.gii"));
    if !output.status.success() || !sphere.exists() {
        let tail: String = String::from_utf8_lossy(&text)
            .lines()
            .rev()
            .take(8)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!(
            "newMSM, étape {name} : échec ({}) ; journal {} :\n{tail}",
            output.status,
            log.display()
        ));
    }
    Ok((sphere, secs))
}

/// Recalage newMSM de `sphere` (sujet) sur la sphère de l'atlas ; renvoie la sphère recalée (triangulation du sujet)
/// et le bilan des étapes.
fn register_sphere(
    args: &NewMsmArgs,
    work: &Path,
    sphere: &TriMesh,
    sulc: &[f64],
    curv: Option<&[f64]>,
    atlas: &Atlas,
    left: bool,
) -> Result<(TriMesh, serde_json::Value), String> {
    std::fs::create_dir_all(work).map_err(|e| format!("{}: {e}", work.display()))?;
    let w = |p: &str| work.join(p);
    let wsurf = |p: &str, m: &TriMesh| {
        gifti::write_surface(w(p), m, &sphere_meta(left)).map_err(|e| format!("{}: {e}", w(p).display()))
    };
    wsurf("in.sphere.surf.gii", &on_sphere(sphere))?;
    wsurf("ref.sphere.surf.gii", &on_sphere(&atlas.sphere))?;
    write_field(&w("in.sulc.func.gii"), "sulc", standardize(sulc), left)?;
    write_field(&w("ref.sulc.func.gii"), "sulc", standardize(&atlas.sulc), left)?;
    let read_conf = |p: &Option<PathBuf>, default: &str| -> Result<(String, String), String> {
        match p {
            Some(p) => Ok((
                std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?,
                p.display().to_string(),
            )),
            None => Ok((default.to_string(), "surfx".into())),
        }
    };
    let (conf, conf_name) = read_conf(&args.conf_sulc, CONF_SULC)?;
    let (s1, t1) = newmsm_stage(
        args,
        work,
        "sulc",
        &conf,
        &w("in.sulc.func.gii"),
        &w("ref.sulc.func.gii"),
        None,
    )?;
    println!("newMSM, profondeur sulcale : {t1:.1} s");
    let mut stages = vec![serde_json::json!({ "data": "sulc", "conf": conf_name, "seconds": t1 })];
    let mut last = s1;
    if let (Some(curv), true) = (curv, args.with_curv) {
        write_field(&w("in.curv.func.gii"), "curv", standardize(curv), left)?;
        write_field(&w("ref.curv.func.gii"), "curvature", standardize(&atlas.curv), left)?;
        let (conf, conf_name) = read_conf(&args.conf_curv, CONF_CURV)?;
        let (s2, t2) = newmsm_stage(
            args,
            work,
            "curv",
            &conf,
            &w("in.curv.func.gii"),
            &w("ref.curv.func.gii"),
            Some(&last),
        )?;
        println!("newMSM, courbure : {t2:.1} s");
        stages.push(serde_json::json!({ "data": "curv", "conf": conf_name, "seconds": t2 }));
        last = s2;
    }
    let (reg, _) = read_surface(&last)?;
    if reg.faces() != sphere.faces() {
        return Err(format!(
            "{} : triangulation différente de celle du sujet",
            last.display()
        ));
    }
    let (reg, unfold) = unfold_sphere(reg)?;
    stages.push(unfold);
    Ok((reg, serde_json::Value::Array(stages)))
}

/// Dépliage d'une sphère sortie de newMSM (voir `local_unfold`), avec son bilan.
pub(crate) fn unfold_sphere(reg: TriMesh) -> Result<(TriMesh, serde_json::Value), String> {
    // newMSM laisse parfois quelques triangles retournés sur un sujet réel (sphère d'entrée sans retournement) :
    // lissage laplacien local (voisinage de k anneaux des faces retournées, k croissant), puis, s'il en reste, calottes
    // de Tutte de `surfx sphere` (sans descente sur l'aire), qui déplacent bien plus de sommets.
    let (mut points, faces) = reg.into_parts();
    let before: Vec<V3> = points.clone();
    let local = local_unfold(&mut points, &faces);
    let params = surfoxide_sphere::RelaxParams {
        area_iterations: 0,
        ..Default::default()
    };
    let r = surfoxide_sphere::relax(&mut points, &faces, &before, RADIUS, &params);
    let moved: Vec<f64> = points
        .iter()
        .zip(&before)
        .map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt())
        .filter(|&d| d > 0.0)
        .collect();
    let max_moved = moved.iter().cloned().fold(0.0, f64::max);
    let moved_median = {
        let mut m = moved.clone();
        m.sort_by(f64::total_cmp);
        m.get(m.len() / 2).copied().unwrap_or(0.0)
    };
    if local.0 > 0 {
        println!(
            "dépliage après newMSM : {} triangles retournés → {} par lissage local ({} anneaux) → {} par calottes ({} tours), {} sommets déplacés de {:.2} mm au plus (sur la sphère de rayon 100)",
            local.0,
            local.1,
            local.2,
            r.flipped_after_unfold,
            r.unfold_rounds,
            moved.len(),
            max_moved
        );
    }
    let value = serde_json::json!({
        "unfold": {
            "flipped_newmsm": local.0,
            "flipped_after_local": local.1,
            "local_rings": local.2,
            "flipped_after": r.flipped_after_unfold,
            "rounds": r.unfold_rounds,
            "moved_vertices": moved.len(),
            "moved_max_mm": max_moved,
            "moved_median_mm": moved_median,
        }
    });
    let reg = TriMesh::new(points, faces).map_err(|e| format!("sphère dépliée : {e:?}"))?;
    Ok((reg, value))
}

/// Faces retournées d'une sphère centrée en 0.
pub(crate) fn flipped(points: &[V3], faces: &[[u32; 3]]) -> Vec<usize> {
    faces
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            let (a, b, c) = (points[f[0] as usize], points[f[1] as usize], points[f[2] as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            n[0] * (a[0] + b[0] + c[0]) + n[1] * (a[1] + b[1] + c[1]) + n[2] * (a[2] + b[2] + c[2]) <= 0.0
        })
        .map(|(k, _)| k)
        .collect()
}

/// Dépliage local : les sommets à au plus k anneaux des faces retournées sont remplacés, en Gauss-Seidel, par la
/// moyenne de leurs voisins ramenée sur la sphère ; k va de 1 à 6, 30 passes par k. Renvoie (retournés avant,
/// retournés après, dernier k).
fn local_unfold(points: &mut [V3], faces: &[[u32; 3]]) -> (usize, usize, usize) {
    let n = points.len();
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n];
    for f in faces {
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            nb[a as usize].push(b);
            nb[b as usize].push(a);
        }
    }
    for v in nb.iter_mut() {
        v.sort_unstable();
        v.dedup();
    }
    let start = flipped(points, faces).len();
    let mut left = start;
    let mut ring = 0;
    while left > 0 && ring < 6 {
        ring += 1;
        for _ in 0..30 {
            let bad = flipped(points, faces);
            if bad.is_empty() {
                break;
            }
            let mut active = vec![false; n];
            let mut front: Vec<u32> = bad.iter().flat_map(|&k| faces[k]).collect();
            for &v in &front {
                active[v as usize] = true;
            }
            for _ in 1..ring {
                let mut next = Vec::new();
                for &v in &front {
                    for &w in &nb[v as usize] {
                        if !active[w as usize] {
                            active[w as usize] = true;
                            next.push(w);
                        }
                    }
                }
                front = next;
            }
            for v in 0..n {
                if !active[v] || nb[v].is_empty() {
                    continue;
                }
                let m = nb[v].len() as f64;
                let c: V3 = std::array::from_fn(|k| nb[v].iter().map(|&w| points[w as usize][k]).sum::<f64>() / m);
                let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                if l > 0.0 {
                    points[v] = c.map(|x| x * RADIUS / l);
                }
            }
        }
        left = flipped(points, faces).len();
    }
    (start, left, ring)
}

/// Bilan d'une sphère recalée : retournements et distorsion d'aire rapportés à la sphère d'entrée.
fn sphere_check(input: &TriMesh, reg: &TriMesh) -> Result<serde_json::Value, String> {
    let d = surfoxide_sphere::distortion(input, reg)?;
    println!(
        "sphère recalée : {} triangles retournés, distorsion d'aire par rapport à la sphère d'entrée |ln| médiane {:.3} (95e centile {:.3})",
        d.flipped, d.area_log_median, d.area_log_p95
    );
    Ok(serde_json::json!({
        "flipped": d.flipped,
        "area_log_median": d.area_log_median,
        "area_log_p95": d.area_log_p95,
        "angle_mean_deg": d.angle_mean_deg,
    }))
}

pub(crate) fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut s = prefix.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

fn hemi_of(args: &RegisterArgs, meta: &SurfaceMeta) -> Result<bool, String> {
    if let Some(h) = &args.hemi {
        return parse_hemi(h);
    }
    match meta.primary.as_deref() {
        Some("CortexLeft") => return Ok(true),
        Some("CortexRight") => return Ok(false),
        _ => {}
    }
    let name = args
        .sphere
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.contains("hemi-L") {
        Ok(true)
    } else if name.contains("hemi-R") {
        Ok(false)
    } else {
        Err("hémisphère inconnu : préciser --hemi L ou R".into())
    }
}

/// Corrélation d'un champ du sujet avec le champ de l'atlas lu aux positions `points` (sphère du sujet dans l'espace
/// de l'atlas).
fn correlation(loc: &SphereLocator, at: &[surfoxide_sphere::Location], atlas: &[f64], subject: &[f64]) -> f64 {
    let a: Vec<f64> = at.iter().map(|l| loc.interpolate(l, atlas)).collect();
    pearson(subject, &a)
}

pub(crate) type M3 = [[f64; 3]; 3];

/// Directions unitaires des sommets vus du centre de gravité des sommets.
pub(crate) fn directions(mesh: &TriMesh) -> Vec<V3> {
    let v = mesh.vertices();
    let n = v.len().max(1) as f64;
    let c: V3 = std::array::from_fn(|k| v.iter().map(|p| p[k]).sum::<f64>() / n);
    v.iter()
        .map(|p| {
            let d: V3 = std::array::from_fn(|k| p[k] - c[k]);
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-300);
            d.map(|x| x / l)
        })
        .collect()
}

pub(crate) fn apply(r: &M3, p: V3) -> V3 {
    std::array::from_fn(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2])
}

fn transpose(r: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]))
}

fn product(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Rotation R qui minimise Σ |R uᵢ − dᵢ|² (méthode des quaternions de Horn ; vecteur propre de la plus grande valeur
/// propre de la matrice 4 × 4, par la méthode de Jacobi).
#[allow(clippy::needless_range_loop)]
pub(crate) fn best_rotation(u: &[V3], d: &[V3]) -> M3 {
    let mut s = [[0.0; 3]; 3];
    for (a, b) in u.iter().zip(d) {
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += a[i] * b[j];
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    let mut n = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
    ];
    let mut vecs = [[0.0; 4]; 4];
    for (i, row) in vecs.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..100 {
        let mut off = 0.0;
        for p in 0..4 {
            for q in p + 1..4 {
                off += n[p][q] * n[p][q];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if n[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (n[q][q] - n[p][p]) / (2.0 * n[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..4 {
                    let (a, b) = (n[k][p], n[k][q]);
                    n[k][p] = c * a - sn * b;
                    n[k][q] = sn * a + c * b;
                }
                for k in 0..4 {
                    let (a, b) = (n[p][k], n[q][k]);
                    n[p][k] = c * a - sn * b;
                    n[q][k] = sn * a + c * b;
                }
                for row in vecs.iter_mut() {
                    let (a, b) = (row[p], row[q]);
                    row[p] = c * a - sn * b;
                    row[q] = sn * a + c * b;
                }
            }
        }
    }
    let k = (0..4).max_by(|&a, &b| n[a][a].total_cmp(&n[b][b])).unwrap_or(0);
    let (w, x, y, z) = (vecs[0][k], vecs[1][k], vecs[2][k], vecs[3][k]);
    [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

/// Cosinus médian entre les directions `u` tournées par `r` et les directions `d`.
fn median_cos(r: &M3, u: &[V3], d: &[V3]) -> f64 {
    let mut c: Vec<f64> = u
        .iter()
        .zip(d)
        .map(|(a, b)| {
            let a = apply(r, *a);
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        })
        .collect();
    c.sort_by(f64::total_cmp);
    c[c.len() / 2]
}

pub(crate) const IDENTITY: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Oriente la sphère d'un sujet comme celle de l'atlas : la paramétrisation sphérique n'est définie qu'à une rotation
/// près (perçage, équilibrage), alors que newMSM, comme l'atlas, suppose les directions de la sphère proches de celles
/// de l'anatomie. Rs aligne les directions de la sphère du sujet sur celles de sa blanche (vues de son centre de
/// gravité), Ra celles de la sphère de l'atlas sur sa blanche ; les deux blanches sont supposées dans des repères
/// d'orientation voisine (RAS), et la sphère orientée est Raᵀ Rs u. newMSM rattrape ensuite le reste (étape affine).
fn orient(sphere: &TriMesh, surface: &TriMesh, atlas: &Atlas) -> Result<(TriMesh, serde_json::Value), String> {
    if surface.faces() != sphere.faces() {
        return Err("la surface et la sphère du sujet n'ont pas la même triangulation".into());
    }
    let (u, d) = (directions(sphere), directions(surface));
    let rs = best_rotation(&u, &d);
    let (ua, da) = (directions(&atlas.sphere), directions(&atlas.white));
    let ra = best_rotation(&ua, &da);
    let r = product(&transpose(&ra), &rs);
    let angle = (((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0))
        .acos()
        .to_degrees();
    let oriented = TriMesh::new(
        on_sphere(sphere).vertices().iter().map(|&p| apply(&r, p)).collect(),
        sphere.faces().to_vec(),
    )
    .map_err(|e| format!("sphère orientée : {e:?}"))?;
    let report = serde_json::json!({
        "subject_cos_raw": median_cos(&IDENTITY, &u, &d),
        "subject_cos_rotated": median_cos(&rs, &u, &d),
        "atlas_cos_raw": median_cos(&IDENTITY, &ua, &da),
        "atlas_cos_rotated": median_cos(&ra, &ua, &da),
        "rotation_deg": angle,
    });
    println!(
        "orientation : sphère du sujet tournée de {angle:.1}° (cosinus médian sphère–blanche {:.3} → {:.3} ; atlas {:.3} → {:.3})",
        report["subject_cos_raw"].as_f64().unwrap_or(f64::NAN),
        report["subject_cos_rotated"].as_f64().unwrap_or(f64::NAN),
        report["atlas_cos_raw"].as_f64().unwrap_or(f64::NAN),
        report["atlas_cos_rotated"].as_f64().unwrap_or(f64::NAN),
    );
    Ok((oriented, report))
}

pub fn run(args: &RegisterArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let (sphere, meta) = read_surface(&args.sphere)?;
    let left = hemi_of(args, &meta)?;
    let n = sphere.n_vertices();
    let sulc = read_field(&args.sulc, n)?;
    let curv = args.curv.as_deref().map(|p| read_field(p, n)).transpose()?;
    let atlas = load_atlas(&args.msm.atlas_dir, args.atlas, left)?;
    let (surface, _) = read_surface(&args.surface)?;
    let (oriented, orientation) = orient(&sphere, &surface, &atlas)?;
    let work = with_suffix(&args.out, "_newmsm");
    let (reg, stages) = register_sphere(&args.msm, &work, &oriented, &sulc, curv.as_deref(), &atlas, left)?;
    let check = sphere_check(&oriented, &reg)?;

    // Corrélations : sphère du sujet telle quelle, orientée (avant newMSM) et recalée.
    let atlas_loc = SphereLocator::new(&atlas.sphere);
    let raw = atlas_loc.locate_all(on_sphere(&sphere).vertices());
    let before = atlas_loc.locate_all(oriented.vertices());
    let after = atlas_loc.locate_all(reg.vertices());
    let mut corr = serde_json::json!({
        "sulc_raw": correlation(&atlas_loc, &raw, &atlas.sulc, &sulc),
        "sulc_before": correlation(&atlas_loc, &before, &atlas.sulc, &sulc),
        "sulc_after": correlation(&atlas_loc, &after, &atlas.sulc, &sulc),
    });
    if let Some(c) = &curv {
        corr["curv_before"] = correlation(&atlas_loc, &before, &atlas.curv, c).into();
        corr["curv_after"] = correlation(&atlas_loc, &after, &atlas.curv, c).into();
    }
    println!(
        "corrélation du sulc avec l'atlas : {:.3} brute, {:.3} orientée (avant newMSM), {:.3} après",
        corr["sulc_raw"].as_f64().unwrap_or(f64::NAN),
        corr["sulc_before"].as_f64().unwrap_or(f64::NAN),
        corr["sulc_after"].as_f64().unwrap_or(f64::NAN)
    );

    // Sorties : sphère recalée, champs de l'atlas sur le sujet, champs du sujet sur l'atlas.
    let path = with_suffix(&args.out, "_sphere.reg.surf.gii");
    let mut m = sphere_meta(left);
    m.other.insert(
        "Generator".into(),
        format!(
            "surfoxide {} (newMSM, atlas dHCP semaine {})",
            env!("CARGO_PKG_VERSION"),
            args.atlas
        ),
    );
    gifti::write_surface(&path, &reg, &m).map_err(|e| format!("{}: {e}", path.display()))?;
    let field = |name: &str, values: Vec<f64>| VertexField {
        name: name.into(),
        values,
    };
    let on_subject = vec![
        field(
            "sulc",
            after.iter().map(|l| atlas_loc.interpolate(l, &atlas.sulc)).collect(),
        ),
        field(
            "curvature",
            after.iter().map(|l| atlas_loc.interpolate(l, &atlas.curv)).collect(),
        ),
    ];
    let mut fm = SurfaceMeta::hemisphere(left, "GrayWhite");
    fm.other
        .insert("Source".into(), format!("atlas fœtal dHCP, semaine {}", args.atlas));
    let p2 = with_suffix(&args.out, "_desc-atlas.shape.gii");
    gifti::write_fields(&p2, &on_subject, &fm).map_err(|e| format!("{}: {e}", p2.display()))?;
    let reg_loc = SphereLocator::new(&reg);
    let at_atlas = reg_loc.locate_all(atlas.sphere.vertices());
    let mut on_atlas = vec![field(
        "sulc",
        at_atlas.iter().map(|l| reg_loc.interpolate(l, &sulc)).collect(),
    )];
    if let Some(c) = &curv {
        on_atlas.push(field(
            "curv",
            at_atlas.iter().map(|l| reg_loc.interpolate(l, c)).collect(),
        ));
    }
    let mut am = SurfaceMeta::hemisphere(left, "GrayWhite");
    am.other
        .insert("Space".into(), format!("atlas fœtal dHCP, semaine {}", args.atlas));
    let p3 = with_suffix(&args.out, &format!("_space-dhcpweek{}.shape.gii", args.atlas));
    gifti::write_fields(&p3, &on_atlas, &am).map_err(|e| format!("{}: {e}", p3.display()))?;

    let secs = t0.elapsed().as_secs_f64();
    let value = serde_json::json!({
        "sphere": args.sphere.display().to_string(),
        "atlas_week": args.atlas,
        "newmsm_threads": args.msm.threads.max(1),
        "hemi": if left { "L" } else { "R" },
        "vertices": n,
        "orientation": orientation,
        "stages": stages,
        "registered": check,
        "valid": check["flipped"] == 0,
        "correlation": corr,
        "seconds": secs,
    });
    write_json(&with_suffix(&args.out, "_register.json"), &value)?;
    if !args.msm.keep {
        let _ = std::fs::remove_dir_all(&work);
    }
    println!(
        "écrit : {}, {}, {} ({secs:.1} s)",
        path.display(),
        p2.display(),
        p3.display()
    );
    Ok(())
}

/// Distances de `targets` (points de la surface `surface`, localisés dans les faces `faces`) aux sommets de même
/// indice : euclidienne et par le plus court chemin le long des arêtes jusqu'à un coin de la face puis en ligne droite
/// (majorant de la géodésique) ; le chemin est cherché jusqu'à `limit` mm (au-delà : infini).
fn path_errors(surface: &TriMesh, targets: &[(u32, V3)], limit: f64) -> Vec<(f64, f64)> {
    let v = surface.vertices();
    let n = v.len();
    let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    let d = |a: usize, b: usize| {
        let (p, q) = (v[a], v[b]);
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    for f in surface.faces() {
        for k in 0..3 {
            let (a, b) = (f[k] as usize, f[(k + 1) % 3] as usize);
            adj[a].push((b as u32, d(a, b)));
            adj[b].push((a as u32, d(a, b)));
        }
    }
    for a in adj.iter_mut() {
        a.sort_by_key(|x| x.0);
        a.dedup_by_key(|x| x.0);
    }
    let faces = surface.faces();
    targets
        .par_iter()
        .enumerate()
        .map(|(i, &(face, q))| {
            let p = v[i];
            let euclid = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
            let corners = faces[face as usize];
            let mut dist: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
            let mut heap = std::collections::BinaryHeap::new();
            heap.push((std::cmp::Reverse(OrdF(0.0)), i as u32));
            dist.insert(i as u32, 0.0);
            let mut best = f64::INFINITY;
            let mut found = 0;
            while let Some((std::cmp::Reverse(OrdF(du)), u)) = heap.pop() {
                if du > limit || du >= best {
                    break;
                }
                if du > dist[&u] {
                    continue;
                }
                if corners.contains(&u) {
                    let c = v[u as usize];
                    let to_q = ((c[0] - q[0]).powi(2) + (c[1] - q[1]).powi(2) + (c[2] - q[2]).powi(2)).sqrt();
                    best = best.min(du + to_q);
                    found += 1;
                    if found == 3 {
                        break;
                    }
                }
                for &(w, l) in &adj[u as usize] {
                    let nd = du + l;
                    if dist.get(&w).is_none_or(|&x| nd < x) {
                        dist.insert(w, nd);
                        heap.push((std::cmp::Reverse(OrdF(nd)), w));
                    }
                }
            }
            (euclid, best)
        })
        .collect()
}

#[derive(PartialEq)]
struct OrdF(f64);
impl Eq for OrdF {}
impl PartialOrd for OrdF {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

pub(crate) fn quantiles(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    (q(0.5), q(0.95), q(1.0))
}

pub fn run_synthetic(args: &SyntheticArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let left = parse_hemi(&args.hemi)?;
    let atlas = load_atlas(&args.msm.atlas_dir, args.atlas, left)?;
    // Sujet synthétique : l'atlas lui-même, sa sphère déformée par un champ lisse connu. Le recalage parfait renvoie
    // chaque sommet à sa place sur la sphère de l'atlas.
    let warped = TriMesh::new(
        smooth_warp(
            on_sphere(&atlas.sphere).vertices(),
            args.amplitude,
            args.rotation.to_radians(),
        ),
        atlas.sphere.faces().to_vec(),
    )
    .map_err(|e| format!("sphère déformée : {e:?}"))?;
    let wcheck = surfoxide_sphere::distortion(&atlas.sphere, &warped)?;
    if wcheck.flipped > 0 {
        return Err(format!(
            "déformation synthétique non bijective ({} triangles retournés) : réduire --amplitude",
            wcheck.flipped
        ));
    }
    let p = with_suffix(&args.out, "_warped.sphere.surf.gii");
    gifti::write_surface(&p, &warped, &sphere_meta(left)).map_err(|e| format!("{}: {e}", p.display()))?;
    // Même chaîne qu'un sujet : orientation par la blanche (celle de l'atlas), puis newMSM.
    let (oriented, orientation) = orient(&warped, &atlas.white, &atlas)?;
    let work = with_suffix(&args.out, "_newmsm");
    let (reg, stages) = register_sphere(
        &args.msm,
        &work,
        &oriented,
        &atlas.sulc,
        Some(&atlas.curv),
        &atlas,
        left,
    )?;
    let check = sphere_check(&oriented, &reg)?;
    let p = with_suffix(&args.out, "_sphere.reg.surf.gii");
    gifti::write_surface(&p, &reg, &sphere_meta(left)).map_err(|e| format!("{}: {e}", p.display()))?;

    // Erreur : point de la surface médiane de l'atlas où tombe chaque sommet, rapporté au sommet lui-même.
    let loc = SphereLocator::new(&atlas.sphere);
    let mid = atlas.midthickness.vertices();
    let errors = |points: &[V3], limit: f64| {
        let targets: Vec<(u32, V3)> = loc
            .locate_all(points)
            .iter()
            .map(|l| (l.face, loc.point_on(l, mid)))
            .collect();
        path_errors(&atlas.midthickness, &targets, limit)
    };
    let before = errors(warped.vertices(), 0.0);
    let (o50, o95, _) = quantiles(errors(oriented.vertices(), 0.0).iter().map(|e| e.0).collect());
    let after = errors(reg.vertices(), 60.0);
    let (b50, b95, _) = quantiles(before.iter().map(|e| e.0).collect());
    let (e50, e95, emax) = quantiles(after.iter().map(|e| e.0).collect());
    let (g50, g95, _) = quantiles(after.iter().map(|e| e.1).collect());
    let unreached = after.iter().filter(|e| !e.1.is_finite()).count();
    println!(
        "vérité synthétique (atlas semaine {}, {}) : avant recalage, écart euclidien médian {b50:.2} mm (95e centile {b95:.2}), {o50:.2} mm après orientation (95e {o95:.2}) ; après, euclidien médian {e50:.2} mm (95e {e95:.2}, max {emax:.2}), chemin sur la surface médiane médian {g50:.2} mm (95e {g95:.2}, {unreached} au-delà de 60 mm)",
        args.atlas,
        if left { "gauche" } else { "droit" }
    );
    let secs = t0.elapsed().as_secs_f64();
    let value = serde_json::json!({
        "atlas_week": args.atlas,
        "hemi": if left { "L" } else { "R" },
        "amplitude": args.amplitude,
        "rotation_deg": args.rotation,
        "warp_area_log_median": wcheck.area_log_median,
        "stages": stages,
        "registered": check,
        "orientation": orientation,
        "before": { "euclid_median": b50, "euclid_p95": b95 },
        "oriented": { "euclid_median": o50, "euclid_p95": o95 },
        "after": {
            "euclid_median": e50, "euclid_p95": e95, "euclid_max": emax,
            "path_median": g50, "path_p95": g95, "path_unreached": unreached,
        },
        "criterion_1mm": g50 <= 1.0,
        "seconds": secs,
    });
    write_json(&with_suffix(&args.out, "_register.json"), &value)?;
    if !args.msm.keep {
        let _ = std::fs::remove_dir_all(&work);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    #[test]
    fn depliage_local_d_un_pli() {
        let s = icosphere(5, RADIUS);
        let mut p = s.vertices().to_vec();
        // Un sommet poussé au-delà de ses voisins : quelques faces retournées.
        let f = s.faces()[100];
        let (a, b) = (f[0] as usize, f[1] as usize);
        let t: V3 = std::array::from_fn(|k| p[a][k] + 1.8 * (p[b][k] - p[a][k]));
        let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        p[a] = t.map(|x| x * RADIUS / l);
        let before = p.clone();
        let (start, left, _) = local_unfold(&mut p, s.faces());
        assert!(start > 0 && left == 0, "{start} → {left}");
        let max = p
            .iter()
            .zip(&before)
            .map(|(x, y)| ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt())
            .fold(0.0, f64::max);
        assert!(max < 10.0, "déplacement {max}");
    }

    #[test]
    fn rotation_de_horn_retrouvee() {
        let s = icosphere(3, 1.0);
        let u = directions(&s);
        // Rotation connue de 115° autour d'un axe quelconque.
        let a = [0.3f64, -0.5, 0.81];
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let a = a.map(|x| x / l);
        let (sn, c) = 115f64.to_radians().sin_cos();
        let r: M3 = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let k = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]];
                let id = if i == j { 1.0 } else { 0.0 };
                c * id + sn * k[i][j] + (1.0 - c) * a[i] * a[j]
            })
        });
        let d: Vec<V3> = u.iter().map(|&p| apply(&r, p)).collect();
        let e = best_rotation(&u, &d);
        for i in 0..3 {
            for j in 0..3 {
                assert!((e[i][j] - r[i][j]).abs() < 1e-9, "{e:?} contre {r:?}");
            }
        }
        assert!((median_cos(&e, &u, &d) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn chemin_le_long_des_aretes() {
        let s = icosphere(3, 50.0);
        let v = s.vertices();
        // Cible : le sommet lui-même (erreur nulle), puis un sommet voisin (chemin = longueur de l'arête).
        let f0 = s.faces()[0];
        let targets: Vec<(u32, V3)> = (0..v.len())
            .map(|i| {
                let k = s.faces().iter().position(|f| f.contains(&(i as u32))).unwrap();
                (k as u32, v[i])
            })
            .collect();
        assert!(path_errors(&s, &targets, 10.0).iter().all(|e| e.0 == 0.0 && e.1 == 0.0));
        let (a, b) = (f0[0] as usize, f0[1] as usize);
        let mut t = targets.clone();
        t[a] = (0, v[b]);
        let e = path_errors(&s, &t, 100.0)[a];
        let edge = ((v[a][0] - v[b][0]).powi(2) + (v[a][1] - v[b][1]).powi(2) + (v[a][2] - v[b][2]).powi(2)).sqrt();
        assert!((e.0 - edge).abs() < 1e-12 && (e.1 - edge).abs() < 1e-12);
        // Au-delà de la limite : infini.
        // Cible dans une face lointaine, au-delà de la limite : infini ; en deçà, au moins l'écart euclidien.
        let k = s
            .faces()
            .iter()
            .position(|f| {
                !f.contains(&(a as u32))
                    && f.iter().all(|&x| {
                        let p = v[x as usize];
                        (p[0] + v[a][0]).abs() + (p[1] + v[a][1]).abs() + (p[2] + v[a][2]).abs() < 30.0
                    })
            })
            .unwrap();
        let far = s.faces()[k][0] as usize;
        t[a] = (k as u32, v[far]);
        assert!(path_errors(&s, &t, 20.0)[a].1.is_infinite());
        let e = path_errors(&s, &t, 1000.0)[a];
        assert!(e.1.is_finite() && e.1 >= e.0 && e.1 < 1.2 * std::f64::consts::PI * 50.0);
        assert!(standardize(&[1.0, 2.0, 3.0]).iter().sum::<f64>().abs() < 1e-12);
    }
}
