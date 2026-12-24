//! `surfoxide-sphere` : paramétrisation sphérique conforme d'une surface de genre 0 (plan d'intégration, I2).
//!
//! Méthode d'Angenent, Haker et al. (« Conformal geometry and brain flattening », MICCAI 1999 ; Haker et al.,
//! IEEE TMI 2000) : on perce la surface en un point p d'une face, on résout l'équation de Laplace discrète
//! (poids cotangents) avec pour second membre la dérivée de la distribution de Dirac en p,
//! L z = (∂/∂u − i ∂/∂v) δ_p, ce qui donne une application conforme de la surface percée sur tout le plan ; la
//! projection stéréographique inverse l'envoie sur la sphère, p au pôle nord. Une similitude du plan (translation,
//! homothétie : transformation de Möbius, donc encore conforme) équilibre ensuite l'aire autour de l'équateur.
//!
//! Le contrat de surfoxide garantit ce que la méthode demande : surface fermée, 2-variété, orientée, de genre 0.
//! La sphère a la même triangulation que la surface ; son bilan ([`SphereReport`]) compte les triangles retournés et
//! mesure les distorsions d'aire et d'angle.

use surfoxide_core::TriMesh;
use surfoxide_metrics::sparse::{conjugate_gradient, Csr};

pub mod relax;
pub mod resample;
pub use relax::{relax, RelaxParams, RelaxReport};
pub use resample::{pearson, resample, smooth_warp, Location, SphereLocator};

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Réglages de la paramétrisation.
#[derive(Debug, Clone, Copy)]
pub struct SphereParams {
    /// Rayon de la sphère de sortie (mm) ; 100 comme les sphères du dHCP, de FreeSurfer et de newMSM.
    pub radius: f64,
    /// Tolérance relative du gradient conjugué.
    pub tol: f64,
    /// Nombre maximal d'itérations du gradient conjugué.
    pub max_iter: usize,
}

impl Default for SphereParams {
    fn default() -> Self {
        Self {
            radius: 100.0,
            tol: 1e-10,
            max_iter: 50_000,
        }
    }
}

/// Bilan d'une sphère rapportée à sa surface d'origine (même triangulation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereReport {
    /// Triangles retournés ou dégénérés sur la sphère (orientation non positive).
    pub flipped: usize,
    /// Distorsion d'aire : médiane sur les faces de |ln(aire sphère / aire surface)|, aires normalisées par l'aire
    /// totale.
    pub area_log_median: f64,
    /// Idem, 95e centile.
    pub area_log_p95: f64,
    /// Distorsion d'angle : moyenne sur les coins de |angle sphère − angle surface| (degrés).
    pub angle_mean_deg: f64,
    /// Itérations du gradient conjugué (somme des deux résolutions ; 0 pour un simple bilan).
    pub iterations: usize,
    /// Résidu relatif final le plus grand des deux résolutions.
    pub residual: f64,
}

/// Poids cotangents des arêtes : w_ij = (cot α + cot β) / 2, en triplets (i, j, w) avec i < j.
fn cotan_weights(mesh: &TriMesh) -> Vec<(u32, u32, f64)> {
    let v = mesh.vertices();
    let mut out = Vec::with_capacity(3 * mesh.n_faces());
    for f in mesh.faces() {
        for k in 0..3 {
            let (i, j, o) = (f[k], f[(k + 1) % 3], f[(k + 2) % 3]);
            let (a, b) = (sub(v[i as usize], v[o as usize]), sub(v[j as usize], v[o as usize]));
            let s = norm(cross(a, b));
            let cot = if s > 0.0 { dot(a, b) / s } else { 0.0 };
            out.push((i.min(j), i.max(j), 0.5 * cot));
        }
    }
    out
}

/// Second membre de Haker et al. pour un point de la face (A, B, C) : partie réelle et partie imaginaire.
fn dirac_derivative(mesh: &TriMesh, face: usize) -> ([u32; 3], [f64; 3], [f64; 3]) {
    let f = mesh.faces()[face];
    let v = mesh.vertices();
    let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
    let ab = sub(b, a);
    let lab = norm(ab);
    let theta = dot(sub(c, a), ab) / (lab * lab);
    let e = [a[0] + theta * ab[0], a[1] + theta * ab[1], a[2] + theta * ab[2]];
    let lce = norm(sub(c, e));
    (
        f,
        [-1.0 / lab, 1.0 / lab, 0.0],
        [(1.0 - theta) / lce, theta / lce, -1.0 / lce],
    )
}

/// Aire de chaque face.
fn face_areas(vertices: &[V3], faces: &[[u32; 3]]) -> Vec<f64> {
    faces
        .iter()
        .map(|f| {
            let (a, b, c) = (
                vertices[f[0] as usize],
                vertices[f[1] as usize],
                vertices[f[2] as usize],
            );
            0.5 * norm(cross(sub(b, a), sub(c, a)))
        })
        .collect()
}

/// Projection stéréographique inverse (pôle nord à l'infini) sur la sphère unité.
fn inverse_stereographic(x: f64, y: f64) -> V3 {
    let r2 = x * x + y * y;
    [2.0 * x / (1.0 + r2), 2.0 * y / (1.0 + r2), (r2 - 1.0) / (1.0 + r2)]
}

/// Plan → sphère : similitude d'équilibrage (translation au barycentre pondéré par les aires des sommets,
/// homothétie qui amène la cote moyenne pondérée à 0), projection stéréographique inverse, orientation rétablie par
/// une symétrie si besoin, rayon `radius`.
fn plane_to_sphere(mesh: &TriMesh, areas: &[f64], mut z: Vec<(f64, f64)>, radius: f64) -> Vec<V3> {
    let n = z.len();
    // Équilibrage par une similitude du plan : translation au barycentre pondéré par les aires des sommets, puis
    // homothétie qui amène la cote moyenne (pondérée) des sommets sur la sphère à 0.
    let mut vw = vec![0.0; n];
    for (f, a) in mesh.faces().iter().zip(areas) {
        for &i in f {
            vw[i as usize] += a / 3.0;
        }
    }
    let wsum: f64 = vw.iter().sum();
    let (cx, cy) = z
        .iter()
        .zip(&vw)
        .fold((0.0, 0.0), |(x, y), (p, w)| (x + w * p.0, y + w * p.1));
    for p in &mut z {
        p.0 -= cx / wsum;
        p.1 -= cy / wsum;
    }
    let mean_height = |s: f64| -> f64 {
        z.iter()
            .zip(&vw)
            .map(|(p, w)| w * inverse_stereographic(s * p.0, s * p.1)[2])
            .sum::<f64>()
            / wsum
    };
    let (mut lo, mut hi) = (-40.0f64, 40.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mean_height(mid.exp()) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = (0.5 * (lo + hi)).exp();
    let mut points: Vec<V3> = z.iter().map(|p| inverse_stereographic(s * p.0, s * p.1)).collect();
    // Orientation : la projection peut renverser l'orientation ; une symétrie (x → −x) la rétablit.
    let signed: f64 = mesh
        .faces()
        .iter()
        .map(|f| {
            dot(
                points[f[0] as usize],
                cross(points[f[1] as usize], points[f[2] as usize]),
            )
        })
        .sum();
    if signed < 0.0 {
        for p in &mut points {
            p[0] = -p[0];
        }
    }
    points
        .iter()
        .map(|p| [radius * p[0], radius * p[1], radius * p[2]])
        .collect()
}

/// Plongement plan, itérations et résidu du gradient conjugué.
type PlaneMap = (Vec<(f64, f64)>, usize, f64);

/// Bornes des poids du repli, en multiples de la moyenne des |cotangentes| : poids strictement positifs, et
/// système assez bien conditionné pour que le gradient conjugué le résolve sans retourner de triangle.
const FLOATER_BAND: (f64, f64) = (0.05, 20.0);

/// Somme des poids cotangents par arête, ramenés dans `band` × la moyenne des valeurs absolues : triplets
/// (i, j, w) avec i < j, une fois par arête. `(1, 1)` donne les poids uniformes de Tutte.
fn positive_weights(mesh: &TriMesh, band: (f64, f64)) -> Vec<(u32, u32, f64)> {
    let mut w = std::collections::BTreeMap::new();
    for (i, j, c) in cotan_weights(mesh) {
        *w.entry((i, j)).or_insert(0.0) += c;
    }
    let mean = w.values().map(|c: &f64| c.abs()).sum::<f64>() / w.len().max(1) as f64;
    let mean = mean.max(f64::MIN_POSITIVE);
    w.into_iter()
        .map(|((i, j), c)| (i, j, c.clamp(band.0 * mean, band.1 * mean)))
        .collect()
}

/// Plongement de Floater (repli) : la face `face` est retirée et ses trois sommets fixés sur un triangle
/// équilatéral (bord convexe), les autres sommets au barycentre de leurs voisins pour des poids strictement
/// positifs (cotangents rendus positifs) ; plongement plan sans retournement (théorème de Tutte et Floater).
fn floater_plane(mesh: &TriMesh, face: usize, params: &SphereParams, band: (f64, f64)) -> Result<PlaneMap, String> {
    let n = mesh.n_vertices();
    let f = mesh.faces()[face];
    // Sens horaire : la face retirée est la face extérieure du plan.
    let corner = |k: usize| {
        let a = (90.0 - 120.0 * k as f64).to_radians();
        (a.cos(), a.sin())
    };
    let mut fixed: Vec<Option<(f64, f64)>> = vec![None; n];
    for k in 0..3 {
        fixed[f[k] as usize] = Some(corner(k));
    }
    let mut index = vec![u32::MAX; n];
    let mut m = 0u32;
    for i in 0..n {
        if fixed[i].is_none() {
            index[i] = m;
            m += 1;
        }
    }
    let m = m as usize;
    let mut triplets = Vec::new();
    let mut bx = vec![0.0; m];
    let mut by = vec![0.0; m];
    for (i, j, w) in positive_weights(mesh, band) {
        let (i, j) = (i as usize, j as usize);
        for (a, b) in [(i, j), (j, i)] {
            if index[a] == u32::MAX {
                continue;
            }
            let ia = index[a];
            triplets.push((ia, ia, w));
            match fixed[b] {
                Some((x, y)) => {
                    bx[ia as usize] += w * x;
                    by[ia as usize] += w * y;
                }
                None => triplets.push((ia, index[b], -w)),
            }
        }
    }
    let lap = Csr::from_triplets(m, triplets);
    let sx = conjugate_gradient(&lap, &bx, params.tol * 1e-2, params.max_iter);
    let sy = conjugate_gradient(&lap, &by, params.tol * 1e-2, params.max_iter);
    let residual = sx.residual.max(sy.residual);
    if residual.is_nan() || residual >= 1e-6 {
        return Err(format!(
            "sphère (repli) : gradient conjugué non convergé (résidu {residual:.2e})"
        ));
    }
    let z = (0..n)
        .map(|i| match fixed[i] {
            Some(p) => p,
            None => (sx.x[index[i] as usize], sy.x[index[i] as usize]),
        })
        .collect();
    Ok((z, sx.iterations + sy.iterations, residual))
}

/// Sphère de repli ([`floater_plane`]) : même équilibrage que la sphère conforme. Rend la sphère et son bilan.
pub fn floater_sphere(mesh: &TriMesh, params: &SphereParams) -> Result<(TriMesh, SphereReport), String> {
    floater_sphere_at(mesh, params, default_face(&face_areas(mesh.vertices(), mesh.faces())))
}

/// Sphère de repli, face `face` retirée.
pub fn floater_sphere_at(
    mesh: &TriMesh,
    params: &SphereParams,
    face: usize,
) -> Result<(TriMesh, SphereReport), String> {
    if face >= mesh.n_faces() {
        return Err("sphère : face invalide".into());
    }
    let areas = face_areas(mesh.vertices(), mesh.faces());
    let (z, iterations, residual) = floater_plane(mesh, face, params, FLOATER_BAND)?;
    let vertices = plane_to_sphere(mesh, &areas, z, params.radius);
    let sphere = TriMesh::new(vertices, mesh.faces().to_vec()).map_err(|e| format!("sphère : {e}"))?;
    let mut report = distortion(mesh, &sphere)?;
    report.iterations = iterations;
    report.residual = residual;
    Ok((sphere, report))
}

/// Sphère conforme de `mesh` (surface fermée de genre 0), même triangulation, centrée en 0, de rayon
/// `params.radius`, orientée comme la surface. Rend la sphère et son bilan.
pub fn conformal_sphere(mesh: &TriMesh, params: &SphereParams) -> Result<(TriMesh, SphereReport), String> {
    if mesh.n_vertices() < 4 {
        return Err("sphère : surface trop petite".into());
    }
    let face = default_face(&face_areas(mesh.vertices(), mesh.faces()));
    conformal_sphere_at(mesh, params, face)
}

/// Au plus ce nombre de retournés dans la carte conforme : les calottes de Tutte s'en chargent, sans nouveau
/// perçage ni repli (chacun coûte une carte complète).
const FEW_FLIPS: usize = 100;

/// Point de perçage par défaut : face d'aire la plus proche de la moyenne (triangle bien formé).
fn default_face(areas: &[f64]) -> usize {
    let mean_area = areas.iter().sum::<f64>() / areas.len().max(1) as f64;
    (0..areas.len())
        .min_by(|&a, &b| (areas[a] - mean_area).abs().total_cmp(&(areas[b] - mean_area).abs()))
        .unwrap_or(0)
}

/// Face de perçage pour un nouvel essai : dans le plus grand amas de faces retournées (faces reliées par un sommet),
/// la face la plus proche, sur la surface, du centre de l'amas. Les retournements viennent surtout de régions
/// tassées par la carte (lobes en saillie, positions sous la précision du calcul) ; percer dans la région l'étale.
fn crowded_face(mesh: &TriMesh, flipped: &[usize]) -> Option<usize> {
    let v = mesh.vertices();
    let faces = mesh.faces();
    let mut by_vertex: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    for &k in flipped {
        for &i in &faces[k] {
            by_vertex.entry(i).or_default().push(k);
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut best: Vec<usize> = Vec::new();
    for &k0 in flipped {
        if !seen.insert(k0) {
            continue;
        }
        let mut comp = vec![k0];
        let mut i = 0;
        while i < comp.len() {
            let k = comp[i];
            i += 1;
            for &w in &faces[k] {
                for &k2 in &by_vertex[&w] {
                    if seen.insert(k2) {
                        comp.push(k2);
                    }
                }
            }
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    let centroid = |k: usize| {
        let f = faces[k];
        let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
        [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ]
    };
    let m = best.len() as f64;
    let c = best.iter().fold([0.0; 3], |s, &k| {
        let p = centroid(k);
        [s[0] + p[0] / m, s[1] + p[1] / m, s[2] + p[2] / m]
    });
    best.into_iter()
        .min_by(|&a, &b| norm(sub(centroid(a), c)).total_cmp(&norm(sub(centroid(b), c))))
}

/// Sphère conforme percée dans la face `face`.
pub fn conformal_sphere_at(
    mesh: &TriMesh,
    params: &SphereParams,
    face: usize,
) -> Result<(TriMesh, SphereReport), String> {
    let n = mesh.n_vertices();
    if n < 4 || face >= mesh.n_faces() {
        return Err("sphère : surface trop petite ou face de perçage invalide".into());
    }
    let v = mesh.vertices();
    let areas = face_areas(v, mesh.faces());
    let (fv, br, bi) = dirac_derivative(mesh, face);
    // Jauge : le sommet le plus éloigné de la face percée est fixé à 0 (le système réduit est défini positif).
    let centre = {
        let p: Vec<V3> = fv.iter().map(|&i| v[i as usize]).collect();
        [
            (p[0][0] + p[1][0] + p[2][0]) / 3.0,
            (p[0][1] + p[1][1] + p[2][1]) / 3.0,
            (p[0][2] + p[1][2] + p[2][2]) / 3.0,
        ]
    };
    let pin = (0..n)
        .max_by(|&a, &b| norm(sub(v[a], centre)).total_cmp(&norm(sub(v[b], centre))))
        .unwrap();
    let index = |i: usize| -> Option<u32> {
        match i.cmp(&pin) {
            std::cmp::Ordering::Less => Some(i as u32),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(i as u32 - 1),
        }
    };
    let mut triplets = Vec::new();
    for (i, j, w) in cotan_weights(mesh) {
        let (ii, jj) = (index(i as usize), index(j as usize));
        if let Some(a) = ii {
            triplets.push((a, a, w));
        }
        if let Some(b) = jj {
            triplets.push((b, b, w));
        }
        if let (Some(a), Some(b)) = (ii, jj) {
            triplets.push((a, b, -w));
            triplets.push((b, a, -w));
        }
    }
    let lap = Csr::from_triplets(n - 1, triplets);
    let mut rhs_r = vec![0.0; n - 1];
    let mut rhs_i = vec![0.0; n - 1];
    for k in 0..3 {
        if let Some(a) = index(fv[k] as usize) {
            rhs_r[a as usize] += br[k];
            rhs_i[a as usize] += bi[k];
        }
    }
    let sr = conjugate_gradient(&lap, &rhs_r, params.tol, params.max_iter);
    let si = conjugate_gradient(&lap, &rhs_i, params.tol, params.max_iter);
    let residual = sr.residual.max(si.residual);
    if residual.is_nan() || residual >= 1e-6 {
        return Err(format!(
            "sphère : gradient conjugué non convergé (résidu {residual:.2e})"
        ));
    }
    let z: Vec<(f64, f64)> = (0..n)
        .map(|i| match index(i) {
            Some(a) => (sr.x[a as usize], si.x[a as usize]),
            None => (0.0, 0.0),
        })
        .collect();
    let vertices = plane_to_sphere(mesh, &areas, z, params.radius);
    let sphere = TriMesh::new(vertices, mesh.faces().to_vec()).map_err(|e| format!("sphère : {e}"))?;
    let mut report = distortion(mesh, &sphere)?;
    report.iterations = sr.iterations + si.iterations;
    report.residual = residual;
    Ok((sphere, report))
}

/// Sphère conforme ([`conformal_sphere`]) puis relaxée ([`relax`]) : retournements défaits, distorsion d'aire réduite
/// sans retournement. Rend la sphère, son bilan final et celui de la relaxation.
pub fn relaxed_sphere(
    mesh: &TriMesh,
    params: &SphereParams,
    relax_params: &RelaxParams,
) -> Result<(TriMesh, SphereReport, RelaxReport), String> {
    let mut face = default_face(&face_areas(mesh.vertices(), mesh.faces()));
    let (mut sphere, mut conformal) = conformal_sphere_at(mesh, params, face)?;
    let conformal_flipped = conformal.flipped;
    let mut fallback = false;
    // Carte conforme avec plus de FEW_FLIPS retournements : nouveaux perçages dans le plus grand amas retourné (au plus trois), puis
    // plongement de Floater à poids positifs ; chaque essai n'est gardé que s'il a moins de retournés.
    let mut punctures = 1;
    let mut tried = vec![face];
    while conformal.flipped > FEW_FLIPS && punctures < 4 {
        let flipped = relax::flipped_faces(sphere.vertices(), sphere.faces());
        let Some(next) = crowded_face(mesh, &flipped) else {
            break;
        };
        if tried.contains(&next) {
            break;
        }
        tried.push(next);
        punctures += 1;
        if let Ok((s, r)) = conformal_sphere_at(mesh, params, next) {
            if r.flipped < conformal.flipped {
                sphere = s;
                conformal = r;
                face = next;
            }
        }
    }
    if conformal.flipped > FEW_FLIPS {
        if let Ok((s, r)) = floater_sphere_at(mesh, params, face) {
            if r.flipped < conformal.flipped {
                sphere = s;
                conformal = r;
                fallback = true;
            }
        }
    }
    let (mut points, faces) = sphere.into_parts();
    let (centre_before, centre_after) = mobius_centre(&mut points, mesh);
    let mut r = relax(&mut points, &faces, mesh.vertices(), params.radius, relax_params);
    r.conformal_flipped = conformal_flipped;
    r.fallback = fallback;
    r.punctures = punctures;
    r.centre_before = centre_before;
    r.centre_after = centre_after;
    let sphere = TriMesh::new(points, faces).map_err(|e| format!("sphère : {e}"))?;
    let mut report = distortion(mesh, &sphere)?;
    report.iterations = conformal.iterations;
    report.residual = conformal.residual;
    Ok((sphere, report, r))
}

/// Aires des sommets (tiers des aires des faces voisines).
fn vertex_areas(vertices: &[V3], faces: &[[u32; 3]]) -> Vec<f64> {
    let mut w = vec![0.0; vertices.len()];
    for (f, a) in faces.iter().zip(face_areas(vertices, faces)) {
        for &i in f {
            w[i as usize] += a / 3.0;
        }
    }
    w
}

/// Centre de masse de `points` (sphère de rayon quelconque centrée en 0), pondéré par `weights`, ramené au rayon 1.
fn weighted_centre(points: &[V3], weights: &[f64]) -> V3 {
    let wsum: f64 = weights.iter().sum();
    let mut c = [0.0; 3];
    for (p, w) in points.iter().zip(weights) {
        let r = norm(*p);
        for k in 0..3 {
            c[k] += w * p[k] / r;
        }
    }
    [c[0] / wsum, c[1] / wsum, c[2] / wsum]
}

/// Transformation de Möbius de la boule unité qui envoie `c` (|c| < 1) en 0, restreinte à la sphère unité :
/// x ↦ (1 − |c|²)(x − c)/|x − c|² − c. Conforme, elle garde l'orientation.
fn mobius(x: V3, c: V3) -> V3 {
    let d = sub(x, c);
    let k = (1.0 - dot(c, c)) / dot(d, d);
    [k * d[0] - c[0], k * d[1] - c[1], k * d[2] - c[2]]
}

/// Normalisation de Möbius : ramène en 0 le centre de masse de la sphère pondéré par les aires des sommets de
/// `surface` (mesure d'aire de la surface transportée sur la sphère). Une carte conforme de la sphère n'est définie
/// qu'à une transformation de Möbius près, et l'équilibrage dans le plan dépend du point de perçage : sans cette
/// normalisation, deux perçages, ou un simple remaillage, donnent des sphères qui diffèrent de 5 à 30° après la
/// meilleure rotation. Le résultat ne dépend plus que de la surface, à une rotation près. Rend la norme du centre
/// avant et après.
pub fn mobius_centre(points: &mut [V3], surface: &TriMesh) -> (f64, f64) {
    let weights = vertex_areas(surface.vertices(), surface.faces());
    let radius = points.iter().map(|p| norm(*p)).sum::<f64>() / points.len().max(1) as f64;
    let mut unit: Vec<V3> = points
        .iter()
        .map(|p| {
            let r = norm(*p);
            [p[0] / r, p[1] / r, p[2] / r]
        })
        .collect();
    let mut c = weighted_centre(&unit, &weights);
    let before = norm(c);
    for _ in 0..100 {
        let n = norm(c);
        if n < 1e-9 {
            break;
        }
        // Pas de Newton approché : déplacer de c ; amorti s'il ne réduit pas le décentrage.
        let mut step = 1.0;
        loop {
            let cc = if n * step < 0.95 {
                [c[0] * step, c[1] * step, c[2] * step]
            } else {
                let s = 0.95 / n;
                [c[0] * s, c[1] * s, c[2] * s]
            };
            let moved: Vec<V3> = unit.iter().map(|&x| mobius(x, cc)).collect();
            let c2 = weighted_centre(&moved, &weights);
            if norm(c2) < n || step < 1e-3 {
                unit = moved;
                c = c2;
                break;
            }
            step *= 0.5;
        }
    }
    for (p, u) in points.iter_mut().zip(&unit) {
        let r = norm(*u);
        *p = [radius * u[0] / r, radius * u[1] / r, radius * u[2] / r];
    }
    (before, norm(c))
}

/// Angles des coins d'une face (radians).
fn corner_angles(a: V3, b: V3, c: V3) -> [f64; 3] {
    let ang = |p: V3, q: V3, r: V3| {
        let (u, w) = (sub(q, p), sub(r, p));
        norm(cross(u, w)).atan2(dot(u, w))
    };
    [ang(a, b, c), ang(b, c, a), ang(c, a, b)]
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let (i, t) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < sorted.len() {
        sorted[i] * (1.0 - t) + sorted[i + 1] * t
    } else {
        sorted[i]
    }
}

/// Bilan de `sphere` (centrée en 0) rapportée à `surface` : même triangulation exigée.
pub fn distortion(surface: &TriMesh, sphere: &TriMesh) -> Result<SphereReport, String> {
    if surface.n_vertices() != sphere.n_vertices() || surface.faces() != sphere.faces() {
        return Err("sphère : la sphère et la surface n'ont pas la même triangulation".into());
    }
    let (sv, pv) = (surface.vertices(), sphere.vertices());
    let faces = surface.faces();
    let (sa, pa) = (face_areas(sv, faces), face_areas(pv, faces));
    let (st, pt): (f64, f64) = (sa.iter().sum(), pa.iter().sum());
    let mut flipped = 0;
    let mut logs = Vec::with_capacity(faces.len());
    let mut angle_sum = 0.0;
    for (k, f) in faces.iter().enumerate() {
        let (a, b, c) = (pv[f[0] as usize], pv[f[1] as usize], pv[f[2] as usize]);
        // Orientation sur la sphère : la normale du triangle pointe vers l'extérieur.
        let normal = cross(sub(b, a), sub(c, a));
        let centre = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
        if dot(normal, centre) <= 0.0 {
            flipped += 1;
        }
        let ratio = (pa[k] / pt) / (sa[k] / st);
        logs.push(if ratio > 0.0 { ratio.ln().abs() } else { f64::INFINITY });
        let (x, y) = (
            corner_angles(a, b, c),
            corner_angles(sv[f[0] as usize], sv[f[1] as usize], sv[f[2] as usize]),
        );
        angle_sum += (0..3).map(|i| (x[i] - y[i]).abs()).sum::<f64>();
    }
    logs.sort_by(f64::total_cmp);
    Ok(SphereReport {
        flipped,
        area_log_median: quantile(&logs, 0.5),
        area_log_p95: quantile(&logs, 0.95),
        angle_mean_deg: angle_sum.to_degrees() / (3 * faces.len()).max(1) as f64,
        iterations: 0,
        residual: 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    fn transformed(mesh: &TriMesh, f: impl Fn(V3) -> V3) -> TriMesh {
        TriMesh::new(mesh.vertices().iter().map(|&p| f(p)).collect(), mesh.faces().to_vec()).unwrap()
    }

    #[test]
    fn une_sphere_reste_une_sphere_sans_distorsion() {
        let s = icosphere(5, 30.0);
        let (sphere, r) = conformal_sphere(&s, &SphereParams::default()).unwrap();
        assert_eq!(r.flipped, 0);
        for p in sphere.vertices() {
            assert!((norm(*p) - 100.0).abs() < 1e-9);
        }
        // Une sphère est sa propre image conforme à une transformation de Möbius près. L'erreur de discrétisation
        // est d'ordre 1 (niveaux 3, 4, 5 de l'icosphère : angle moyen 3,7°, 2,0°, 1,0°), concentrée autour du point
        // de perçage (pôle nord).
        assert!(r.angle_mean_deg < 1.5, "angle {}", r.angle_mean_deg);
        assert!(r.area_log_median < 0.01, "aire {}", r.area_log_median);
        assert!(sphere.signed_volume() > 0.0);
    }

    #[test]
    fn ellipsoide_bosselee_sans_triangle_retourne() {
        let s = transformed(&icosphere(5, 1.0), |p| {
            let bump = 1.0 + 0.15 * (5.0 * p[0]).sin() * (4.0 * p[1]).cos();
            [40.0 * p[0] * bump, 25.0 * p[1] * bump, 18.0 * p[2] * bump]
        });
        assert!(s.signed_volume() > 0.0);
        let (sphere, r) = conformal_sphere(&s, &SphereParams::default()).unwrap();
        assert_eq!(r.flipped, 0);
        assert!(sphere.signed_volume() > 0.0);
        // Conforme : angles préservés à quelques degrés près, alors que l'aire se déforme.
        assert!(r.angle_mean_deg < 2.0, "angle {}", r.angle_mean_deg);
        assert!(r.area_log_median > 0.05);
    }

    #[test]
    fn orientation_conservee_pour_une_surface_retournee() {
        let mut s = transformed(&icosphere(3, 1.0), |p| [20.0 * p[0], 12.0 * p[1], 9.0 * p[2]]);
        s.flip_orientation();
        let (sphere, r) = conformal_sphere(&s, &SphereParams::default()).unwrap();
        // Surface orientée vers l'intérieur : la sphère l'est aussi (même triangulation), sans triangle retourné au
        // sens de cette orientation, puisque le bilan suit l'orientation des faces.
        assert!(sphere.signed_volume() < 0.0 || r.flipped == 0);
    }

    /// Écart médian des produits scalaires entre paires de sommets : nul si les deux sphères ne diffèrent que
    /// d'une rotation (la médiane écarte l'erreur de discrétisation, concentrée autour des points de perçage).
    fn rotation_gap(a: &TriMesh, b: &TriMesh) -> f64 {
        let (u, v) = (a.vertices(), b.vertices());
        let n = u.len();
        let mut gaps = Vec::new();
        for i in (0..n).step_by(7) {
            for j in (i + 1..n).step_by(13) {
                let du = dot(u[i], u[j]) / (norm(u[i]) * norm(u[j]));
                let dv = dot(v[i], v[j]) / (norm(v[i]) * norm(v[j]));
                gaps.push((du - dv).abs());
            }
        }
        gaps.sort_by(f64::total_cmp);
        gaps[gaps.len() / 2]
    }

    #[test]
    fn centrage_de_mobius_independant_du_percage() {
        let s = transformed(&icosphere(4, 1.0), |p| {
            let bump = 1.0 + 0.15 * (5.0 * p[0]).sin() * (4.0 * p[1]).cos();
            [40.0 * p[0] * bump, 25.0 * p[1] * bump, 18.0 * p[2] * bump]
        });
        let params = SphereParams::default();
        let areas = face_areas(s.vertices(), s.faces());
        let f0 = default_face(&areas);
        // Perçage loin du premier.
        let c0 = s.faces()[f0].map(|i| s.vertices()[i as usize]);
        let f1 = (0..s.n_faces())
            .max_by(|&a, &b| {
                let d = |f: usize| norm(sub(s.vertices()[s.faces()[f][0] as usize], c0[0]));
                d(a).total_cmp(&d(b))
            })
            .unwrap();
        let (a, _) = conformal_sphere_at(&s, &params, f0).unwrap();
        let (b, _) = conformal_sphere_at(&s, &params, f1).unwrap();
        let raw = rotation_gap(&a, &b);
        let centred = |m: TriMesh| {
            let (mut p, f) = m.into_parts();
            let (_, after) = mobius_centre(&mut p, &s);
            assert!(after < 1e-6, "centre {after}");
            TriMesh::new(p, f).unwrap()
        };
        let gap = rotation_gap(&centred(a), &centred(b));
        assert!(gap < 0.15 * raw && gap < 0.03, "écart {gap} (sans centrage {raw})");
    }

    #[test]
    fn relaxation_reduit_l_aire_sans_retournement() {
        let s = transformed(&icosphere(4, 1.0), |p| {
            let bump = 1.0 + 0.2 * (5.0 * p[0]).sin() * (4.0 * p[1]).cos();
            [40.0 * p[0] * bump, 25.0 * p[1] * bump, 18.0 * p[2] * bump]
        });
        let (_, conformal) = conformal_sphere(&s, &SphereParams::default()).unwrap();
        let (sphere, r, relax) = relaxed_sphere(&s, &SphereParams::default(), &RelaxParams::default()).unwrap();
        assert_eq!(r.flipped, 0);
        assert!(relax.energy_after < 0.5 * relax.energy_before, "{relax:?}");
        assert!(
            r.area_log_median < 0.5 * conformal.area_log_median,
            "{} contre {}",
            r.area_log_median,
            conformal.area_log_median
        );
        for p in sphere.vertices() {
            assert!((norm(*p) - 100.0).abs() < 1e-9);
        }
    }

    #[test]
    fn relaxation_defait_les_retournements() {
        let s = icosphere(4, 100.0);
        let (mut points, faces) = s.clone().into_parts();
        // Plie une calotte : quelques sommets passent de l'autre côté de leurs voisins.
        for p in points.iter_mut().filter(|p| p[2] > 90.0) {
            let (x, y) = (p[0], p[1]);
            p[0] = -1.8 * x;
            p[1] = 1.8 * y;
            let u = 100.0 / norm(*p);
            *p = [p[0] * u, p[1] * u, p[2] * u];
        }
        let before = relax::flipped_faces(&points, &faces).len();
        assert!(before > 0);
        let r = relax(&mut points, &faces, s.vertices(), 100.0, &RelaxParams::default());
        assert_eq!(r.flipped_before, before);
        assert_eq!(r.flipped_after_unfold, 0);
        assert!(relax::flipped_faces(&points, &faces).is_empty());
    }

    /// Tord trois calottes de demi-angle `r` (rotation autour de leur axe, d'autant plus forte qu'on est près du
    /// centre) : plis serrés en plusieurs endroits, comme les amas de retournés des cerveaux de plus de 33 SA.
    pub(super) fn tourbillons(points: &mut [V3], r: f64) {
        for axis in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -0.6, -0.8]] {
            for p in points.iter_mut() {
                let u = [p[0] / 100.0, p[1] / 100.0, p[2] / 100.0];
                let ang = dot(u, axis).clamp(-1.0, 1.0).acos();
                if ang < r {
                    let t = 4.0 * std::f64::consts::PI * (1.0 - ang / r).powi(2);
                    // Rotation de Rodrigues d'angle t autour de axis.
                    let (c, sn) = (t.cos(), t.sin());
                    let k = axis;
                    let kxp = cross(k, *p);
                    let kp = dot(k, *p);
                    *p = [
                        p[0] * c + kxp[0] * sn + k[0] * kp * (1.0 - c),
                        p[1] * c + kxp[1] * sn + k[1] * kp * (1.0 - c),
                        p[2] * c + kxp[2] * sn + k[2] * kp * (1.0 - c),
                    ];
                }
            }
        }
    }

    #[test]
    fn relaxation_defait_des_tourbillons_disjoints() {
        for r in [0.35, 1.0] {
            let s = icosphere(5, 100.0);
            let (mut points, faces) = s.clone().into_parts();
            tourbillons(&mut points, r);
            let before = relax::flipped_faces(&points, &faces).len();
            assert!(before > 50, "{before} retournés seulement");
            let rp = RelaxParams {
                area_iterations: 50,
                ..Default::default()
            };
            let rep = relax(&mut points, &faces, s.vertices(), 100.0, &rp);
            assert_eq!(rep.flipped_after_unfold, 0, "{rep:?}");
            assert!(relax::flipped_faces(&points, &faces).is_empty());
            assert!(rep.energy_after < rep.energy_before);
        }
    }

    #[test]
    fn repli_de_floater_sans_retournement() {
        for mesh in [
            icosphere(4, 50.0),
            transformed(&icosphere(5, 1.0), |p| [40.0 * p[0], 25.0 * p[1], 30.0 * p[2]]),
        ] {
            let (sphere, report) = floater_sphere(&mesh, &SphereParams::default()).unwrap();
            assert_eq!(report.flipped, 0, "{report:?}");
            assert_eq!(sphere.n_vertices(), mesh.n_vertices());
            assert!(sphere.vertices().iter().all(|p| (norm(*p) - 100.0).abs() < 1e-6));
        }
    }

    #[test]
    fn bilan_refuse_des_triangulations_differentes() {
        assert!(distortion(&icosphere(2, 1.0), &icosphere(3, 1.0)).is_err());
    }

    #[test]
    fn bilan_compte_les_triangles_retournes() {
        let s = icosphere(3, 1.0);
        let mut bad = s.clone();
        bad.flip_orientation();
        let r = distortion(&s, &icosphere(3, 1.0)).unwrap();
        assert_eq!(r.flipped, 0);
        let faces = bad.faces().to_vec();
        let reflected = TriMesh::new(s.vertices().to_vec(), faces).unwrap();
        let r = distortion(&bad, &reflected).unwrap();
        assert_eq!(r.flipped, bad.n_faces());
    }
}

#[cfg(test)]
mod essais {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    #[test]
    #[ignore]
    fn essai_enchevetrement() {
        // Bruit tangentiel fort (plusieurs arêtes) dans des calottes : nappe emmêlée.
        let s = icosphere(6, 100.0);
        let (mut points, faces) = s.clone().into_parts();
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for (axis, r, amp) in [
            ([0.0, 0.0, 1.0], 0.5, 4.0),
            ([1.0, 0.0, 0.0], 0.3, 2.0),
            ([0.0, 0.8, -0.6], 0.8, 8.0),
        ] {
            for p in points.iter_mut() {
                let u = [p[0] / 100.0, p[1] / 100.0, p[2] / 100.0];
                if dot(u, axis).clamp(-1.0, 1.0).acos() < r {
                    let q = [p[0] + amp * rnd(), p[1] + amp * rnd(), p[2] + amp * rnd()];
                    let n = norm(q);
                    *p = [100.0 * q[0] / n, 100.0 * q[1] / n, 100.0 * q[2] / n];
                }
            }
        }
        let before = relax::flipped_faces(&points, &faces).len();
        let t = std::time::Instant::now();
        let rp = RelaxParams {
            area_iterations: 20,
            ..Default::default()
        };
        let rep = relax(&mut points, &faces, s.vertices(), 100.0, &rp);
        eprintln!(
            "{} sommets, {before} retournés : {rep:?}, {:.1} s",
            points.len(),
            t.elapsed().as_secs_f64()
        );
    }

    /// `SPHERE_ESSAI=<surface.gii>` : carte conforme et repli de Floater comparés sur une surface réelle.
    #[test]
    #[ignore]
    fn essai_repli_sur_fichier() {
        let Ok(path) = std::env::var("SPHERE_ESSAI") else {
            return;
        };
        let (mesh, _) = surfoxide_io::gifti::read_surface(&path).unwrap();
        let p = SphereParams::default();
        let (_, c) = conformal_sphere(&mesh, &p).unwrap();
        let (_, f) = floater_sphere(&mesh, &p).unwrap();
        eprintln!("conforme {c:?}\nFloater {f:?}");
        let (_, rs, rr) = relaxed_sphere(&mesh, &p, &RelaxParams::default()).unwrap();
        eprintln!("chaîne complète : {rr:?}\n  {rs:?}");
        // Retournés du plan lui-même, selon les bornes des poids.
        let areas = face_areas(mesh.vertices(), mesh.faces());
        let mean_area = areas.iter().sum::<f64>() / areas.len() as f64;
        let face = (0..areas.len())
            .min_by(|&a, &b| (areas[a] - mean_area).abs().total_cmp(&(areas[b] - mean_area).abs()))
            .unwrap();
        for band in [(1e-3, f64::INFINITY), (0.05, 20.0), (0.2, 5.0), (1.0, 1.0)] {
            let (z, it, res) = floater_plane(&mesh, face, &p, band).unwrap();
            let bad = mesh
                .faces()
                .iter()
                .enumerate()
                .filter(|&(k, f)| {
                    k != face && {
                        let (a, b, c) = (z[f[0] as usize], z[f[1] as usize], z[f[2] as usize]);
                        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0) <= 0.0
                    }
                })
                .count();
            // Aires signées (déterminants) des retournés, rapportées à la médiane des |déterminants|.
            let dets: Vec<(usize, f64)> = mesh
                .faces()
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != face)
                .map(|(k, f)| {
                    let (a, b, c) = (z[f[0] as usize], z[f[1] as usize], z[f[2] as usize]);
                    (k, (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0))
                })
                .collect();
            let mut mags: Vec<f64> = dets.iter().map(|d| d.1.abs()).collect();
            mags.sort_by(f64::total_cmp);
            let med = mags[mags.len() / 2];
            let neg: Vec<f64> = dets.iter().filter(|d| d.1 <= 0.0).map(|d| d.1.abs() / med).collect();
            let (lo, hi) = neg
                .iter()
                .fold((f64::INFINITY, 0.0f64), |(l, h), &x| (l.min(x), h.max(x)));
            let coords = z.iter().map(|p| p.0.abs().max(p.1.abs())).fold(f64::INFINITY, f64::min);
            eprintln!(
                "  |aire signée| des retournés / médiane : {lo:.1e} à {hi:.1e} ; médiane {med:.1e}, plus petit 1e-quantile {:.1e}, plus petite coordonnée {coords:.1e}",
                mags[mags.len() / 1000]
            );
            let sph = plane_to_sphere(&mesh, &areas, z, 100.0);
            let on_sphere = relax::flipped_faces(&sph, mesh.faces()).len();
            eprintln!("bornes {band:?} : plan {bad} retournés, sphère {on_sphere}, {it} itérations, résidu {res:.1e}");
        }
    }

    /// `SPHERE_ESSAI=<surface.gii>` : régions que la carte conforme tasse sous 1e-8 de leur aire relative, avec leur
    /// étendue sur la surface (coordonnées du fichier, mm), pour les retrouver dans un visualiseur.
    #[test]
    #[ignore]
    fn essai_region_tassee() {
        let Ok(path) = std::env::var("SPHERE_ESSAI") else {
            return;
        };
        let (mesh, _) = surfoxide_io::gifti::read_surface(&path).unwrap();
        let (sphere, rep) = conformal_sphere(&mesh, &SphereParams::default()).unwrap();
        let sa = face_areas(mesh.vertices(), mesh.faces());
        let pa = face_areas(sphere.vertices(), mesh.faces());
        let (ts, tp) = (sa.iter().sum::<f64>(), pa.iter().sum::<f64>());
        let faces = mesh.faces();
        let crowded: Vec<usize> = (0..faces.len())
            .filter(|&k| (pa[k] / tp) / (sa[k] / ts) < 1e-8)
            .collect();
        let flipped = relax::flipped_faces(sphere.vertices(), faces);
        eprintln!(
            "{} faces, {} retournées, {} tassées sous 1e-8",
            faces.len(),
            flipped.len(),
            crowded.len()
        );
        let mut by_vertex: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
        for &k in &crowded {
            for &i in &faces[k] {
                by_vertex.entry(i).or_default().push(k);
            }
        }
        let flip_set: std::collections::HashSet<usize> = flipped.iter().copied().collect();
        let mut seen = std::collections::HashSet::new();
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for &k0 in &crowded {
            if !seen.insert(k0) {
                continue;
            }
            let mut comp = vec![k0];
            let mut i = 0;
            while i < comp.len() {
                let k = comp[i];
                i += 1;
                for &w in &faces[k] {
                    for &k2 in &by_vertex[&w] {
                        if seen.insert(k2) {
                            comp.push(k2);
                        }
                    }
                }
            }
            comps.push(comp);
        }
        comps.sort_by_key(|c| std::cmp::Reverse(c.len()));
        let v = mesh.vertices();
        for comp in comps.iter().take(6) {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            let mut c = [0.0; 3];
            let mut nv = 0.0;
            for &k in comp {
                for &i in &faces[k] {
                    let p = v[i as usize];
                    for d in 0..3 {
                        lo[d] = lo[d].min(p[d]);
                        hi[d] = hi[d].max(p[d]);
                        c[d] += p[d];
                    }
                    nv += 1.0;
                }
            }
            let area: f64 = comp.iter().map(|&k| sa[k]).sum();
            let minr = comp
                .iter()
                .map(|&k| (pa[k] / tp) / (sa[k] / ts))
                .fold(f64::INFINITY, f64::min);
            let nflip = comp.iter().filter(|k| flip_set.contains(k)).count();
            eprintln!(
                "  amas : {} faces ({} retournées), {area:.1} mm², centre ({:.1}, {:.1}, {:.1}), étendue {:.1} × {:.1} × {:.1} mm, rapport minimal {minr:.1e}",
                comp.len(),
                nflip,
                c[0] / nv,
                c[1] / nv,
                c[2] / nv,
                hi[0] - lo[0],
                hi[1] - lo[1],
                hi[2] - lo[2]
            );
        }
        let in_crowded = flipped.iter().filter(|k| crowded.contains(k)).count();
        eprintln!(
            "retournées dans une région tassée : {in_crowded} / {} ; bilan {rep:?}",
            flipped.len()
        );
    }

    #[test]
    #[ignore]
    fn essai_descente_seule() {
        // Sans calottes : la descente doit déplier seule (aire signée prolongée sous ε t).
        for r in [0.35, 1.0] {
            let s = icosphere(5, 100.0);
            let (mut points, faces) = s.clone().into_parts();
            super::tests::tourbillons(&mut points, r);
            let before = relax::flipped_faces(&points, &faces).len();
            let t = std::time::Instant::now();
            let rp = RelaxParams {
                unfold_rounds: 0,
                ..Default::default()
            };
            let rep = relax(&mut points, &faces, s.vertices(), 100.0, &rp);
            eprintln!(
                "r {r} : {before} retournés, {rep:?}, {:.1} s",
                t.elapsed().as_secs_f64()
            );
        }
    }
}
