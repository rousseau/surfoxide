//! Relaxation d'une sphère de même triangulation qu'une surface : (1) défaire les triangles retournés par des
//! moyennes locales projetées sur la sphère ; (2) réduire la distorsion d'aire, angles tenus, par une descente
//! sommet par sommet sur E = Σ_f t_f [ln²(a_f/t_f) + λ (MIPS_f − 2)] (t_f aire cible : aire de la face sur la surface
//! ramenée à l'aire de la sphère ; MIPS_f : distorsion d'angle de l'application affine du triangle), en rejetant
//! tout déplacement qui retourne un triangle. Les sommets d'une même couleur (aucune face commune) bougent en
//! parallèle ; les sommets restent sur la sphère.

use rayon::prelude::*;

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
fn unit(a: V3) -> V3 {
    let n = norm(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Réglages de la relaxation.
#[derive(Debug, Clone, Copy)]
pub struct RelaxParams {
    /// Nombre maximal de tours de correction des retournements (plongements de Tutte de calottes qui s'élargissent).
    pub unfold_rounds: usize,
    /// Nombre maximal de pas de descente sur la distorsion d'aire (0 : pas de descente).
    pub area_iterations: usize,
    /// Arrêt quand l'énergie baisse de moins de cette fraction sur 20 passes.
    pub area_tol: f64,
    /// Poids λ du terme d'angle (MIPS) face au terme d'aire.
    pub angle_weight: f64,
}

impl Default for RelaxParams {
    fn default() -> Self {
        Self {
            unfold_rounds: 10,
            area_iterations: 1000,
            area_tol: 1e-4,
            angle_weight: 0.1,
        }
    }
}

/// Bilan de la relaxation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxReport {
    /// Retournés de la carte conforme (avant un éventuel repli).
    pub conformal_flipped: usize,
    /// Départ du plongement de Floater (repli) au lieu de la carte conforme.
    pub fallback: bool,
    /// Cartes conformes calculées (perçages essayés).
    pub punctures: usize,
    pub flipped_before: usize,
    pub flipped_after_unfold: usize,
    /// Retournés restant après la descente (qui déplie aussi ce que les calottes n'ont pas défait).
    pub flipped_after: usize,
    pub unfold_rounds: usize,
    pub energy_before: f64,
    pub energy_after: f64,
    pub area_steps: usize,
    /// Norme du centre de masse des aires (rayon 1) avant et après la normalisation de Möbius.
    pub centre_before: f64,
    pub centre_after: f64,
}

/// Seuil ε (fraction de l'aire cible) sous lequel une face est traitée comme écrasée ou retournée.
const SQUASH: f64 = 1e-3;
/// Plafond du terme d'angle par face (MIPS − 2).
const MIPS_CAP: f64 = 50.0;

/// Faces retournées (orientation non positive vue de l'extérieur) d'une sphère centrée en 0.
pub fn flipped_faces(points: &[V3], faces: &[[u32; 3]]) -> Vec<usize> {
    faces
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            let (a, b, c) = (points[f[0] as usize], points[f[1] as usize], points[f[2] as usize]);
            dot(
                cross(sub(b, a), sub(c, a)),
                [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]],
            ) <= 0.0
        })
        .map(|(k, _)| k)
        .collect()
}

fn neighbours(n: usize, faces: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut nb = vec![Vec::new(); n];
    for f in faces {
        for k in 0..3 {
            let (i, j) = (f[k] as usize, f[(k + 1) % 3]);
            if !nb[i].contains(&j) {
                nb[i].push(j);
            }
            let (i, j) = (j as usize, f[k]);
            if !nb[i].contains(&j) {
                nb[i].push(j);
            }
        }
    }
    nb
}

fn area(points: &[V3], f: &[u32; 3]) -> f64 {
    let (a, b, c) = (points[f[0] as usize], points[f[1] as usize], points[f[2] as usize]);
    0.5 * norm(cross(sub(b, a), sub(c, a)))
}

/// Données fixes de chaque face de la surface : aire cible (ramenée à l'aire de la sphère) et cotangentes des angles.
struct FaceShape {
    target: Vec<f64>,
    cot: Vec<[f64; 3]>,
}

impl FaceShape {
    fn new(surface: &[V3], faces: &[[u32; 3]], sphere: &[V3]) -> Self {
        let total_s: f64 = faces.iter().map(|f| area(surface, f)).sum();
        let total_p: f64 = faces.iter().map(|f| area(sphere, f)).sum();
        let mut target = Vec::with_capacity(faces.len());
        let mut cot = Vec::with_capacity(faces.len());
        for f in faces {
            let p = [surface[f[0] as usize], surface[f[1] as usize], surface[f[2] as usize]];
            let a = area(surface, f);
            // Aire nulle : cible minuscule mais positive ; cotangentes bornées (triangles quasi dégénérés).
            target.push((a * total_p / total_s).max(1e-12 * total_p / faces.len() as f64));
            let mut c = [0.0; 3];
            for k in 0..3 {
                let (u, w) = (sub(p[(k + 1) % 3], p[k]), sub(p[(k + 2) % 3], p[k]));
                let cr = norm(cross(u, w));
                c[k] = (dot(u, w) / cr.max(1e-300)).clamp(-1e3, 1e3);
            }
            cot.push(c);
        }
        Self { target, cot }
    }

    /// Énergie d'une face aux sommets (a, b, c) de la sphère. Aire signée s = ½ (b − a) × (c − a) · m, m direction
    /// du centre de la face : t ln²(s/t) + λ t min(MIPS − 2, 50) pour s > ε t ; sous ε t (face écrasée ou retournée),
    /// prolongement linéaire de ln², décroissant en s, sans terme d'angle : la descente déplie et regonfle.
    fn face(&self, k: usize, a: V3, b: V3, c: V3, lambda: f64) -> f64 {
        let cr = cross(sub(b, a), sub(c, a));
        let m = unit([a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]]);
        let s = 0.5 * dot(cr, m);
        let t = self.target[k];
        if s.is_nan() || s <= SQUASH * t {
            let l = SQUASH.ln();
            return t * l * l + 2.0 * l / SQUASH * (s - SQUASH * t);
        }
        let mut e = t * (s / t).ln().powi(2);
        if lambda > 0.0 {
            // Énergie de Dirichlet de l'application affine : ½ Σ cot θ_k |arête opposée|² (θ sur la surface).
            let ct = self.cot[k];
            let p = [a, b, c];
            let mut d = 0.0;
            for i in 0..3 {
                let ed = sub(p[(i + 2) % 3], p[(i + 1) % 3]);
                d += ct[i] * dot(ed, ed);
            }
            let mips = 0.5 * d / (0.5 * norm(cr));
            e += lambda * t * (mips - 2.0).clamp(0.0, MIPS_CAP);
        }
        e
    }

    /// Gradient (dans l'espace) de l'énergie locale par rapport au sommet `v` : pour la face (v, b, c),
    /// ∇s = ½ m × (c − b) + ½ (I − m mᵀ) n2 / |C| (n2 = (b − a) × (c − a), C somme des sommets), ∇a = ½ n × (c − b),
    /// ∇|e|² = ±2 e pour les arêtes issues de v.
    fn grad_local(&self, pts: &[V3], faces: &[[u32; 3]], v: usize, inc: &[usize], lambda: f64) -> V3 {
        let mut g = [0.0; 3];
        for &k in inc {
            let f = faces[k];
            let p = [pts[f[0] as usize], pts[f[1] as usize], pts[f[2] as usize]];
            let kk = f.iter().position(|&w| w as usize == v).unwrap_or(0);
            let cr = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let csum = [
                p[0][0] + p[1][0] + p[2][0],
                p[0][1] + p[1][1] + p[2][1],
                p[0][2] + p[1][2] + p[2][2],
            ];
            let cn = norm(csum);
            if cn <= 0.0 {
                continue;
            }
            let m = [csum[0] / cn, csum[1] / cn, csum[2] / cn];
            let s = 0.5 * dot(cr, m);
            let opp = sub(p[(kk + 2) % 3], p[(kk + 1) % 3]);
            let gm = cross(m, opp);
            let crm = dot(cr, m);
            let gs = [
                0.5 * gm[0] + 0.5 * (cr[0] - crm * m[0]) / cn,
                0.5 * gm[1] + 0.5 * (cr[1] - crm * m[1]) / cn,
                0.5 * gm[2] + 0.5 * (cr[2] - crm * m[2]) / cn,
            ];
            let t = self.target[k];
            if s.is_nan() || s <= SQUASH * t {
                let coef = 2.0 * SQUASH.ln() / SQUASH;
                for x in 0..3 {
                    g[x] += coef * gs[x];
                }
                continue;
            }
            let coef_s = 2.0 * t * (s / t).ln() / s;
            for x in 0..3 {
                g[x] += coef_s * gs[x];
            }
            if lambda > 0.0 {
                let ar = 0.5 * norm(cr);
                let nrm = unit(cr);
                let ga = cross(nrm, opp);
                let ct = self.cot[k];
                let mut d = 0.0;
                let mut gd = [0.0; 3];
                for i in 0..3 {
                    let ed = sub(p[(i + 2) % 3], p[(i + 1) % 3]);
                    d += ct[i] * dot(ed, ed);
                    let sgn = if (i + 2) % 3 == kk {
                        2.0
                    } else if (i + 1) % 3 == kk {
                        -2.0
                    } else {
                        0.0
                    };
                    for x in 0..3 {
                        gd[x] += ct[i] * sgn * ed[x];
                    }
                }
                let mips = 0.5 * d / ar;
                if mips > 2.0 && mips < 2.0 + MIPS_CAP {
                    // d(½ D / A) = ½ dD / A − ½ D dA / A², dA = ½ n × (c − b).
                    let w = lambda * t;
                    for x in 0..3 {
                        g[x] += w * (0.5 * gd[x] / ar - 0.5 * d / (ar * ar) * 0.5 * ga[x]);
                    }
                }
            }
        }
        g
    }

    /// Faces incidentes à `v` retournées quand `v` est en `pv`.
    fn flipped_local(&self, pts: &[V3], faces: &[[u32; 3]], v: usize, pv: V3, inc: &[usize]) -> usize {
        inc.iter()
            .filter(|&&k| {
                let f = faces[k];
                let q = |i: u32| if i as usize == v { pv } else { pts[i as usize] };
                let (a, b, c) = (q(f[0]), q(f[1]), q(f[2]));
                dot(
                    cross(sub(b, a), sub(c, a)),
                    [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]],
                ) <= 0.0
            })
            .count()
    }

    fn local(&self, pts: &[V3], faces: &[[u32; 3]], v: usize, pv: V3, inc: &[usize], lambda: f64) -> f64 {
        inc.iter()
            .map(|&k| {
                let f = faces[k];
                let q = |i: u32| if i as usize == v { pv } else { pts[i as usize] };
                self.face(k, q(f[0]), q(f[1]), q(f[2]), lambda)
            })
            .sum()
    }

    fn total(&self, pts: &[V3], faces: &[[u32; 3]], lambda: f64) -> f64 {
        faces
            .iter()
            .enumerate()
            .map(|(k, f)| self.face(k, pts[f[0] as usize], pts[f[1] as usize], pts[f[2] as usize], lambda))
            .sum()
    }
}

/// Amas de sommets des faces retournées (composantes connexes, voisinage d'un anneau compris).
fn clusters(flipped: &[usize], faces: &[[u32; 3]], nb: &[Vec<u32>], n: usize) -> Vec<Vec<usize>> {
    let mut mark = vec![false; n];
    for &k in flipped {
        for &v in &faces[k] {
            mark[v as usize] = true;
            for &w in &nb[v as usize] {
                mark[w as usize] = true;
            }
        }
    }
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for s in 0..n {
        if !mark[s] || seen[s] {
            continue;
        }
        seen[s] = true;
        let mut comp = vec![s];
        let mut i = 0;
        while i < comp.len() {
            let v = comp[i];
            i += 1;
            for &w in &nb[v] {
                let w = w as usize;
                if mark[w] && !seen[w] {
                    seen[w] = true;
                    comp.push(w);
                }
            }
        }
        out.push(comp);
    }
    out
}

/// Plongement de Tutte d'une calotte : centre c (direction moyenne de `cluster`), demi-angle d'ouverture
/// `widen` × (angle maximal de l'amas + marge), au plus 160°. En projection stéréographique depuis −c (le bord de la
/// calotte reste un cercle, donc convexe), les sommets de la calotte atteints depuis l'amas sont placés au barycentre
/// de leurs voisins (gradient conjugué préconditionné, nombre de pas borné), le reste fixe ; puis reprojetés sur la
/// sphère. Bord convexe : plongement sans retournement (théorème de Tutte).
fn tutte_cap(
    points: &mut [V3],
    nb: &[Vec<u32>],
    cluster: &[usize],
    widen: f64,
    radius: f64,
    index: &mut [usize],
    budget: &mut usize,
) {
    let c = unit(cluster.iter().fold([0.0; 3], |s, &v| {
        let p = points[v];
        [s[0] + p[0], s[1] + p[1], s[2] + p[2]]
    }));
    if !c.iter().all(|x| x.is_finite()) {
        return;
    }
    let cos_of = |p: V3| dot(unit(p), c).clamp(-1.0, 1.0);
    let theta0 = cluster.iter().map(|&v| cos_of(points[v]).acos()).fold(0.0, f64::max);
    // Arête moyenne en angle : environ 2n faces sur la sphère unité.
    let mean_edge = (2.0 * std::f64::consts::PI / points.len() as f64).sqrt();
    let theta = ((theta0 + 3.0 * mean_edge) * widen).min(160f64.to_radians());
    let cos_t = theta.cos();
    // Intérieur : composante de la calotte atteinte depuis l'amas (`index` : position dans `inner`, usize::MAX hors
    // de l'intérieur ; remis à usize::MAX en sortie).
    let mut inner: Vec<usize> = Vec::new();
    for &v in cluster {
        if cos_of(points[v]) > cos_t && index[v] == usize::MAX {
            index[v] = inner.len();
            inner.push(v);
        }
    }
    let mut i = 0;
    while i < inner.len() {
        let v = inner[i];
        i += 1;
        for &w in &nb[v] {
            let w = w as usize;
            if index[w] == usize::MAX && cos_of(points[w]) > cos_t {
                index[w] = inner.len();
                inner.push(w);
            }
        }
    }
    let has_boundary = inner
        .iter()
        .any(|&v| nb[v].iter().any(|&w| index[w as usize] == usize::MAX));
    // Calotte trop grande pour le travail restant (sommets × pas de gradient conjugué) : laissée à la descente.
    if inner.is_empty() || !has_boundary || inner.len() * 400 > *budget {
        for &v in &inner {
            index[v] = usize::MAX;
        }
        return;
    }
    let axis = if c[0].abs() < 0.6 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = unit(cross(c, axis));
    let e2 = cross(c, e1);
    let plane = |p: V3| {
        let u = unit(p);
        let d = (1.0 + dot(u, c)).max(1e-9);
        [dot(u, e1) / d, dot(u, e2) / d]
    };
    // L x = b : degré · x_v − Σ voisins intérieurs = Σ voisins du bord (deux coordonnées).
    let m = inner.len();
    let deg: Vec<f64> = inner.iter().map(|&v| nb[v].len() as f64).collect();
    let mut rhs = vec![[0.0; 2]; m];
    for (k, &v) in inner.iter().enumerate() {
        for &w in &nb[v] {
            if index[w as usize] == usize::MAX {
                let q = plane(points[w as usize]);
                rhs[k][0] += q[0];
                rhs[k][1] += q[1];
            }
        }
    }
    let idx: &[usize] = index;
    let apply = |x: &[f64], out: &mut [f64]| {
        for (k, &v) in inner.iter().enumerate() {
            let mut s = deg[k] * x[k];
            for &w in &nb[v] {
                let j = idx[w as usize];
                if j != usize::MAX {
                    s -= x[j];
                }
            }
            out[k] = s;
        }
    };
    let mut sol = vec![[0.0; 2]; m];
    for d in 0..2 {
        let b: Vec<f64> = rhs.iter().map(|r| r[d]).collect();
        let mut x: Vec<f64> = inner.iter().map(|&v| plane(points[v])[d]).collect();
        let mut ax = vec![0.0; m];
        apply(&x, &mut ax);
        let mut r: Vec<f64> = b.iter().zip(&ax).map(|(b, a)| b - a).collect();
        let mut z: Vec<f64> = r.iter().zip(&deg).map(|(r, d)| r / d).collect();
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let bnorm: f64 = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
        let mut ap = vec![0.0; m];
        for _ in 0..2000 {
            if *budget < m {
                break;
            }
            *budget -= m;
            if r.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-12 * bnorm {
                break;
            }
            apply(&p, &mut ap);
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap <= 0.0 {
                break;
            }
            let alpha = rz / pap;
            for k in 0..m {
                x[k] += alpha * p[k];
                r[k] -= alpha * ap[k];
            }
            for k in 0..m {
                z[k] = r[k] / deg[k];
            }
            let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz2 / rz;
            rz = rz2;
            for k in 0..m {
                p[k] = z[k] + beta * p[k];
            }
        }
        for k in 0..m {
            sol[k][d] = x[k];
        }
    }
    for (k, &v) in inner.iter().enumerate() {
        let (x, y) = (sol[k][0], sol[k][1]);
        let r2 = x * x + y * y;
        let q = [
            (2.0 * x * e1[0] + 2.0 * y * e2[0] + (1.0 - r2) * c[0]) / (1.0 + r2),
            (2.0 * x * e1[1] + 2.0 * y * e2[1] + (1.0 - r2) * c[1]) / (1.0 + r2),
            (2.0 * x * e1[2] + 2.0 * y * e2[2] + (1.0 - r2) * c[2]) / (1.0 + r2),
        ];
        if q.iter().all(|x| x.is_finite()) {
            let q = unit(q);
            points[v] = [radius * q[0], radius * q[1], radius * q[2]];
        }
    }
    for &v in &inner {
        index[v] = usize::MAX;
    }
}

/// Relaxe `points` (sphère de rayon `radius` centrée en 0, triangulation `faces`) vers les aires relatives et les
/// formes des triangles de `surface` (mêmes indices). Les points sont modifiés sur place.
pub fn relax(points: &mut [V3], faces: &[[u32; 3]], surface: &[V3], radius: f64, params: &RelaxParams) -> RelaxReport {
    let n = points.len();
    let nb = neighbours(n, faces);
    let project = |p: V3| {
        let u = unit(p);
        [radius * u[0], radius * u[1], radius * u[2]]
    };
    // (1) Retournements : chaque amas de faces retournées est remplacé par un plongement de Tutte (poids uniformes)
    // dans une calotte qui le contient, bord fixé ; la calotte s'élargit tant que des retournements restent.
    let flipped_before = flipped_faces(points, faces).len();
    let mut rounds = 0;
    let mut widen = 1.0;
    let mut index = vec![usize::MAX; n];
    // Travail borné des calottes : au plus 4000 pas de gradient conjugué sur l'ensemble du maillage.
    let mut budget = 4000 * n;
    let mut flipped = flipped_faces(points, faces);
    while !flipped.is_empty() && rounds < params.unfold_rounds {
        for cluster in clusters(&flipped, faces, &nb, n) {
            tutte_cap(points, &nb, &cluster, widen, radius, &mut index, &mut budget);
        }
        rounds += 1;
        let next = flipped_faces(points, faces);
        if next.len() >= flipped.len() || !next.is_empty() {
            widen *= 1.3;
        }
        flipped = next;
    }
    let flipped_after_unfold = flipped.len();
    // (2) Distorsion d'aire, angles tenus : descente sommet par sommet (Gauss-Seidel) sur
    // E = Σ_f t_f [ln²(s_f/t_f) + λ (MIPS_f − 2)], MIPS_f = (σ1² + σ2²)/(σ1 σ2) de l'application affine du triangle
    // de la surface vers celui de la sphère (2 si les triangles sont semblables), prolongée sous ε t (voir
    // `FaceShape::face`). Gradient exact, pas adaptatif par sommet ; un déplacement n'est gardé que s'il abaisse
    // l'énergie locale sans augmenter le nombre de faces incidentes retournées.
    let shape = FaceShape::new(surface, faces, points);
    let lambda = params.angle_weight;
    let mut e = shape.total(points, faces, lambda);
    let energy_before = e;
    let mut steps = 0;
    if e.is_finite() {
        let mut incident = vec![Vec::new(); n];
        for (k, f) in faces.iter().enumerate() {
            for &v in f {
                incident[v as usize].push(k);
            }
        }
        let mean_edge = (4.0 * std::f64::consts::PI * radius * radius / faces.len() as f64).sqrt();
        let mut step = vec![0.1 * mean_edge; n];
        let mut history = vec![e];
        // Coloration gloutonne : deux sommets d'une même couleur ne partagent aucune face, leurs déplacements sont
        // indépendants et calculés en parallèle (résultat identique quel que soit le nombre de fils).
        let mut color = vec![usize::MAX; n];
        let mut classes: Vec<Vec<usize>> = Vec::new();
        for v in 0..n {
            let used: Vec<usize> = nb[v].iter().map(|&w| color[w as usize]).collect();
            let c = (0..).find(|c| !used.contains(c)).unwrap_or(0);
            color[v] = c;
            if classes.len() <= c {
                classes.resize(c + 1, Vec::new());
            }
            classes[c].push(v);
        }
        for _ in 0..params.area_iterations {
            for class in &classes {
                let moves: Vec<(usize, Option<V3>, f64)> = class
                    .par_iter()
                    .map(|&v| {
                        let pts: &[V3] = points;
                        let inc = &incident[v];
                        let pv = pts[v];
                        let local = |q: V3| shape.local(pts, faces, v, q, inc, lambda);
                        let e0 = local(pv);
                        let f0 = shape.flipped_local(pts, faces, v, pv, inc);
                        let u = unit(pv);
                        let axis = if u[0].abs() < 0.6 {
                            [1.0, 0.0, 0.0]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let e1 = unit(cross(u, axis));
                        let e2 = cross(u, e1);
                        let at = |s1: f64, s2: f64| {
                            project([
                                pv[0] + s1 * e1[0] + s2 * e2[0],
                                pv[1] + s1 * e1[1] + s2 * e2[1],
                                pv[2] + s1 * e1[2] + s2 * e2[2],
                            ])
                        };
                        let g = shape.grad_local(pts, faces, v, inc, lambda);
                        let (g1, g2) = (dot(g, e1), dot(g, e2));
                        let gn = (g1 * g1 + g2 * g2).sqrt();
                        if !gn.is_finite() || gn == 0.0 {
                            return (v, None, step[v]);
                        }
                        let mut h = step[v];
                        for _ in 0..6 {
                            let cand = at(-h * g1 / gn, -h * g2 / gn);
                            if local(cand) < e0 && shape.flipped_local(pts, faces, v, cand, inc) <= f0 {
                                return (v, Some(cand), (h * 1.5).min(0.5 * mean_edge));
                            }
                            h *= 0.5;
                        }
                        (v, None, (h * 0.5).max(1e-6 * mean_edge))
                    })
                    .collect();
                for (v, p, h) in moves {
                    if let Some(p) = p {
                        points[v] = p;
                    }
                    step[v] = h;
                }
            }
            steps += 1;
            // Arrêt : l'énergie, mesurée toutes les 20 passes, baisse de moins de `area_tol` (relatif).
            if steps % 20 == 0 {
                e = shape.total(points, faces, lambda);
                let last = *history.last().unwrap_or(&e);
                history.push(e);
                if last - e < params.area_tol * last && flipped_faces(points, faces).is_empty() {
                    break;
                }
            }
        }
        e = shape.total(points, faces, lambda);
    }
    RelaxReport {
        conformal_flipped: flipped_before,
        fallback: false,
        punctures: 1,
        flipped_before,
        flipped_after_unfold,
        flipped_after: flipped_faces(points, faces).len(),
        unfold_rounds: rounds,
        energy_before,
        energy_after: e,
        area_steps: steps,
        centre_before: 0.0,
        centre_after: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_local_contre_differences_finies() {
        let surface = [[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 0.9, 0.1], [1.1, 1.2, 0.3]];
        let faces = [[0u32, 1, 2], [1, 3, 2]];
        let sphere = [[1.0, 0.1, 0.05], [0.9, 0.45, 0.0], [0.85, 0.05, 0.4], [0.7, 0.5, 0.45]];
        let shape = FaceShape::new(&surface, &faces, &sphere);
        for lambda in [0.0, 0.7] {
            for v in 0..4 {
                let inc: Vec<usize> = (0..2).filter(|&k| faces[k].contains(&(v as u32))).collect();
                let g = shape.grad_local(&sphere, &faces, v, &inc, lambda);
                for d in 0..3 {
                    let h = 1e-6;
                    let (mut p, mut m) = (sphere[v], sphere[v]);
                    p[d] += h;
                    m[d] -= h;
                    let fd = (shape.local(&sphere, &faces, v, p, &inc, lambda)
                        - shape.local(&sphere, &faces, v, m, &inc, lambda))
                        / (2.0 * h);
                    assert!(
                        (fd - g[d]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "λ {lambda}, sommet {v}, axe {d} : {fd} contre {}",
                        g[d]
                    );
                }
            }
        }
    }

    #[test]
    fn gradient_de_l_aire_contre_differences_finies() {
        let p = [[1.0, 0.2, 0.1], [0.1, 1.3, -0.2], [-0.3, 0.1, 0.9]];
        let f = [0u32, 1, 2];
        let c = cross(sub(p[1], p[0]), sub(p[2], p[0]));
        let nrm = unit(c);
        for k in 0..3 {
            let g = cross(nrm, sub(p[(k + 2) % 3], p[(k + 1) % 3]));
            for d in 0..3 {
                let h = 1e-6;
                let mut q = p;
                q[k][d] += h;
                let fd = (area(&q, &f) - area(&p, &f)) / h;
                assert!(
                    (fd - 0.5 * g[d]).abs() < 1e-5,
                    "sommet {k}, axe {d} : {fd} contre {}",
                    0.5 * g[d]
                );
            }
        }
    }
}
