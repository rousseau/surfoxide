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
    /// Nombre maximal de tours de correction des retournements.
    pub unfold_rounds: usize,
    /// Nombre maximal de pas de descente sur la distorsion d'aire (0 : pas de descente).
    pub area_iterations: usize,
    /// Arrêt quand l'énergie baisse de moins de cette fraction sur 20 pas.
    pub area_tol: f64,
    /// Poids λ du terme d'angle (MIPS) face au terme d'aire.
    pub angle_weight: f64,
}

impl Default for RelaxParams {
    fn default() -> Self {
        Self {
            unfold_rounds: 400,
            area_iterations: 500,
            area_tol: 1e-4,
            angle_weight: 0.2,
        }
    }
}

/// Bilan de la relaxation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxReport {
    pub flipped_before: usize,
    pub flipped_after_unfold: usize,
    pub unfold_rounds: usize,
    pub energy_before: f64,
    pub energy_after: f64,
    pub area_steps: usize,
}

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

    /// Énergie d'une face aux sommets (a, b, c) de la sphère ; infinie si la face est retournée.
    fn face(&self, k: usize, a: V3, b: V3, c: V3, lambda: f64) -> f64 {
        let cr = cross(sub(b, a), sub(c, a));
        if dot(cr, [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]]) <= 0.0 {
            return f64::INFINITY;
        }
        let ar = 0.5 * norm(cr);
        let t = self.target[k];
        let mut e = t * (ar / t).ln().powi(2);
        if lambda > 0.0 {
            // Énergie de Dirichlet de l'application affine : ½ Σ cot θ_k |arête opposée|² (θ sur la surface).
            let ct = self.cot[k];
            let p = [a, b, c];
            let mut d = 0.0;
            for i in 0..3 {
                let ed = sub(p[(i + 2) % 3], p[(i + 1) % 3]);
                d += ct[i] * dot(ed, ed);
            }
            let mips = 0.5 * d / ar;
            e += lambda * t * (mips - 2.0).max(0.0);
        }
        e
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

/// Relaxe `points` (sphère de rayon `radius` centrée en 0, triangulation `faces`) vers les aires relatives et les
/// formes des triangles de `surface` (mêmes indices). Les points sont modifiés sur place.
pub fn relax(points: &mut [V3], faces: &[[u32; 3]], surface: &[V3], radius: f64, params: &RelaxParams) -> RelaxReport {
    let n = points.len();
    let nb = neighbours(n, faces);
    let project = |p: V3| {
        let u = unit(p);
        [radius * u[0], radius * u[1], radius * u[2]]
    };
    // (1) Retournements : moyennes des voisins, projetées, sur les sommets des faces retournées et un voisinage qui
    // s'élargit tant que des retournements restent.
    let flipped_before = flipped_faces(points, faces).len();
    let mut rounds = 0;
    let mut rings = 1;
    let mut flipped = flipped_faces(points, faces);
    while !flipped.is_empty() && rounds < params.unfold_rounds {
        let mut active = vec![false; n];
        for &k in &flipped {
            for &v in &faces[k] {
                active[v as usize] = true;
            }
        }
        for _ in 0..rings {
            let grow: Vec<usize> = (0..n).filter(|&v| active[v]).collect();
            for v in grow {
                for &w in &nb[v] {
                    active[w as usize] = true;
                }
            }
        }
        for _ in 0..10 {
            let new: Vec<(usize, V3)> = (0..n)
                .filter(|&v| active[v])
                .map(|v| {
                    let s = nb[v].iter().fold([0.0; 3], |s, &w| {
                        let p = points[w as usize];
                        [s[0] + p[0], s[1] + p[1], s[2] + p[2]]
                    });
                    (v, project(s))
                })
                .collect();
            for (v, p) in new {
                points[v] = p;
            }
        }
        rounds += 1;
        let next = flipped_faces(points, faces);
        if next.len() >= flipped.len() {
            rings = (rings + 1).min(20);
        }
        flipped = next;
    }
    let flipped_after_unfold = flipped.len();
    // (2) Distorsion d'aire, angles tenus : descente sommet par sommet (Gauss-Seidel) sur
    // E = Σ_f t_f [ln²(a_f/t_f) + λ (MIPS_f − 2)], MIPS_f = (σ1² + σ2²)/(σ1 σ2) de l'application affine du triangle
    // de la surface vers celui de la sphère (2 si les triangles sont semblables). Gradient tangent par différences
    // centrées, pas adaptatif par sommet ; un déplacement n'est gardé que s'il abaisse l'énergie locale sans
    // retourner de face incidente.
    let shape = FaceShape::new(surface, faces, points);
    let lambda = params.angle_weight;
    let mut e = shape.total(points, faces, lambda);
    let energy_before = e;
    let mut steps = 0;
    if flipped_after_unfold == 0 && e.is_finite() {
        let mut incident = vec![Vec::new(); n];
        for (k, f) in faces.iter().enumerate() {
            for &v in f {
                incident[v as usize].push(k);
            }
        }
        let mean_edge = (4.0 * std::f64::consts::PI * radius * radius / faces.len() as f64).sqrt();
        let mut step = vec![0.1 * mean_edge; n];
        let fd = 1e-4 * mean_edge;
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
                        let g1 = (local(at(fd, 0.0)) - local(at(-fd, 0.0))) / (2.0 * fd);
                        let g2 = (local(at(0.0, fd)) - local(at(0.0, -fd))) / (2.0 * fd);
                        let gn = (g1 * g1 + g2 * g2).sqrt();
                        if !gn.is_finite() || gn == 0.0 {
                            return (v, None, step[v]);
                        }
                        let mut h = step[v];
                        for _ in 0..6 {
                            let cand = at(-h * g1 / gn, -h * g2 / gn);
                            if local(cand) < e0 {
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
            e = shape.total(points, faces, lambda);
            steps += 1;
            history.push(e);
            if history.len() > 20 && history[history.len() - 21] - e < params.area_tol * history[history.len() - 21] {
                break;
            }
        }
    }
    RelaxReport {
        flipped_before,
        flipped_after_unfold,
        unfold_rounds: rounds,
        energy_before,
        energy_after: e,
        area_steps: steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
