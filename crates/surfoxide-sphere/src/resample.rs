//! Rééchantillonnage entre sphères (plan d'intégration, I3).
//!
//! Un point de la sphère est localisé dans un triangle d'une sphère maillée (centrée en 0, rayon quelconque) par
//! projection radiale : le rayon issu du centre coupe le plan du triangle, et les coordonnées barycentriques de ce
//! point d'intersection donnent les poids d'interpolation. C'est la règle de newMSM et de Connectome Workbench
//! (barycentrique). Les triangles sont rangés dans une grille régulière de l'espace des points unitaires ; une requête
//! ne teste que les triangles de sa case (puis des 26 cases voisines, puis tous en dernier recours).
//!
//! Le module donne aussi un champ de déformation lisse et connu de la sphère ([`smooth_warp`]) pour le test à vérité
//! synthétique du recalage, et la corrélation de Pearson.

use rayon::prelude::*;
use surfoxide_core::TriMesh;

use crate::{cross, dot, norm, sub, V3};

/// Position d'un point dans une sphère maillée : face et poids barycentriques (positifs, de somme 1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Location {
    pub face: u32,
    pub weights: [f64; 3],
}

/// Index spatial des triangles d'une sphère pour localiser des points.
pub struct SphereLocator<'a> {
    mesh: &'a TriMesh,
    unit: Vec<V3>,
    dim: usize,
    cells: Vec<Vec<u32>>,
}

fn unit(p: V3) -> V3 {
    let n = norm(p);
    if n > 0.0 {
        [p[0] / n, p[1] / n, p[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Poids barycentriques du point de la demi-droite issue de 0 et dirigée par `q` dans le triangle `t`
/// (le plus petit poids est négatif si le point est hors du triangle) ; `None` si la demi-droite ne coupe pas le
/// plan du triangle du côté de sa normale.
fn radial_weights(t: [V3; 3], q: V3) -> Option<[f64; 3]> {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let nn = dot(n, n);
    let nq = dot(n, q);
    if nq <= 0.0 || nn <= 0.0 {
        return None;
    }
    let s = dot(n, t[0]) / nq;
    let x = [q[0] * s, q[1] * s, q[2] * s];
    let w0 = dot(cross(sub(t[1], x), sub(t[2], x)), n) / nn;
    let w1 = dot(cross(sub(t[2], x), sub(t[0], x)), n) / nn;
    Some([w0, w1, 1.0 - w0 - w1])
}

impl<'a> SphereLocator<'a> {
    /// Index de `mesh`, sphère centrée en 0 dont les triangles sont orientés vers l'extérieur.
    pub fn new(mesh: &'a TriMesh) -> Self {
        let unit: Vec<V3> = mesh.vertices().iter().map(|&p| unit(p)).collect();
        let faces = mesh.faces();
        let mut edge_sum = 0.0;
        let mut boxes = Vec::with_capacity(faces.len());
        for f in faces {
            let t = [unit[f[0] as usize], unit[f[1] as usize], unit[f[2] as usize]];
            let e = (0..3).map(|i| norm(sub(t[i], t[(i + 1) % 3]))).fold(0.0, f64::max);
            edge_sum += e;
            // Le triangle sphérique déborde un peu de l'enveloppe de ses sommets : marge d'une demi-arête.
            let lo: V3 = std::array::from_fn(|k| t.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min) - 0.5 * e);
            let hi: V3 = std::array::from_fn(|k| t.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max) + 0.5 * e);
            boxes.push((lo, hi));
        }
        let mean_edge = edge_sum / faces.len().max(1) as f64;
        let dim = ((1.0 / mean_edge.max(1e-6)).ceil() as usize).clamp(4, 160);
        let mut cells = vec![Vec::new(); dim * dim * dim];
        let cell = |x: f64| (((x + 1.0) * 0.5 * dim as f64).floor().max(0.0) as usize).min(dim - 1);
        for (k, (lo, hi)) in boxes.iter().enumerate() {
            for i in cell(lo[0])..=cell(hi[0]) {
                for j in cell(lo[1])..=cell(hi[1]) {
                    for l in cell(lo[2])..=cell(hi[2]) {
                        cells[(i * dim + j) * dim + l].push(k as u32);
                    }
                }
            }
        }
        Self { mesh, unit, dim, cells }
    }

    fn cell_of(&self, q: V3) -> [usize; 3] {
        let d = self.dim;
        std::array::from_fn(|k| (((q[k] + 1.0) * 0.5 * d as f64).floor().max(0.0) as usize).min(d - 1))
    }

    fn best_in<'b>(&self, faces: impl Iterator<Item = &'b u32>, q: V3, best: &mut Option<(f64, u32, [f64; 3])>) {
        let f = self.mesh.faces();
        for &k in faces {
            let v = f[k as usize];
            let t = [
                self.unit[v[0] as usize],
                self.unit[v[1] as usize],
                self.unit[v[2] as usize],
            ];
            if let Some(w) = radial_weights(t, q) {
                let score = w[0].min(w[1]).min(w[2]);
                if best.is_none_or(|(s, _, _)| score > s) {
                    *best = Some((score, k, w));
                }
            }
        }
    }

    /// Face qui contient la projection radiale de `p` et poids barycentriques. Un point qu'aucun triangle ne contient
    /// exactement (arrondi, sphère non fermée) prend le triangle le plus proche au sens des poids, poids ramenés à
    /// [0, 1].
    pub fn locate(&self, p: V3) -> Location {
        const INSIDE: f64 = -1e-12;
        let q = unit(p);
        let c = self.cell_of(q);
        let d = self.dim;
        let mut best = None;
        self.best_in(self.cells[(c[0] * d + c[1]) * d + c[2]].iter(), q, &mut best);
        if best.is_none_or(|(s, _, _)| s < INSIDE) {
            for i in c[0].saturating_sub(1)..=(c[0] + 1).min(d - 1) {
                for j in c[1].saturating_sub(1)..=(c[1] + 1).min(d - 1) {
                    for l in c[2].saturating_sub(1)..=(c[2] + 1).min(d - 1) {
                        self.best_in(self.cells[(i * d + j) * d + l].iter(), q, &mut best);
                    }
                }
            }
        }
        if best.is_none_or(|(s, _, _)| s < INSIDE) {
            let all: Vec<u32> = (0..self.mesh.n_faces() as u32).collect();
            self.best_in(all.iter(), q, &mut best);
        }
        let (_, face, w) = best.unwrap_or((0.0, 0, [1.0, 0.0, 0.0]));
        let w = w.map(|x| x.max(0.0));
        let s = w[0] + w[1] + w[2];
        Location {
            face,
            weights: if s > 0.0 { w.map(|x| x / s) } else { [1.0, 0.0, 0.0] },
        }
    }

    /// Localise chaque point (en parallèle).
    pub fn locate_all(&self, points: &[V3]) -> Vec<Location> {
        points.par_iter().map(|&p| self.locate(p)).collect()
    }

    /// Valeur interpolée d'un champ par sommet de la sphère indexée.
    pub fn interpolate(&self, loc: &Location, values: &[f64]) -> f64 {
        let f = self.mesh.faces()[loc.face as usize];
        (0..3).map(|i| loc.weights[i] * values[f[i] as usize]).sum()
    }

    /// Point d'une surface de même triangulation que la sphère indexée (par exemple la surface médiane) aux mêmes
    /// poids barycentriques.
    pub fn point_on(&self, loc: &Location, surface: &[V3]) -> V3 {
        let f = self.mesh.faces()[loc.face as usize];
        std::array::from_fn(|k| (0..3).map(|i| loc.weights[i] * surface[f[i] as usize][k]).sum())
    }
}

/// Champ `values` (par sommet de `source`) rééchantillonné aux points `targets` par interpolation barycentrique.
pub fn resample(source: &TriMesh, values: &[f64], targets: &[V3]) -> Vec<f64> {
    let loc = SphereLocator::new(source);
    loc.locate_all(targets)
        .iter()
        .map(|l| loc.interpolate(l, values))
        .collect()
}

/// Corrélation de Pearson (NaN si l'une des deux séries est constante).
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        let (dx, dy) = (x - ma, y - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    sab / (saa * sbb).sqrt()
}

/// Rotation d'angle `angle` (radians) autour de l'axe unitaire `axis` (formule de Rodrigues).
fn rotate(p: V3, axis: V3, angle: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    let k = cross(axis, p);
    let d = dot(axis, p) * (1.0 - c);
    std::array::from_fn(|i| p[i] * c + k[i] * s + axis[i] * d)
}

/// Déformation lisse et connue de la sphère, pour le test à vérité synthétique du recalage : six tourbillons
/// gaussiens (rotation locale autour de leur centre, d'amplitude `amplitude` radians au plus et de largeur 0,5 en
/// corde de la sphère unité, sens alternés), puis une rotation globale de `rotation` radians autour de l'axe
/// (1, 2, 3). Les points gardent leur rayon. Bijective pour une amplitude modérée (≤ 0,3 environ).
pub fn smooth_warp(points: &[V3], amplitude: f64, rotation: f64) -> Vec<V3> {
    const WIDTH2: f64 = 0.25;
    let centres: [V3; 6] = [
        unit([1.0, 0.2, 0.1]),
        unit([-1.0, 0.3, -0.2]),
        unit([0.1, 1.0, 0.3]),
        unit([-0.2, -1.0, 0.1]),
        unit([0.3, -0.1, 1.0]),
        unit([0.1, 0.2, -1.0]),
    ];
    let axis = unit([1.0, 2.0, 3.0]);
    points
        .iter()
        .map(|&p| {
            let r = norm(p);
            let mut q = unit(p);
            for (k, &c) in centres.iter().enumerate() {
                let d = sub(q, c);
                let w = (-dot(d, d) / WIDTH2).exp();
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                q = rotate(q, c, sign * amplitude * w);
            }
            let q = rotate(q, axis, rotation);
            [q[0] * r, q[1] * r, q[2] * r]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    fn points(n: usize) -> Vec<V3> {
        // Spirale de Fibonacci : points répartis sur la sphère unité.
        let g = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        (0..n)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
                let r = (1.0 - z * z).sqrt();
                let t = g * i as f64;
                [r * t.cos() * 37.0, r * t.sin() * 37.0, z * 37.0]
            })
            .collect()
    }

    #[test]
    fn localisation_et_interpolation_lineaire() {
        let s = icosphere(4, 100.0);
        let loc = SphereLocator::new(&s);
        // Un champ linéaire des coordonnées est reproduit exactement au point de la projection radiale sur le plan
        // du triangle.
        let values: Vec<f64> = s.vertices().iter().map(|p| 2.0 * p[0] - p[1] + 0.5 * p[2]).collect();
        for q in points(500) {
            let l = loc.locate(q);
            assert!(l.weights.iter().all(|&w| (0.0..=1.0).contains(&w)));
            let x = loc.point_on(&l, s.vertices());
            // x est sur la demi-droite de q.
            let c = cross(unit(x), unit(q));
            assert!(norm(c) < 1e-9, "point hors de la demi-droite : {}", norm(c));
            let v = loc.interpolate(&l, &values);
            assert!((v - (2.0 * x[0] - x[1] + 0.5 * x[2])).abs() < 1e-9);
        }
        // Un sommet est retrouvé avec un poids 1.
        for (i, &p) in s.vertices().iter().enumerate().step_by(37) {
            let l = loc.locate(p);
            let f = s.faces()[l.face as usize];
            let k = f
                .iter()
                .position(|&v| v as usize == i)
                .expect("sommet hors de la face trouvée");
            assert!((l.weights[k] - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn deformation_lisse_bijective_et_non_triviale() {
        let s = icosphere(5, 100.0);
        let warped = smooth_warp(s.vertices(), 0.25, 0.2);
        let w = TriMesh::new(warped.clone(), s.faces().to_vec()).unwrap();
        let r = crate::distortion(&s, &w).unwrap();
        assert_eq!(r.flipped, 0);
        let moved: Vec<f64> = s
            .vertices()
            .iter()
            .zip(&warped)
            .map(|(a, b)| norm(sub(*a, *b)))
            .collect();
        let mean = moved.iter().sum::<f64>() / moved.len() as f64;
        assert!(mean > 15.0, "déplacement moyen {mean}");
        assert!(warped.iter().all(|p| (norm(*p) - 100.0).abs() < 1e-9));
        // Pearson : invariance d'échelle.
        let a: Vec<f64> = (0..50).map(|i| (i as f64).sin()).collect();
        let b: Vec<f64> = a.iter().map(|x| 3.0 * x + 1.0).collect();
        assert!((pearson(&a, &b) - 1.0).abs() < 1e-12);
    }
}
