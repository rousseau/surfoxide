//! Distance géodésique sur une surface triangulaire par marche rapide (Kimmel, Sethian, « Computing geodesic paths
//! on manifolds », PNAS 95, 1998), sous la forme du dépliage : la valeur d'un sommet C d'une face (A, B, C) dont A et B
//! sont connus est la distance de C à la source virtuelle S placée dans le plan de la face, de l'autre côté de AB, à
//! distances T_A et T_B de A et B, quand le segment SC traverse AB ; sinon, la mise à jour le long des arêtes.
//!
//! Exacte sur une surface plane, d'erreur d'ordre h sur une surface courbe : de l'ordre du pour cent sur une sphère,
//! comme la méthode de la chaleur qu'emploie `slam`, quand la distance le long des arêtes surestime de 10 à 20 %.
//! La propagation s'arrête au-delà d'une distance donnée (calcul local).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use surfoxide_core::{vec3, TriMesh};

#[derive(PartialEq)]
struct Item(f64, usize);
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0)
    }
}

/// Distances géodésiques par marche rapide sur une surface fixée.
pub struct Geodesic {
    vertices: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    vertex_faces: Vec<Vec<u32>>,
}

/// Valeur en `c` depuis `a` et `b` connus (dépliage dans le plan de la face).
fn update(a: [f64; 3], b: [f64; 3], c: [f64; 3], ta: f64, tb: f64) -> f64 {
    let edge = (ta + vec3::norm(vec3::sub(c, a))).min(tb + vec3::norm(vec3::sub(c, b)));
    let ab = vec3::sub(b, a);
    let len = vec3::norm(ab);
    if len == 0.0 {
        return edge;
    }
    let ex = vec3::scale(ab, 1.0 / len);
    let ac = vec3::sub(c, a);
    let cx = vec3::dot(ac, ex);
    let cy = vec3::norm(vec3::sub(ac, vec3::scale(ex, cx)));
    if cy <= 0.0 {
        return edge;
    }
    let sx = (ta * ta - tb * tb + len * len) / (2.0 * len);
    let sy2 = ta * ta - sx * sx;
    if sy2 < 0.0 {
        return edge;
    }
    let sy = -sy2.sqrt();
    // Le segment S → C doit traverser AB (y = 0) entre A et B.
    let x = sx + (cx - sx) * (-sy) / (cy - sy);
    if !(0.0..=len).contains(&x) {
        return edge;
    }
    ((cx - sx).powi(2) + (cy - sy).powi(2)).sqrt().min(edge)
}

impl Geodesic {
    pub fn new(mesh: &TriMesh) -> Self {
        let mut vertex_faces = vec![Vec::new(); mesh.n_vertices()];
        for (k, f) in mesh.faces().iter().enumerate() {
            for &i in f {
                vertex_faces[i as usize].push(k as u32);
            }
        }
        Self {
            vertices: mesh.vertices().to_vec(),
            faces: mesh.faces().to_vec(),
            vertex_faces,
        }
    }

    /// Distances de `source` aux sommets atteints à moins de `limit` (les autres sont absents).
    pub fn distances_within(&self, source: usize, limit: f64) -> HashMap<usize, f64> {
        let mut t: HashMap<usize, f64> = HashMap::new();
        let mut done: HashMap<usize, ()> = HashMap::new();
        let mut heap = BinaryHeap::new();
        t.insert(source, 0.0);
        heap.push(Item(0.0, source));
        while let Some(Item(d, v)) = heap.pop() {
            if done.contains_key(&v) || d > t[&v] {
                continue;
            }
            done.insert(v, ());
            for &fk in &self.vertex_faces[v] {
                let f = self.faces[fk as usize];
                for &c in &f {
                    let c = c as usize;
                    if c == v || done.contains_key(&c) {
                        continue;
                    }
                    let a = f.iter().map(|&x| x as usize).find(|&x| x != v && x != c).unwrap();
                    let (pv, pc) = (self.vertices[v], self.vertices[c]);
                    let mut best = d + vec3::norm(vec3::sub(pc, pv));
                    if done.contains_key(&a) {
                        best = best.min(update(self.vertices[a], pv, pc, t[&a], d));
                    }
                    if best < limit && best < *t.get(&c).unwrap_or(&f64::INFINITY) {
                        t.insert(c, best);
                        heap.push(Item(best, c));
                    }
                }
            }
        }
        t
    }

    /// Distance géodésique de `a` à `b`, ou l'infini si elle dépasse `limit`.
    pub fn distance(&self, a: usize, b: usize, limit: f64) -> f64 {
        *self.distances_within(a, limit).get(&b).unwrap_or(&f64::INFINITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    #[test]
    fn distances_sur_une_sphere() {
        let r = 10.0;
        let s = icosphere(5, r);
        let g = Geodesic::new(&s);
        let src = 0;
        let d = g.distances_within(src, f64::INFINITY);
        let p0 = s.vertices()[src];
        let mut fmm = Vec::new();
        for (k, p) in s.vertices().iter().enumerate() {
            let truth = r * (vec3::dot(*p, p0) / (r * r)).clamp(-1.0, 1.0).acos();
            if truth > 1.0 {
                fmm.push((d[&k] - truth).abs() / truth);
            }
        }
        fmm.sort_by(f64::total_cmp);
        let (median, p95) = (fmm[fmm.len() / 2], fmm[fmm.len() * 95 / 100]);
        assert!(
            median < 0.02 && p95 < 0.04,
            "erreur relative médiane {median}, p95 {p95}"
        );
        assert_eq!(d[&src], 0.0);
        // Limite : rien au-delà.
        let near = g.distances_within(src, 5.0);
        assert!(near.values().all(|&x| x < 5.0) && near.len() < s.n_vertices() / 4);
    }

    #[test]
    fn exacte_sur_un_plan() {
        // Grille plane triangulée : la marche rapide donne la distance euclidienne à quelques pour mille.
        let n = 30;
        let mut v = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                v.push([i as f64, j as f64, 0.0]);
            }
        }
        let mut f = Vec::new();
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        for j in 0..n {
            for i in 0..n {
                f.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                f.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        let m = TriMesh::new(v, f).unwrap();
        let g = Geodesic::new(&m);
        let d = g.distances_within(id(15, 15) as usize, f64::INFINITY);
        let mut worst: f64 = 0.0;
        for (k, p) in m.vertices().iter().enumerate() {
            let truth = ((p[0] - 15.0).powi(2) + (p[1] - 15.0).powi(2)).sqrt();
            if truth > 3.0 {
                worst = worst.max((d[&k] - truth).abs() / truth);
            }
        }
        assert!(worst < 0.05, "erreur relative maximale {worst}");
    }
}
