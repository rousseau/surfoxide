//! Puits sulcaux et leurs bassins (Auzias, Brun, Deruelle, Coulon, « Deep sulcal landmarks: algorithmic and
//! conceptual improvements in the definition and extraction of sulcal pits », NeuroImage 111, 2015).
//!
//! Un puits est un minimum local de la profondeur sulcale (ici la DPF*, négative au fond des sillons) ; son bassin
//! est l'ensemble des sommets qui s'y écoulent. Les sommets sont inondés du plus profond au moins profond (ligne de
//! partage des eaux) ; quand deux bassins se rencontrent, le moins profond est fusionné dans l'autre si sa hauteur de
//! crête (profondeur de son puits moins celle du sommet de rencontre) est sous `ridge`, ou si son aire est sous
//! `area`. Une dernière passe fusionne tout puits situé, le long des arêtes, à moins de `distance` d'un puits plus
//! profond.
//!
//! Choix propres à surfoxide :
//! - la profondeur est la DPF* (sans dimension) et non la DPF en mm : `ridge` est en unités de DPF*, `area` et
//!   `distance` sont des fractions de L² et de L (longueur caractéristique de la DPF*), si bien que les puits d'une
//!   surface et de son homothétique sont les mêmes ;
//! - seuils par défaut : ceux de l'article (crête 1,5 mm, aire 50 mm², distance 20 mm, chez l'adulte, sur la DPF de
//!   paramètre α = 0,03 mm⁻²) ramenés à l'échelle d'un hémisphère adulte (L ≈ 80 mm) ; la crête est en outre
//!   multipliée par 0,03 / (α_ref / L²) ≈ 0,38, la DPF* de α_ref = 500 lissant plus (amplitude en 1/α) ; ces
//!   seuils restent à étalonner sur l'atlas fœtal contre slam ;
//! - distance mesurée le long des arêtes (Dijkstra), sans masque de la paroi médiale.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use surfoxide_core::TriMesh;

/// Seuils de fusion des bassins.
#[derive(Debug, Clone, Copy)]
pub struct PitParams {
    /// Hauteur de crête minimale (unités de DPF*).
    pub ridge: f64,
    /// Aire minimale d'un bassin, en fraction de L².
    pub area: f64,
    /// Distance minimale entre deux puits le long des arêtes, en fraction de L.
    pub distance: f64,
}

impl Default for PitParams {
    fn default() -> Self {
        // Auzias et al. 2015 : 1,5 mm, 50 mm², 20 mm, pour un hémisphère adulte de longueur caractéristique ≈ 80 mm ;
        // crête ramenée de la DPF (α = 0,03 mm⁻²) à la DPF* (α = 500 / 80² mm⁻²).
        const L_ADULT: f64 = 80.0;
        let alpha_star = crate::depth::ALPHA_REF / (L_ADULT * L_ADULT);
        Self {
            ridge: 1.5 / L_ADULT * (0.03 / alpha_star),
            area: 50.0 / (L_ADULT * L_ADULT),
            distance: 20.0 / L_ADULT,
        }
    }
}

/// Un puits : sommet, profondeur (DPF*, négative au fond d'un sillon) et aire de son bassin (mm²).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pit {
    pub vertex: usize,
    pub depth: f64,
    pub basin_area: f64,
}

/// Puits triés du plus profond au moins profond, et bassin de chaque sommet (indice dans `pits`).
#[derive(Debug, Clone)]
pub struct Pits {
    pub pits: Vec<Pit>,
    pub basin: Vec<usize>,
}

fn neighbours(n: usize, faces: &[[u32; 3]]) -> Vec<Vec<(usize, f64)>> {
    let mut nb: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for f in faces {
        for k in 0..3 {
            let (a, b) = (f[k] as usize, f[(k + 1) % 3] as usize);
            if !nb[a].iter().any(|&(j, _)| j == b) {
                nb[a].push((b, 0.0));
                nb[b].push((a, 0.0));
            }
        }
    }
    nb
}

fn vertex_areas(mesh: &TriMesh) -> Vec<f64> {
    let v = mesh.vertices();
    let mut w = vec![0.0; v.len()];
    for f in mesh.faces() {
        let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
        let (u, t) = (
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        let x = [
            u[1] * t[2] - u[2] * t[1],
            u[2] * t[0] - u[0] * t[2],
            u[0] * t[1] - u[1] * t[0],
        ];
        let area = 0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        for &i in f {
            w[i as usize] += area / 3.0;
        }
    }
    w
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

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

/// Puits sulcaux de `mesh` pour la profondeur `dpf` (DPF*, une valeur par sommet, négative au fond des sillons) et la
/// longueur caractéristique `length` (mm) de la DPF*.
pub fn sulcal_pits(mesh: &TriMesh, dpf: &[f64], length: f64, params: &PitParams) -> Pits {
    let n = mesh.n_vertices();
    assert_eq!(dpf.len(), n, "une profondeur par sommet");
    let mut nb = neighbours(n, mesh.faces());
    let v = mesh.vertices();
    for (i, list) in nb.iter_mut().enumerate() {
        for (j, d) in list.iter_mut() {
            let (p, q) = (v[i], v[*j]);
            *d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
        }
    }
    let areas = vertex_areas(mesh);
    let (area_min, dist_min) = (params.area * length * length, params.distance * length);

    // Inondation, du plus profond (DPF* la plus basse) au moins profond.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| dpf[a].total_cmp(&dpf[b]).then(a.cmp(&b)));
    const NONE: usize = usize::MAX;
    let mut label = vec![NONE; n];
    let mut parent: Vec<usize> = (0..n).collect();
    let mut pit_of = vec![NONE; n];
    let mut area = vec![0.0; n];
    for &i in &order {
        let mut roots: Vec<usize> = nb[i]
            .iter()
            .filter(|&&(j, _)| label[j] != NONE)
            .map(|&(j, _)| find(&mut parent, label[j]))
            .collect();
        roots.sort_unstable();
        roots.dedup();
        let root = match roots.len() {
            0 => {
                pit_of[i] = i;
                i
            }
            _ => {
                roots.sort_by(|&a, &b| dpf[pit_of[a]].total_cmp(&dpf[pit_of[b]]).then(a.cmp(&b)));
                let deep = roots[0];
                for &b in &roots[1..] {
                    let ridge = dpf[i] - dpf[pit_of[b]];
                    if ridge < params.ridge || area[b] < area_min {
                        parent[b] = deep;
                        area[deep] += area[b];
                    }
                }
                deep
            }
        };
        label[i] = root;
        area[root] += areas[i];
    }

    // Distance : un puits à moins de `dist_min` d'un puits plus profond lui est fusionné.
    let mut roots: Vec<usize> = (0..n)
        .filter(|&i| find(&mut parent, i) == i && pit_of[i] != NONE)
        .collect();
    roots.sort_by(|&a, &b| dpf[pit_of[a]].total_cmp(&dpf[pit_of[b]]).then(a.cmp(&b)));
    let mut alive: Vec<bool> = vec![false; n];
    for &r in &roots {
        alive[pit_of[r]] = true;
    }
    let mut dist = vec![f64::INFINITY; n];
    let mut touched = Vec::new();
    for &r in &roots {
        let p = pit_of[r];
        if !alive[p] {
            continue;
        }
        let mut heap = BinaryHeap::new();
        dist[p] = 0.0;
        touched.push(p);
        heap.push(Item(0.0, p));
        while let Some(Item(d, i)) = heap.pop() {
            if d > dist[i] {
                continue;
            }
            if i != p && alive[i] {
                // Puits moins profond (les plus profonds ont été traités avant) : fusionné.
                alive[i] = false;
                let (ri, rp) = (find(&mut parent, i), find(&mut parent, p));
                if ri != rp {
                    parent[ri] = rp;
                    area[rp] += area[ri];
                }
            }
            for &(j, w) in &nb[i] {
                let e = d + w;
                if e < dist_min && e < dist[j] {
                    if dist[j].is_infinite() {
                        touched.push(j);
                    }
                    dist[j] = e;
                    heap.push(Item(e, j));
                }
            }
        }
        for &t in &touched {
            dist[t] = f64::INFINITY;
        }
        touched.clear();
    }

    // Puits restants, du plus profond au moins profond, et bassin de chaque sommet.
    let mut kept: Vec<usize> = (0..n)
        .filter(|&i| find(&mut parent, i) == i && pit_of[i] != NONE)
        .collect();
    kept.sort_by(|&a, &b| dpf[pit_of[a]].total_cmp(&dpf[pit_of[b]]).then(a.cmp(&b)));
    let mut index = vec![NONE; n];
    let pits: Vec<Pit> = kept
        .iter()
        .enumerate()
        .map(|(k, &r)| {
            index[r] = k;
            Pit {
                vertex: pit_of[r],
                depth: dpf[pit_of[r]],
                basin_area: area[r],
            }
        })
        .collect();
    let basin = (0..n).map(|i| index[find(&mut parent, label[i])]).collect();
    Pits { pits, basin }
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    fn gauss(p: [f64; 3], c: [f64; 3], s: f64) -> f64 {
        let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
        (-d2 / (s * s)).exp()
    }

    fn unit(c: [f64; 3]) -> [f64; 3] {
        let r = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        [c[0] / r, c[1] / r, c[2] / r]
    }

    fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
        let (a, b) = (unit(a), unit(b));
        (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    }

    const CENTRES: [[f64; 3]; 4] = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, -0.3, -1.0]];

    #[test]
    fn puits_aux_minimums_d_un_champ_connu() {
        let s = icosphere(4, 1.0);
        let dpf: Vec<f64> = s
            .vertices()
            .iter()
            .map(|&p| {
                -CENTRES
                    .iter()
                    .enumerate()
                    .map(|(k, &c)| (1.0 + 0.2 * k as f64) * gauss(p, unit(c), 0.5))
                    .sum::<f64>()
            })
            .collect();
        let r = sulcal_pits(&s, &dpf, 1.0, &PitParams::default());
        assert_eq!(r.pits.len(), 4, "{:?}", r.pits);
        // Le plus profond en premier : centre n° 3 (amplitude 1,6).
        assert!(angle(s.vertices()[r.pits[0].vertex], CENTRES[3]) < 5.0);
        for c in CENTRES {
            assert!(
                r.pits.iter().any(|p| angle(s.vertices()[p.vertex], c) < 5.0),
                "pas de puits près de {c:?}"
            );
        }
        // Chaque sommet a un bassin, et les aires des bassins font celle de la sphère.
        let total: f64 = r.pits.iter().map(|p| p.basin_area).sum();
        assert!((total - s.area()).abs() < 1e-9 * s.area());
        assert!(r.basin.iter().all(|&b| b < r.pits.len()));
    }

    #[test]
    fn petite_ondulation_fusionnee_par_la_crete() {
        let s = icosphere(4, 1.0);
        let big = unit([1.0, 0.0, 0.0]);
        let small = unit([0.8, 0.6, 0.0]);
        let field = |amp: f64| -> Vec<f64> {
            s.vertices()
                .iter()
                .map(|&p| -(gauss(p, big, 0.6) + amp * gauss(p, small, 0.15)))
                .collect()
        };
        let params = PitParams {
            ridge: 0.05,
            area: 0.0,
            distance: 0.0,
        };
        // Petite ondulation (crête < 0,05) : un seul puits ; grande : deux.
        assert_eq!(sulcal_pits(&s, &field(0.03), 1.0, &params).pits.len(), 1);
        assert_eq!(sulcal_pits(&s, &field(0.5), 1.0, &params).pits.len(), 2);
        // La distance fusionne aussi les deux puits (≈ 0,64 le long des arêtes).
        let near = PitParams {
            distance: 1.0,
            ..params
        };
        assert_eq!(sulcal_pits(&s, &field(0.5), 1.0, &near).pits.len(), 1);
    }

    #[test]
    fn invariance_d_echelle() {
        let s = icosphere(4, 1.0);
        let dpf: Vec<f64> = s
            .vertices()
            .iter()
            .map(|&p| -CENTRES.iter().map(|&c| gauss(p, unit(c), 0.5)).sum::<f64>())
            .collect();
        let big = TriMesh::new(
            s.vertices()
                .iter()
                .map(|p| [30.0 * p[0], 30.0 * p[1], 30.0 * p[2]])
                .collect(),
            s.faces().to_vec(),
        )
        .unwrap();
        let params = PitParams {
            distance: 0.5,
            area: 0.05,
            ..PitParams::default()
        };
        let a = sulcal_pits(&s, &dpf, 1.0, &params);
        let b = sulcal_pits(&big, &dpf, 30.0, &params);
        assert_eq!(a.basin, b.basin);
        assert_eq!(
            a.pits.iter().map(|p| p.vertex).collect::<Vec<_>>(),
            b.pits.iter().map(|p| p.vertex).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sphere_bosselee_puits_au_fond_des_creux() {
        // Sphère creusée de quatre fossettes : la DPF* doit y être minimale et les puits y tomber.
        let s = icosphere(5, 1.0);
        let dented = TriMesh::new(
            s.vertices()
                .iter()
                .map(|&p| {
                    let r = 30.0 * (1.0 - 0.2 * CENTRES.iter().map(|&c| gauss(p, unit(c), 0.35)).sum::<f64>());
                    [r * p[0], r * p[1], r * p[2]]
                })
                .collect(),
            s.faces().to_vec(),
        )
        .unwrap();
        let curv = crate::curvature(&dented);
        let d = crate::dpf_star(&dented, &curv.mean, crate::depth::ALPHA_REF, crate::Length::ConvexHull);
        let r = sulcal_pits(&dented, &d.depth, d.characteristic_length, &PitParams::default());
        for c in CENTRES {
            assert!(
                r.pits.iter().any(|p| angle(dented.vertices()[p.vertex], c) < 8.0),
                "pas de puits près de {c:?} : {:?}",
                r.pits
                    .iter()
                    .map(|p| (dented.vertices()[p.vertex], p.depth))
                    .collect::<Vec<_>>()
            );
        }
        assert!(r.pits.len() <= 6, "{} puits", r.pits.len());
    }
}
