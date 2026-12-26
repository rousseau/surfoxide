//! Puits sulcaux et leurs bassins (Auzias, Brun, Deruelle, Coulon, « Deep sulcal landmarks: algorithmic and
//! conceptual improvements in the definition and extraction of sulcal pits », NeuroImage 111, 2015), selon le code de
//! référence des auteurs (`slam`, `watershed.py`, version 0.1.3).
//!
//! Un puits est un minimum local de la profondeur sulcale (ici la DPF*, négative au fond des sillons) ; son bassin
//! est l'ensemble des sommets qui s'y écoulent. Les sommets sont inondés du plus profond au moins profond (ligne de
//! partage des eaux). Un sommet qui touche plusieurs bassins rejoint celui de son voisin le plus profond ; à la
//! première rencontre de deux bassins, le moins profond est fusionné dans l'autre si sa hauteur de crête (profondeur
//! du sommet de rencontre moins celle de son puits) est sous `ridge` **et** si la distance entre les deux puits est
//! sous `distance` × L (L : racine cubique du volume de l'enveloppe convexe). Enfin, chaque bassin d'aire au plus
//! `area` × aire de la surface est fusionné, du plus petit au plus grand, dans le bassin voisin avec lequel il partage
//! la plus longue frontière.
//!
//! La profondeur attendue est la DPF* de `slam` ([`slam_depth`]) : celle de `surfx depth` suit le code DPF-star des
//! auteurs, dont la normalisation diffère (α_ref = 500 y équivaut à α = 2000 dans `slam`, pour une amplitude huit fois
//! plus grande) ; `slam` et ses seuils sont la référence des puits.
//!
//! Écarts à `slam` : distance entre puits par marche rapide ([`crate::geodesic`]) au lieu de la méthode de la chaleur
//! (à 1 ou 2 % l'une de l'autre) ; pas de filtre des courbures aberrantes (1 % des sommets) ; pas de masque de la paroi
//! médiale. Sur l'atlas fœtal dHCP (28, 32 et 36 SA), avec la même profondeur et la même distance, les puits sont les
//! mêmes sommets que ceux de `slam` (332 sur 332). Seuils par défaut : distance 20 mm et aire 50 mm² de l'article,
//! ramenés à un hémisphère adulte (L ≈ 80 mm, aire ≈ 91 500 mm², moyenne de groupe citée dans `slam`)
//! ([`PitParams::adult`]) ; crête 0,0022 en DPF* de `slam`, la plus reproductible chez le fœtus ; aire par défaut
//! relevée à 0,4 % de la surface ([`FETAL_AREA`], choix du 25 décembre 2026). Exclure la paroi médiale par le masque
//! du cortex ([`sulcal_pits_masked`]).

use std::collections::HashSet;

use surfoxide_core::TriMesh;

/// Seuils de fusion des bassins (sémantique de `slam`).
#[derive(Debug, Clone, Copy)]
pub struct PitParams {
    /// Hauteur de crête sous laquelle deux bassins proches fusionnent (unités de la DPF* de `slam`).
    pub ridge: f64,
    /// Distance entre puits sous laquelle deux bassins à crête basse fusionnent, en fraction de L ; 1 ou plus : pas de
    /// condition de distance (`thresh_dist_perc` ≥ 100 dans `slam`).
    pub distance: f64,
    /// Aire au plus de laquelle un bassin est fusionné dans un voisin, en fraction de l'aire de la surface.
    pub area: f64,
}

/// Longueur caractéristique d'un hémisphère adulte (mm) et son aire (mm²), pour ramener les seuils de l'article.
const L_ADULT: f64 = 80.0;
const AREA_ADULT: f64 = 91_500.0;

/// α_ref de la DPF* de surfoxide qui donne celle de `slam` (α = 500), à un facteur [`SLAM_SCALE`] près.
pub const SLAM_ALPHA_REF: f64 = 125.0;
/// Facteur qui ramène cette DPF* à l'amplitude de celle de `slam`.
pub const SLAM_SCALE: f64 = 1.0 / 8.0;

/// DPF* de `slam` (α = 500) : DPF* de surfoxide de paramètre [`SLAM_ALPHA_REF`], multipliée par [`SLAM_SCALE`]
/// (corrélation de 0,996 à 0,9999 sur l'atlas fœtal dHCP, 1 sans le filtre des courbures de `slam`).
pub fn slam_depth(mesh: &TriMesh) -> Vec<f64> {
    let curv = crate::curvature(mesh);
    crate::dpf_star(mesh, &curv.mean, SLAM_ALPHA_REF, crate::Length::ConvexHull)
        .depth
        .into_iter()
        .map(|d| d * SLAM_SCALE)
        .collect()
}

/// Aire minimale d'un bassin par défaut, en fraction de la surface : 0,4 %, choisie sur des fœtus de 21 à 37 SA (deux
/// segmentations d'une même séance, séances successives) parce qu'elle rend les puits nettement plus reproductibles
/// que l'aire adulte de l'article (0,055 %), en gardant une cinquantaine de puits par hémisphère.
pub const FETAL_AREA: f64 = 0.004;

impl Default for PitParams {
    /// Réglages fœtaux : crête et distance de l'article ramenées à l'échelle, aire [`FETAL_AREA`].
    fn default() -> Self {
        Self {
            area: FETAL_AREA,
            ..Self::adult()
        }
    }
}

impl PitParams {
    /// Réglages de l'article chez l'adulte (aire 50 mm², distance 20 mm, ramenées à l'échelle) et crête provisoire.
    pub fn adult() -> Self {
        Self {
            ridge: 0.0022,
            distance: 20.0 / L_ADULT,
            area: 50.0 / AREA_ADULT,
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

pub(crate) fn neighbours(mesh: &TriMesh) -> Vec<Vec<(usize, f64)>> {
    let v = mesh.vertices();
    let mut nb: Vec<Vec<(usize, f64)>> = vec![Vec::new(); v.len()];
    for f in mesh.faces() {
        for k in 0..3 {
            let (a, b) = (f[k] as usize, f[(k + 1) % 3] as usize);
            if !nb[a].iter().any(|&(j, _)| j == b) {
                let (p, q) = (v[a], v[b]);
                let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
                nb[a].push((b, d));
                nb[b].push((a, d));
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

/// Puits sulcaux de `mesh` pour la profondeur `dpf` (DPF*, une valeur par sommet, négative au fond des sillons) et la
/// longueur caractéristique `length` (mm) de la DPF*.
pub fn sulcal_pits(mesh: &TriMesh, dpf: &[f64], length: f64, params: &PitParams) -> Pits {
    sulcal_pits_masked(mesh, dpf, length, params, None)
}

/// Bassin des sommets exclus par le masque (`Pits::basin`).
pub const EXCLUDED: usize = usize::MAX;

/// Comme [`sulcal_pits`], en excluant de l'inondation les sommets où `keep` est faux (paroi médiale, comme le masque
/// de `slam`) : ils n'ont ni puits ni bassin ([`EXCLUDED`]) ; le seuil d'aire reste relatif à toute la surface.
pub fn sulcal_pits_masked(mesh: &TriMesh, dpf: &[f64], length: f64, params: &PitParams, keep: Option<&[bool]>) -> Pits {
    let n = mesh.n_vertices();
    assert_eq!(dpf.len(), n, "une profondeur par sommet");
    if let Some(k) = keep {
        assert_eq!(k.len(), n, "un masque par sommet");
    }
    let kept_vertex = |i: usize| keep.is_none_or(|k| k[i]);
    let nb = neighbours(mesh);
    let geodesic = crate::geodesic::Geodesic::new(mesh);
    let areas = vertex_areas(mesh);
    let total_area: f64 = areas.iter().sum();
    let dist_max = params.distance * length;
    let check_distance = params.distance < 1.0;

    // Inondation, du plus profond (DPF* la plus basse) au moins profond. Les bassins sont numérotés dans l'ordre de
    // création : un numéro plus petit est un puits plus profond. `parent` : fusions (vers le plus profond) ; `met` :
    // bassins déjà rencontrés sans fusion.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| dpf[a].total_cmp(&dpf[b]).then(a.cmp(&b)));
    const NONE: usize = usize::MAX;
    let mut label = vec![NONE; n];
    let mut pit: Vec<usize> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut met: Vec<HashSet<usize>> = Vec::new();
    for &i in order.iter().filter(|&&i| kept_vertex(i)) {
        let mut labelled: Vec<usize> = nb[i].iter().map(|&(j, _)| j).filter(|&j| label[j] != NONE).collect();
        if labelled.is_empty() {
            label[i] = pit.len();
            pit.push(i);
            parent.push(pit.len() - 1);
            met.push(HashSet::new());
            continue;
        }
        // Bassin du voisin le plus profond (plus petit numéro à profondeur égale).
        labelled.sort_by(|&a, &b| {
            dpf[a]
                .total_cmp(&dpf[b])
                .then(find(&mut parent, label[a]).cmp(&find(&mut parent, label[b])))
        });
        let mut lab = find(&mut parent, label[labelled[0]]);
        label[i] = lab;
        let mut others: Vec<usize> = labelled.iter().map(|&j| find(&mut parent, label[j])).collect();
        others.sort_unstable();
        others.dedup();
        for other in others {
            let other = find(&mut parent, other);
            lab = find(&mut parent, lab);
            if other == lab {
                continue;
            }
            let (bi, bj) = (lab.min(other), lab.max(other));
            if met[bi].contains(&bj) {
                continue;
            }
            let ridge = (dpf[pit[bj]] - dpf[i]).abs();
            let mut merge = false;
            if ridge < params.ridge {
                let d = if check_distance {
                    geodesic.distance(pit[bi], pit[bj], dist_max)
                } else {
                    0.0
                };
                merge = d < dist_max || !check_distance;
            }
            if merge {
                parent[bj] = bi;
                let moved: Vec<usize> = met[bj].drain().collect();
                for k in moved {
                    met[k].remove(&bj);
                    if k != bi {
                        met[k].insert(bi);
                        met[bi].insert(k);
                    }
                }
            } else {
                met[bi].insert(bj);
                met[bj].insert(bi);
            }
        }
    }
    for l in label.iter_mut().filter(|l| **l != NONE) {
        *l = find(&mut parent, *l);
    }

    // Petits bassins : du plus petit au plus grand (aires d'avant ce filtrage, comme `slam`), fusionnés dans le
    // voisin de plus longue frontière.
    let mut area = vec![0.0; pit.len()];
    for i in (0..n).filter(|&i| label[i] != NONE) {
        area[label[i]] += areas[i];
    }
    let mut small: Vec<(usize, f64)> = (0..pit.len())
        .filter(|&b| parent[b] == b && area[b] <= params.area * total_area)
        .map(|b| (b, area[b]))
        .collect();
    small.sort_by(|a, b| a.1.total_cmp(&b.1));
    for (b, a) in small {
        let b = find(&mut parent, b);
        let mut border: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for i in 0..n {
            if label[i] == NONE || find(&mut parent, label[i]) != b {
                continue;
            }
            for &(j, _) in nb[i].iter().filter(|&&(j, _)| label[j] != NONE) {
                let lj = find(&mut parent, label[j]);
                if lj != b && met[b].contains(&lj) {
                    *border.entry(lj).or_default() += 1;
                }
            }
        }
        let Some((&target, _)) = border.iter().max_by(|x, y| x.1.cmp(y.1).then(y.0.cmp(x.0))) else {
            continue;
        };
        parent[b] = target;
        area[target] += a;
        let moved: Vec<usize> = met[b].drain().collect();
        for k in moved {
            met[k].remove(&b);
            if k != target {
                met[k].insert(target);
                met[target].insert(k);
            }
        }
    }

    // Puits restants, du plus profond au moins profond, et bassin de chaque sommet.
    let mut kept: Vec<usize> = (0..pit.len()).filter(|&b| find(&mut parent, b) == b).collect();
    kept.sort_by(|&a, &b| dpf[pit[a]].total_cmp(&dpf[pit[b]]).then(a.cmp(&b)));
    let mut index = vec![NONE; pit.len()];
    let mut basin_area = vec![0.0; pit.len()];
    for i in (0..n).filter(|&i| label[i] != NONE) {
        basin_area[find(&mut parent, label[i])] += areas[i];
    }
    let pits: Vec<Pit> = kept
        .iter()
        .enumerate()
        .map(|(k, &b)| {
            index[b] = k;
            Pit {
                vertex: pit[b],
                depth: dpf[pit[b]],
                basin_area: basin_area[b],
            }
        })
        .collect();
    let basin = (0..n)
        .map(|i| {
            if label[i] == NONE {
                EXCLUDED
            } else {
                index[find(&mut parent, label[i])]
            }
        })
        .collect();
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
    fn petite_ondulation_fusionnee_par_la_crete_et_la_distance() {
        let s = icosphere(4, 1.0);
        let big = unit([1.0, 0.0, 0.0]);
        let small = unit([0.5, 0.866, 0.0]);
        let dpf: Vec<f64> = s
            .vertices()
            .iter()
            .map(|&p| -(gauss(p, big, 0.6) + 0.3 * gauss(p, small, 0.15)))
            .collect();
        let count = |ridge: f64, distance: f64, area: f64| {
            // L = 2 : la distance entre les deux puits (≈ 1,1 le long des arêtes) vaut ≈ 0,55 L.
            sulcal_pits(&s, &dpf, 2.0, &PitParams { ridge, distance, area })
                .pits
                .len()
        };
        // Crête du petit bassin ≈ 0,25 : gardé sous un seuil de 0,02, fusionné sous 0,5 (sans condition de distance).
        assert_eq!(count(0.02, 1.0, 0.0), 2);
        assert_eq!(count(0.5, 1.0, 0.0), 1);
        // Les deux conditions sont requises : puits plus éloignés que 0,25 L, gardés ; plus proches que 0,9 L, fusionnés.
        assert_eq!(count(0.5, 0.25, 0.0), 2);
        assert_eq!(count(0.5, 0.9, 0.0), 1);
        // Filtrage par l'aire : le petit bassin rejoint le grand.
        let r = sulcal_pits(
            &s,
            &dpf,
            2.0,
            &PitParams {
                ridge: 0.0,
                distance: 1.0,
                area: 0.0,
            },
        );
        let smallest = r.pits.iter().map(|p| p.basin_area).fold(f64::MAX, f64::min) / s.area();
        assert_eq!(count(0.0, 1.0, smallest * 1.01), 1);
    }

    #[test]
    fn masque_exclut_des_sommets() {
        let s = icosphere(4, 1.0);
        let dpf: Vec<f64> = s
            .vertices()
            .iter()
            .map(|&p| -CENTRES.iter().map(|&c| gauss(p, unit(c), 0.5)).sum::<f64>())
            .collect();
        // Hémisphère x < 0 exclu : les puits en (−1, 0, 0) disparaissent, les sommets exclus n'ont pas de bassin.
        let keep: Vec<bool> = s.vertices().iter().map(|p| p[0] > -0.2).collect();
        let r = sulcal_pits_masked(&s, &dpf, 1.0, &PitParams::default(), Some(&keep));
        assert!(r.pits.iter().all(|p| keep[p.vertex]));
        assert!(!r.pits.iter().any(|p| angle(s.vertices()[p.vertex], CENTRES[1]) < 5.0));
        assert!(r.pits.iter().any(|p| angle(s.vertices()[p.vertex], CENTRES[0]) < 5.0));
        for (b, k) in r.basin.iter().zip(&keep) {
            assert_eq!(*b == EXCLUDED, !k);
        }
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
        let depth = slam_depth(&dented);
        let r = sulcal_pits(
            &dented,
            &depth,
            crate::Length::ConvexHull.of(&dented),
            &PitParams::default(),
        );
        // Les quatre puits les plus profonds tombent chacun dans une fossette.
        assert!(r.pits.len() >= 4);
        for c in CENTRES {
            assert!(
                r.pits[..4].iter().any(|p| angle(dented.vertices()[p.vertex], c) < 8.0),
                "pas de puits près de {c:?} : {:?}",
                r.pits
                    .iter()
                    .map(|p| (dented.vertices()[p.vertex], p.depth))
                    .collect::<Vec<_>>()
            );
        }
    }
}
