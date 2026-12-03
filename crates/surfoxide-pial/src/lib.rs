//! `surfoxide-pial` : surface piale sans apprentissage, par les lignes de courant du champ de Laplace
//! (Jones et al. 2000 ; Acosta et al. 2009).
//!
//! 1. [`sulcal_skeleton`] : dans les sillons enfouis, les deux berges de cortex se touchent sans LCR
//!    visible. La nappe médiane entre deux berges de substance blanche est repérée par le saut du plus
//!    proche voxel blanc entre voxels voisins, et traitée comme du LCR (comme l'ACE de CRUISE).
//! 2. [`solve_laplace`] : Δu = 0 sur le cortex, u = 0 sur la substance blanche, u = 1 ailleurs.
//! 3. [`Field::trace`] : depuis chaque sommet de la surface blanche, intégration RK4 de ∇u/‖∇u‖ jusqu'au
//!    niveau u = `stop`. Les lignes de courant d'un champ de gradient ne se croisent pas : l'application
//!    sommet blanc → sommet pial est bien définie et donne l'épaisseur corticale.
//! 4. [`pial_from_white`] : la piale part d'un léger décalage de la surface blanche et avance par pas le
//!    long des lignes de courant ; un pas qui créerait une intersection (avec elle-même ou avec la surface
//!    blanche) est retenu localement. La piale reste ainsi sans auto-intersection et contient strictement
//!    la surface blanche, avec la même connectivité.
//! 5. [`regularize`] : au fond des sillons, les lignes de courant convergent et rapprochent les sommets de
//!    la piale jusqu'à des arêtes de quelques micromètres. Une relaxation tangentielle locale, sans
//!    intersection, rend des triangles utilisables par un mailleur volumique (gyroxide).

pub mod midthickness;

pub use midthickness::midthickness;

use rayon::prelude::*;
use surfoxide_check::bvh::Bvh;
use surfoxide_check::distance::{closest_point_triangle, distance2_triangle};
use surfoxide_core::distance::feature_transform;
use surfoxide_core::vec3::{self, Vec3};
use surfoxide_core::volume::invert_affine;
use surfoxide_core::{Affine, TriMesh, VertexField, Volume};
use surfoxide_repair::{cone_direction, conflicting_vertices, conflicting_vertices_among, safe_update_with, Region};

/// Voxels du cortex sur la nappe médiane d'un sillon enfoui : le voxel blanc le plus proche diffère d'un
/// voisin à l'autre de plus de `max(3 h, ratio · d)` (h : plus grande taille de voxel, d : distance au
/// blanc).
pub fn sulcal_skeleton(white: &Volume<bool>, cortex: &Volume<bool>, ratio: f64) -> Volume<bool> {
    let (d2, feat) = feature_transform(white);
    let spacing = white.spacing();
    let h = spacing.into_iter().fold(0.0, f64::max);
    let dims = white.dims();
    let mut out = vec![false; white.len()];
    let world = |idx: u32| {
        let c = white.coords(idx as usize);
        [
            c[0] as f64 * spacing[0],
            c[1] as f64 * spacing[1],
            c[2] as f64 * spacing[2],
        ]
    };
    for idx in 0..white.len() {
        if !cortex.data()[idx] || white.data()[idx] {
            continue;
        }
        let f = feat.data()[idx];
        if f == u32::MAX {
            continue;
        }
        let d = d2.data()[idx].sqrt();
        let [i, j, k] = white.coords(idx);
        for (a, step) in [(0, 1usize), (1, dims[0]), (2, dims[0] * dims[1])] {
            let c = [i, j, k][a];
            if c + 1 >= dims[a] {
                continue;
            }
            let n = idx + step;
            if !cortex.data()[n] || white.data()[n] {
                continue;
            }
            let g = feat.data()[n];
            let jump = vec3::dist(world(f), world(g));
            let dn = d2.data()[n].sqrt();
            if jump > (3.0 * h).max(ratio * d.max(dn)) {
                out[idx] = true;
                out[n] = true;
            }
        }
    }
    white.with_data(out)
}

/// Résout Δu = 0 (surrelaxation rouge-noir, tailles de voxel prises en compte) sur `domain` privé de
/// `white`, avec u = 0 sur `white` et u = 1 ailleurs. S'arrête quand la plus grande variation d'un balayage
/// passe sous `tol`.
pub fn solve_laplace(white: &Volume<bool>, domain: &Volume<bool>, tol: f64, max_iter: usize) -> (Volume<f64>, usize) {
    let dims = white.dims();
    let s = white.spacing();
    let w = [1.0 / (s[0] * s[0]), 1.0 / (s[1] * s[1]), 1.0 / (s[2] * s[2])];
    let wsum = 2.0 * (w[0] + w[1] + w[2]);
    let stride = [1usize, dims[0], dims[0] * dims[1]];
    let mut u: Vec<f64> = (0..white.len())
        .map(|i| {
            if white.data()[i] {
                0.0
            } else if domain.data()[i] {
                0.5
            } else {
                1.0
            }
        })
        .collect();
    // Voxels actifs, hors du bord du volume (le bord reste fixé).
    let active: Vec<usize> = (0..white.len())
        .filter(|&i| {
            let c = white.coords(i);
            domain.data()[i] && !white.data()[i] && (0..3).all(|a| c[a] > 0 && c[a] + 1 < dims[a])
        })
        .collect();
    let (red, black): (Vec<usize>, Vec<usize>) = active.iter().partition(|&&i| {
        let c = white.coords(i);
        (c[0] + c[1] + c[2]).is_multiple_of(2)
    });
    let omega = 1.9;
    let mut iters = 0;
    while iters < max_iter {
        iters += 1;
        let mut max_delta: f64 = 0.0;
        for set in [&red, &black] {
            for &i in set.iter() {
                let mut acc = 0.0;
                for a in 0..3 {
                    acc += w[a] * (u[i + stride[a]] + u[i - stride[a]]);
                }
                let gs = acc / wsum;
                let new = u[i] + omega * (gs - u[i]);
                max_delta = max_delta.max((new - u[i]).abs());
                u[i] = new;
            }
        }
        if max_delta < tol {
            break;
        }
    }
    (white.with_data(u), iters)
}

/// Champ de Laplace prêt à l'intégration : valeurs, gradient (repère voxel) et géométrie.
pub struct Field {
    u: Volume<f64>,
    grad: [Vec<f64>; 3],
    inv: Affine,
    /// Transposée de l'inverse de la partie linéaire de l'affine : gradient voxel → gradient monde.
    to_world: [[f64; 3]; 3],
}

/// Paramètres de la piale.
#[derive(Debug, Clone, Copy)]
pub struct PialParams {
    /// Pas d'intégration (mm).
    pub step: f64,
    /// Longueur maximale d'une ligne de courant (mm).
    pub max_length: f64,
    /// Niveau de u où s'arrêtent les lignes de courant ; un peu sous 1, pour que deux berges d'un sillon
    /// enfoui ne se touchent pas.
    pub stop: f64,
    /// Décalage initial de la piale le long des lignes de courant (mm) : épaisseur minimale visée.
    pub min_offset: f64,
    /// Nombre de pas de progression de la piale.
    pub flow_steps: usize,
    /// Distance minimale (mm) qu'une face de la piale doit garder avec tout sommet de la surface blanche
    /// pendant la progression.
    pub min_distance: f64,
    /// Passes de rattrapage des sommets retenus, après la progression.
    pub catchup_passes: usize,
    /// Dégagement minimal (mm) entre un sommet de la piale et toute face de la piale qui ne lui est pas
    /// incidente : les deux berges d'un sillon enfoui restent séparées d'au moins cette distance, sans quoi
    /// l'auto-contact d'un simulateur (gyroxide) agirait dès l'état initial. 0 : pas de contrainte.
    pub min_clearance: f64,
    /// Si la recherche d'une direction de décalage depuis la normale échoue, prendre l'axe du cône des
    /// normales des faces incidentes ([`vec3::cone_axis`]) quand il convient ; sinon le sommet bloque.
    pub cone_axis: bool,
}

impl Default for PialParams {
    fn default() -> Self {
        Self {
            step: 0.05,
            max_length: 6.0,
            stop: 0.97,
            min_offset: 0.1,
            flow_steps: 10,
            min_distance: 0.03,
            catchup_passes: 6,
            min_clearance: 0.1,
            cone_axis: false,
        }
    }
}

impl Field {
    pub fn new(u: Volume<f64>) -> Self {
        let dims = u.dims();
        let stride = [1usize, dims[0], dims[0] * dims[1]];
        let mut grad = [vec![0.0; u.len()], vec![0.0; u.len()], vec![0.0; u.len()]];
        for idx in 0..u.len() {
            let c = u.coords(idx);
            for (a, g) in grad.iter_mut().enumerate() {
                let lo = if c[a] > 0 { idx - stride[a] } else { idx };
                let hi = if c[a] + 1 < dims[a] { idx + stride[a] } else { idx };
                let span = ((hi - lo) / stride[a]) as f64;
                g[idx] = if span > 0.0 {
                    (u.data()[hi] - u.data()[lo]) / span
                } else {
                    0.0
                };
            }
        }
        let a = *u.affine();
        let inv = invert_affine(&a).expect("affine inversible");
        // ∇_monde = L^{-T} ∇_voxel, avec L^{-1} = partie linéaire de l'inverse.
        let to_world = std::array::from_fn(|r| std::array::from_fn(|c| inv[c][r]));
        Field { u, grad, inv, to_world }
    }

    pub fn volume(&self) -> &Volume<f64> {
        &self.u
    }

    /// Interpolation trilinéaire de `data` au point voxel `p` (bords répliqués).
    fn trilinear(&self, data: &[f64], p: Vec3) -> f64 {
        let dims = self.u.dims();
        let mut base = [0usize; 3];
        let mut t = [0.0; 3];
        for a in 0..3 {
            let x = p[a].clamp(0.0, (dims[a] - 1) as f64);
            let i = (x.floor() as usize).min(dims[a].saturating_sub(2));
            base[a] = i;
            t[a] = x - i as f64;
        }
        let mut acc = 0.0;
        for c in 0..8 {
            let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
            let idx = (base[0] + o[0]).min(dims[0] - 1)
                + dims[0] * ((base[1] + o[1]).min(dims[1] - 1) + dims[1] * (base[2] + o[2]).min(dims[2] - 1));
            let wgt = (0..3)
                .map(|a| if o[a] == 1 { t[a] } else { 1.0 - t[a] })
                .product::<f64>();
            acc += wgt * data[idx];
        }
        acc
    }

    fn voxel(&self, p: Vec3) -> Vec3 {
        surfoxide_core::volume::apply_affine(&self.inv, p)
    }

    /// u au point monde `p`.
    pub fn value(&self, p: Vec3) -> f64 {
        self.trilinear(self.u.data(), self.voxel(p))
    }

    /// Gradient de u (repère monde, mm⁻¹) au point monde `p`.
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let q = self.voxel(p);
        let g = [0, 1, 2].map(|a| self.trilinear(&self.grad[a], q));
        std::array::from_fn(|r| (0..3).map(|c| self.to_world[r][c] * g[c]).sum())
    }

    /// Direction d'avancée : ∇u normalisé, ou `fallback` là où le gradient est négligeable (au cœur de la
    /// substance blanche).
    fn direction(&self, p: Vec3, fallback: Vec3) -> Vec3 {
        let g = self.gradient(p);
        if vec3::norm(g) > 1e-3 {
            vec3::normalize(g)
        } else {
            fallback
        }
    }

    /// Ligne de courant depuis `start` (normale sortante `normal`) jusqu'au niveau `params.stop`.
    pub fn trace(&self, start: Vec3, normal: Vec3, params: &PialParams) -> Vec<Vec3> {
        let h = params.step;
        let mut path = vec![start];
        let mut p = start;
        let mut length = 0.0;
        let mut dir = vec3::normalize(normal);
        let mut u = self.value(p);
        while u < params.stop && length < params.max_length {
            let k1 = self.direction(p, dir);
            let k2 = self.direction(vec3::add(p, vec3::scale(k1, h / 2.0)), k1);
            let k3 = self.direction(vec3::add(p, vec3::scale(k2, h / 2.0)), k2);
            let k4 = self.direction(vec3::add(p, vec3::scale(k3, h)), k3);
            let d = vec3::normalize(vec3::add(
                vec3::add(k1, vec3::scale(k2, 2.0)),
                vec3::add(vec3::scale(k3, 2.0), k4),
            ));
            let q = vec3::add(p, vec3::scale(d, h));
            let uq = self.value(q);
            if uq >= params.stop {
                // Dernier pas raccourci au niveau d'arrêt (interpolation linéaire de u).
                let t = if uq > u {
                    ((params.stop - u) / (uq - u)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                path.push(vec3::lerp(p, q, t));
                break;
            }
            path.push(q);
            p = q;
            u = uq;
            dir = d;
            length += h;
        }
        path
    }
}

/// Point situé à l'abscisse curviligne `s` sur `path` ; au-delà du bout, prolongement le long du dernier
/// segment (ou de `normal` si le chemin est réduit à un point).
pub fn point_at(path: &[Vec3], s: f64, normal: Vec3) -> Vec3 {
    let mut left = s;
    for w in path.windows(2) {
        let l = vec3::dist(w[0], w[1]);
        if left <= l && l > 0.0 {
            return vec3::lerp(w[0], w[1], left / l);
        }
        left -= l;
    }
    let last = *path.last().unwrap();
    let dir = if path.len() >= 2 {
        vec3::normalize(vec3::sub(last, path[path.len() - 2]))
    } else {
        vec3::normalize(normal)
    };
    vec3::add(last, vec3::scale(dir, left.max(0.0)))
}

fn path_length(path: &[Vec3]) -> f64 {
    path.windows(2).map(|w| vec3::dist(w[0], w[1])).sum()
}

/// Résultat de la construction de la piale.
pub struct Pial {
    pub mesh: TriMesh,
    /// Épaisseur corticale (mm) : longueur de la ligne de courant de Laplace de chaque sommet blanc (Jones
    /// et al. 2000), que la piale l'ait parcourue en entier ou non.
    pub thickness: VertexField,
    /// Sommets qui n'ont pas atteint le bout de leur ligne de courant.
    pub held: usize,
    /// Longueur moyenne (mm) de ligne de courant non parcourue par ces sommets.
    pub mean_missing: f64,
    /// Longueur de ligne de courant non parcourue, par sommet (mm).
    pub missing: VertexField,
}

impl Pial {
    /// Remplace la piale par `mesh`, issue d'une fusion de sommets : `sources[i]` liste les sommets d'origine
    /// réunis dans le sommet `i`. L'épaisseur et la longueur non parcourue sont moyennées sur ces sommets ; le
    /// nombre de sommets retenus devient celui des sommets dont la longueur non parcourue reste positive.
    pub fn merge_vertices(&mut self, mesh: TriMesh, sources: &[Vec<u32>]) {
        assert_eq!(mesh.n_vertices(), sources.len());
        let mean = |values: &[f64]| -> Vec<f64> {
            sources
                .iter()
                .map(|s| s.iter().map(|&v| values[v as usize]).sum::<f64>() / s.len() as f64)
                .collect()
        };
        self.thickness.values = mean(&self.thickness.values);
        self.missing.values = mean(&self.missing.values);
        let behind: Vec<f64> = self.missing.values.iter().copied().filter(|&m| m > 1e-6).collect();
        self.held = behind.len();
        self.mean_missing = behind.iter().sum::<f64>() / behind.len().max(1) as f64;
        self.mesh = mesh;
    }
}

/// Erreur de construction de la piale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PialError {
    pub message: String,
    /// Sommets de la surface blanche qui bloquent (à détendre avant de réessayer).
    pub blocked: Vec<u32>,
}

impl std::fmt::Display for PialError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PialError {}

/// Recule les sommets `seeds` de la surface blanche (et leurs `rings` premiers anneaux) de `depth` mm
/// vers l'intérieur, sans créer d'intersection, ni avec elle-même, ni avec `pial` si elle est donnée.
/// Fait de la place à la piale entre deux berges trop proches ; le déplacement reste de l'ordre de
/// quelques centièmes de millimètre.
pub fn shrink_white(white: &mut TriMesh, seeds: &[u32], rings: usize, depth: f64, pial: Option<&TriMesh>) -> usize {
    let nb = surfoxide_core::adjacency::vertex_neighbors(white);
    let normals = surfoxide_core::adjacency::vertex_normals(white);
    let mut region: std::collections::HashSet<u32> = seeds.iter().copied().collect();
    for _ in 0..rings {
        let more: Vec<u32> = region.iter().flat_map(|&v| nb[v as usize].iter().copied()).collect();
        region.extend(more);
    }
    let mut new = white.vertices().to_vec();
    for &v in &region {
        new[v as usize] = vec3::sub(new[v as usize], vec3::scale(normals[v as usize], depth));
    }
    safe_update_with(white, &new, |m, f| conflicting_vertices_among(m, pial, f))
}

/// Garantit, autant que possible, une distance d'au moins `eps` entre chaque sommet blanc et la piale, en
/// reculant les sommets blancs trop proches (au plus `rounds` passes). Rend le nombre de sommets blancs
/// encore trop proches.
pub fn enforce_min_distance(white: &mut TriMesh, pial: &TriMesh, eps: f64, rounds: usize) -> usize {
    let mut close = Vec::new();
    for _ in 0..=rounds {
        let bvh = Bvh::new(pial);
        let (v, f) = (pial.vertices(), pial.faces());
        close = white
            .vertices()
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let (g, d2) = bvh.nearest(p, |g| {
                    let t = f[g as usize];
                    distance2_triangle(p, v[t[0] as usize], v[t[1] as usize], v[t[2] as usize])
                })?;
                if d2 >= eps * eps {
                    return None;
                }
                let t = f[g as usize];
                let q = closest_point_triangle(p, v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
                Some((i as u32, q, eps - d2.sqrt()))
            })
            .collect::<Vec<_>>();
        if close.is_empty() {
            return 0;
        }
        // Recul de l'écart manquant, plus une petite marge, à l'opposé du point le plus proche de la piale :
        // la normale n'éloigne pas d'une face de la piale presque parallèle à elle.
        let mut new = white.vertices().to_vec();
        for &(i, q, missing) in &close {
            let p = new[i as usize];
            let away = vec3::normalize(vec3::sub(p, q));
            new[i as usize] = vec3::add(p, vec3::scale(away, missing + 0.2 * eps));
        }
        safe_update_with(white, &new, |m, f| conflicting_vertices_among(m, Some(pial), f));
    }
    close.len()
}

/// Sommets des faces de `surface` situées à moins de `eps` d'un sommet de `points`.
pub fn faces_near(surface: &TriMesh, points: &TriMesh, eps: f64) -> std::collections::HashSet<u32> {
    let bvh = Bvh::new(surface);
    let v = surface.vertices();
    let f = surface.faces();
    let mut out = std::collections::HashSet::new();
    for &p in points.vertices() {
        if let Some((g, d2)) = bvh.nearest(p, |g| {
            let t = f[g as usize];
            distance2_triangle(p, v[t[0] as usize], v[t[1] as usize], v[t[2] as usize])
        }) {
            if d2 < eps * eps {
                out.extend(f[g as usize]);
            }
        }
    }
    out
}

/// Dégagement de chaque sommet (distance à la plus proche face non incidente) et cette face.
fn clearance_with_faces(mesh: &TriMesh) -> Vec<(f64, u32)> {
    let bvh = Bvh::new(mesh);
    let (v, f) = (mesh.vertices(), mesh.faces());
    v.par_iter()
        .enumerate()
        .map(|(i, &p)| {
            bvh.nearest(p, |g| {
                let t = f[g as usize];
                if t.contains(&(i as u32)) {
                    return f64::INFINITY;
                }
                distance2_triangle(p, v[t[0] as usize], v[t[1] as usize], v[t[2] as usize])
            })
            .map_or((f64::INFINITY, u32::MAX), |(g, d2)| (d2.sqrt(), g))
        })
        .collect()
}

/// Sommets responsables d'un rapprochement : pour chaque sommet dont le dégagement est sous `eps` et plus
/// petit que `before` (dégagement avant le pas), le sommet et les trois sommets de la face la plus proche.
/// Un rapprochement présent avant le pas et qui ne s'aggrave pas n'est pas signalé.
fn close_contacts(mesh: &TriMesh, eps: f64, before: &[f64]) -> std::collections::HashSet<u32> {
    let mut out = std::collections::HashSet::new();
    if eps <= 0.0 {
        return out;
    }
    for (i, &(d, g)) in clearance_with_faces(mesh).iter().enumerate() {
        if d < eps && d < before[i] - 1e-9 {
            out.insert(i as u32);
            out.extend(mesh.faces()[g as usize]);
        }
    }
    out
}

/// Conflits d'un pas de la piale : intersections (avec elle-même ou la blanche), face trop près d'un sommet
/// blanc, berges trop rapprochées. Avec `faces`, seulement les conflits qui touchent ces faces (voir
/// [`safe_update_with`]).
fn pial_conflicts(
    m: &TriMesh,
    white: &TriMesh,
    min_distance: f64,
    min_clearance: f64,
    before: &[f64],
    region: Option<&Region>,
) -> std::collections::HashSet<u32> {
    let mut bad = conflicting_vertices_among(m, Some(white), region);
    match region {
        None => {
            bad.extend(faces_near(m, white, min_distance));
            bad.extend(close_contacts(m, min_clearance, before));
        }
        Some(r) => {
            bad.extend(faces_near_among(m, white, min_distance, r));
            bad.extend(close_contacts_among(m, min_clearance, before, r));
        }
    }
    bad
}

/// Pas de la grille des points pour les contrôles restreints (mm).
const GRID_CELL: f64 = 1.0;

/// Boîte de la face `f` de `mesh`, élargie de `eps`.
fn face_box(mesh: &TriMesh, f: u32, eps: f64) -> (Vec3, Vec3, [Vec3; 3]) {
    let t = mesh.faces()[f as usize].map(|i| mesh.vertices()[i as usize]);
    let lo = std::array::from_fn(|a| t.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min) - eps);
    let hi = std::array::from_fn(|a| t.iter().map(|p| p[a]).fold(f64::NEG_INFINITY, f64::max) + eps);
    (lo, hi, t)
}

/// Comme [`faces_near`], restreint aux sommets de `points` dont la face la plus proche a pu changer quand
/// seules les faces de la région ont bougé : ceux qui en sont à moins de `eps` (avant ou après le retour, d'où
/// la marge). Même
/// règle que [`faces_near`] : pour chacun, la face la plus proche de toute la surface, si elle est à moins
/// de `eps`.
fn faces_near_among(surface: &TriMesh, points: &TriMesh, eps: f64, region: &Region) -> std::collections::HashSet<u32> {
    let grid = surfoxide_check::PointGrid::new(points.vertices(), GRID_CELL);
    let mut candidates: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &f in &region.faces {
        let (lo, hi, _) = face_box(surface, f, eps + region.margin);
        grid.visit_box(lo, hi, |i| {
            candidates.insert(i);
        });
    }
    let mut out = std::collections::HashSet::new();
    if candidates.is_empty() {
        return out;
    }
    let bvh = Bvh::new(surface);
    let (v, f) = (surface.vertices(), surface.faces());
    for i in candidates {
        let p = points.vertices()[i as usize];
        if let Some((g, d2)) = bvh.nearest(p, |g| {
            let t = f[g as usize];
            distance2_triangle(p, v[t[0] as usize], v[t[1] as usize], v[t[2] as usize])
        }) {
            if d2 < eps * eps {
                out.extend(f[g as usize]);
            }
        }
    }
    out
}

/// Comme [`close_contacts`], restreint aux sommets dont le dégagement a pu changer quand seules les faces
/// de la région ont bougé : les sommets de ces faces et ceux qui en sont (ou en étaient) à moins de `eps`.
fn close_contacts_among(mesh: &TriMesh, eps: f64, before: &[f64], region: &Region) -> std::collections::HashSet<u32> {
    let mut out = std::collections::HashSet::new();
    if eps <= 0.0 {
        return out;
    }
    let grid = surfoxide_check::PointGrid::new(mesh.vertices(), GRID_CELL);
    let mut candidates: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &f in &region.faces {
        candidates.extend(mesh.faces()[f as usize]);
        let (lo, hi, _) = face_box(mesh, f, eps + region.margin);
        grid.visit_box(lo, hi, |i| {
            candidates.insert(i);
        });
    }
    let bvh = Bvh::new(mesh);
    let (v, faces) = (mesh.vertices(), mesh.faces());
    for i in candidates {
        let p = v[i as usize];
        let Some((g, d2)) = bvh.nearest(p, |g| {
            let t = faces[g as usize];
            if t.contains(&i) {
                return f64::INFINITY;
            }
            distance2_triangle(p, v[t[0] as usize], v[t[1] as usize], v[t[2] as usize])
        }) else {
            continue;
        };
        let d = d2.sqrt();
        if d < eps && d < before[i as usize] - 1e-9 {
            out.insert(i);
            out.extend(faces[g as usize]);
        }
    }
    out
}

/// Dégagement courant de chaque sommet (infini si la contrainte est désactivée).
fn clearances(mesh: &TriMesh, eps: f64) -> Vec<f64> {
    if eps <= 0.0 {
        return vec![f64::INFINITY; mesh.n_vertices()];
    }
    clearance_with_faces(mesh).into_iter().map(|(d, _)| d).collect()
}

/// Avec `SURFOXIDE_DEBUG`, affiche la plus courte arête de `mesh` après une étape de la piale, le nombre
/// d'arêtes sous `short` et la longueur de cette arête sur `white` (même triangulation).
pub fn debug_edges(step: &str, mesh: &TriMesh, white: &TriMesh, short: f64) {
    if std::env::var_os("SURFOXIDE_DEBUG").is_none() {
        return;
    }
    let (v, w) = (mesh.vertices(), white.vertices());
    let (mut n, mut best) = (0, (f64::INFINITY, 0u32, 0u32));
    for [a, b] in surfoxide_core::adjacency::edges(mesh) {
        let l = vec3::dist(v[a as usize], v[b as usize]);
        n += (l < short) as usize;
        if l < best.0 {
            best = (l, a, b);
        }
    }
    let (l, a, b) = best;
    eprintln!(
        "  piale, {step} : arête min {l:.4} mm ({a}–{b}, {:.4} mm sur la blanche, déplacements {:.3} et {:.3} mm), {n} arêtes < {short:.3} mm",
        vec3::dist(w[a as usize], w[b as usize]),
        vec3::dist(v[a as usize], w[a as usize]),
        vec3::dist(v[b as usize], w[b as usize]),
    );
}

/// Construit la piale à partir de la surface blanche `white` (fermée, sans auto-intersection) et du champ.
pub fn pial_from_white(white: &TriMesh, field: &Field, params: &PialParams) -> Result<Pial, PialError> {
    // Normales prises dans le cône des normales des faces incidentes : au droit d'un pli, un décalage le
    // long de la normale moyenne traverserait une face voisine, aussi petit soit-il.
    let vf = surfoxide_core::adjacency::vertex_faces(white);
    let fnorm = surfoxide_core::adjacency::face_normals(white);
    let normals: Vec<Vec3> = surfoxide_core::adjacency::vertex_normals(white)
        .into_iter()
        .enumerate()
        .map(|(v, n)| {
            let fs: Vec<Vec3> = vf[v].iter().map(|&f| fnorm[f as usize]).collect();
            cone_direction(n, &fs, 0.05)
                .or_else(|| {
                    let (axis, cos) = vec3::cone_axis(&fs);
                    (params.cone_axis && cos >= 0.05).then_some(axis)
                })
                .unwrap_or(n)
        })
        .collect();
    let paths: Vec<Vec<Vec3>> = white
        .vertices()
        .iter()
        .zip(&normals)
        .map(|(&p, &n)| field.trace(p, n, params))
        .collect();
    let lengths: Vec<f64> = paths.iter().map(|p| path_length(p)).collect();
    let at = |i: usize, s: f64| point_at(&paths[i], s, normals[i]);
    // Décalage initial le long de la normale, réduit localement tant qu'il crée des intersections (entre
    // deux berges très proches, ou là où la ligne de courant part en biais).
    let mut offset = vec![params.min_offset; white.n_vertices()];
    let ring = surfoxide_core::adjacency::vertex_neighbors(white);
    let mut pial = white.clone();
    // Réduction du décalage des sommets en conflit et de leurs voisins : un sommet ramené seul contre la
    // surface blanche ferait toucher celle-ci par les faces qui le relient aux voisins restés au large.
    // S'il reste des conflits, les sommets en cause sont rendus à l'appelant, qui peut détendre localement
    // la surface blanche avant de réessayer.
    const HALVINGS: usize = 12;
    let debug = std::env::var_os("SURFOXIDE_DEBUG").is_some();
    for (i, p) in pial.vertices_mut().iter_mut().enumerate() {
        *p = vec3::add(white.vertices()[i], vec3::scale(normals[i], offset[i]));
    }
    let short = 0.25 * surfoxide_core::adjacency::mean_edge_length(white);
    debug_edges("blanche d'entrée", white, white, short);
    debug_edges("décalage initial complet", &pial, white, short);
    let mut bad = conflicting_vertices(&pial, Some(white));
    let mut attempt = 0;
    while !bad.is_empty() && attempt < HALVINGS {
        let mut region: std::collections::HashSet<u32> = bad.clone();
        region.extend(bad.iter().flat_map(|&v| ring[v as usize].iter().copied()));
        for &v in &region {
            offset[v as usize] /= 2.0;
        }
        for (i, p) in pial.vertices_mut().iter_mut().enumerate() {
            *p = vec3::add(white.vertices()[i], vec3::scale(normals[i], offset[i]));
        }
        bad = conflicting_vertices(&pial, Some(white));
        attempt += 1;
        if debug {
            eprintln!("décalage initial, essai {attempt} : {} sommets en conflit", bad.len());
        }
    }
    // Au fond d'un creux serré, les normales convergent : le décalage raccourcit les arêtes (0,20 mm sur la
    // blanche, 0,03 mm sur la piale). Une arête plus courte que `min_clearance` est un dégagement trop
    // faible que la progression ne peut plus corriger (tout pas qui le réduit est refusé) et dont la plus
    // courte arête fixe le pas de temps de gyroxide. Une fois le décalage sans conflit, celui des sommets de
    // ces arêtes est réduit de moitié, sans descendre sous 1,5 × `min_distance` (en dessous, la piale resterait
    // collée à la blanche) ; une réduction qui crée un conflit est annulée et met fin à la reprise.
    if bad.is_empty() && params.min_clearance > 0.0 {
        let floor = 1.5 * params.min_distance;
        let white_edges: Vec<([u32; 2], f64)> = surfoxide_core::adjacency::edges(white)
            .into_iter()
            .map(|[a, b]| {
                (
                    [a, b],
                    vec3::dist(white.vertices()[a as usize], white.vertices()[b as usize]),
                )
            })
            .collect();
        for _ in 0..HALVINGS {
            let v = pial.vertices();
            let ends: std::collections::HashSet<u32> = white_edges
                .iter()
                .filter(|&&([a, b], lw)| {
                    let l = vec3::dist(v[a as usize], v[b as usize]);
                    l < params.min_clearance && l < lw
                })
                .flat_map(|&([a, b], _)| [a, b])
                .filter(|&i| offset[i as usize] > floor)
                .collect();
            if ends.is_empty() {
                break;
            }
            let previous = offset.clone();
            for &i in &ends {
                offset[i as usize] = (offset[i as usize] / 2.0).max(floor);
            }
            for &i in &ends {
                let i = i as usize;
                pial.vertices_mut()[i] = vec3::add(white.vertices()[i], vec3::scale(normals[i], offset[i]));
            }
            let conflicts = conflicting_vertices(&pial, Some(white));
            if debug {
                eprintln!(
                    "décalage initial, arêtes raccourcies : {} sommets réduits, {} conflits",
                    ends.len(),
                    conflicts.len()
                );
            }
            if !conflicts.is_empty() {
                offset = previous;
                for &i in &ends {
                    let i = i as usize;
                    pial.vertices_mut()[i] = vec3::add(white.vertices()[i], vec3::scale(normals[i], offset[i]));
                }
                break;
            }
        }
    }
    if !bad.is_empty() && debug {
        // Quelles faces blanches la piale décalée traverse-t-elle : celles du voisinage (sommets communs avec
        // la face de piale) ou des faces lointaines ?
        let pairs = surfoxide_check::cross_intersections(&pial, white);
        let (mut local, mut far) = (0, 0);
        for &(fp, fw) in &pairs {
            let tp = pial.faces()[fp as usize];
            let tw = white.faces()[fw as usize];
            if tw.iter().any(|x| tp.contains(x)) {
                local += 1;
            } else {
                far += 1;
                if far <= 3 {
                    let d = tp
                        .iter()
                        .map(|&a| {
                            tw.iter()
                                .map(|&b| vec3::dist(white.vertices()[a as usize], white.vertices()[b as usize]))
                                .fold(f64::INFINITY, f64::min)
                        })
                        .fold(f64::INFINITY, f64::min);
                    eprintln!("  traversée lointaine : face piale {tp:?}, face blanche {tw:?}, distance blanche minimale entre sommets {d:.3} mm");
                }
            }
        }
        eprintln!("  intersections piale/blanche : {local} avec une face voisine, {far} avec une face lointaine");
        let selfs = surfoxide_repair::intersecting_vertices(&pial);
        let nb = surfoxide_core::adjacency::vertex_neighbors(white);
        for &v in bad.iter().take(12) {
            let fs: Vec<Vec3> = vf[v as usize].iter().map(|&f| fnorm[f as usize]).collect();
            let cone = cone_direction(normals[v as usize], &fs, 0.05).is_some();
            let min_angle = vf[v as usize]
                .iter()
                .map(|&f| {
                    let t = white.faces()[f as usize].map(|i| white.vertices()[i as usize]);
                    surfoxide_check::quality::min_angle(t[0], t[1], t[2])
                })
                .fold(f64::INFINITY, f64::min);
            eprintln!(
                "  bloqué {v} : auto-intersection de la piale {}, valence {}, cône {cone}, angle min {min_angle:.1}°, décalage {:.1e}, |P−W| {:.2e}, direction {:?}",
                selfs.contains(&v),
                nb[v as usize].len(),
                offset[v as usize],
                vec3::dist(pial.vertices()[v as usize], white.vertices()[v as usize]),
                normals[v as usize]
            );
        }
    }
    if !bad.is_empty() {
        let mut blocked: Vec<u32> = bad.iter().copied().collect();
        blocked.sort_unstable();
        return Err(PialError {
            message: format!(
                "décalage initial de la piale impossible sans intersection ({} sommets)",
                bad.len()
            ),
            blocked,
        });
    }
    debug_edges("décalage initial réduit", &pial, white, short);
    // Progression par pas le long des lignes de courant.
    let mut reached = offset.clone();
    for k in 1..=params.flow_steps {
        let t = k as f64 / params.flow_steps as f64;
        let s: Vec<f64> = (0..white.n_vertices())
            .map(|i| (t * lengths[i]).max(offset[i]))
            .collect();
        let target: Vec<Vec3> = (0..white.n_vertices()).map(|i| at(i, s[i])).collect();
        // Un pas est retenu s'il ferait se couper la piale (avec elle-même ou avec la blanche), s'il
        // amènerait une face de la piale trop près d'un sommet blanc, ou deux berges trop près l'une de l'autre.
        let before = clearances(&pial, params.min_clearance);
        safe_update_with(&mut pial, &target, |m, f| {
            pial_conflicts(m, white, params.min_distance, params.min_clearance, &before, f)
        });
        for i in 0..white.n_vertices() {
            if pial.vertices()[i] == target[i] {
                reached[i] = s[i];
            }
        }
    }
    debug_edges("progression", &pial, white, short);
    // Rattrapage dans les sillons étroits : un sommet retenu tente la moitié du chemin qui lui reste, puis,
    // s'il est encore bloqué, une fraction deux fois plus petite ; ses voisins arrivés entre-temps ont
    // souvent libéré la place.
    let full: Vec<f64> = (0..white.n_vertices()).map(|i| lengths[i].max(offset[i])).collect();
    let mut frac = vec![0.5; white.n_vertices()];
    for _ in 0..params.catchup_passes {
        let behind: Vec<usize> = (0..white.n_vertices())
            .filter(|&i| reached[i] + 1e-6 < full[i] && frac[i] > 1.0 / 64.0)
            .collect();
        if behind.is_empty() {
            break;
        }
        let mut target = pial.vertices().to_vec();
        let mut tried = vec![0.0; white.n_vertices()];
        for &i in &behind {
            tried[i] = reached[i] + frac[i] * (full[i] - reached[i]);
            target[i] = at(i, tried[i]);
        }
        let before = clearances(&pial, params.min_clearance);
        safe_update_with(&mut pial, &target, |m, f| {
            pial_conflicts(m, white, params.min_distance, params.min_clearance, &before, f)
        });
        for &i in &behind {
            if pial.vertices()[i] == target[i] {
                reached[i] = tried[i];
            } else {
                frac[i] /= 2.0;
            }
        }
    }
    debug_edges("rattrapage", &pial, white, short);
    let missing: Vec<f64> = (0..white.n_vertices())
        .map(|i| (full[i] - reached[i]).max(0.0))
        .collect();
    let behind: Vec<f64> = missing.iter().copied().filter(|&m| m > 1e-6).collect();
    let mean_missing = behind.iter().sum::<f64>() / behind.len().max(1) as f64;
    let held = (0..white.n_vertices())
        .filter(|&i| reached[i] + 1e-9 < lengths[i].max(offset[i]))
        .count();
    Ok(Pial {
        mesh: pial,
        thickness: VertexField::new("thickness", full),
        held,
        mean_missing,
        missing: VertexField::new("missing", missing),
    })
}

/// Bilan de [`regularize`] : défauts de la piale avant et après.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegularizeReport {
    /// Arêtes plus courtes que le seuil, avant puis après.
    pub short_edges: (usize, usize),
    /// Triangles dont le plus petit angle est sous le seuil, avant puis après.
    pub sharp_triangles: (usize, usize),
    /// Plus courte arête (mm), avant puis après.
    pub min_edge: (f64, f64),
    /// Plus petit angle (degrés), avant puis après.
    pub min_angle: (f64, f64),
}

/// Sommets des arêtes plus courtes que `min_edge` et des triangles d'angle minimal sous `min_angle`
/// (degrés) ; rend aussi les compteurs et extrêmes.
fn pial_defects(mesh: &TriMesh, min_edge: f64, min_angle: f64) -> (Vec<u32>, usize, usize, f64, f64) {
    let v = mesh.vertices();
    let mut bad = std::collections::HashSet::new();
    let (mut n_short, mut n_sharp, mut e_min, mut a_min) = (0, 0, f64::INFINITY, f64::INFINITY);
    for f in mesh.faces() {
        let p = f.map(|i| v[i as usize]);
        let a = surfoxide_check::quality::min_angle(p[0], p[1], p[2]);
        a_min = a_min.min(a);
        if a < min_angle {
            n_sharp += 1;
            bad.extend(f);
        }
        for k in 0..3 {
            // Chaque arête intérieure est vue deux fois : on ne la compte que dans un sens.
            let (i, j) = (f[k], f[(k + 1) % 3]);
            let l = vec3::dist(p[k], p[(k + 1) % 3]);
            e_min = e_min.min(l);
            if l < min_edge {
                bad.extend([i, j]);
                n_short += (i < j) as usize;
            }
        }
    }
    (bad.into_iter().collect(), n_short, n_sharp, e_min, a_min)
}

/// Seuils de [`regularize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegularizeParams {
    /// Longueur d'arête minimale (mm).
    pub min_edge: f64,
    /// Plus petit angle admis d'un triangle (degrés).
    pub min_angle: f64,
    /// Distance minimale (mm) entre une face de la piale et un sommet blanc.
    pub min_distance: f64,
    /// Dégagement minimal (mm) entre un sommet de la piale et ses faces non incidentes.
    pub min_clearance: f64,
    /// Anneaux de voisins détendus autour des sommets fautifs.
    pub rings: usize,
    /// Nombre maximal de passes.
    pub rounds: usize,
}

/// Régularise les triangles de la piale par relaxation tangentielle des sommets fautifs (arête plus courte
/// que `min_edge`, triangle d'angle minimal sous `min_angle`) et de leurs `rings` anneaux, au plus
/// `rounds` passes. Chaque sommet glisse vers le barycentre de ses voisins dans son plan tangent, ce qui
/// étale les sommets tassés sans déplacer la surface ; un pas qui créerait une intersection (avec
/// elle-même ou avec `white`), approcherait une face à moins de `min_distance` d'un sommet blanc ou
/// réduirait sous `min_clearance` le dégagement d'un sommet est refusé. La connectivité, donc la
/// correspondance avec la surface blanche, est conservée.
pub fn regularize(pial: &mut TriMesh, white: &TriMesh, params: &RegularizeParams) -> RegularizeReport {
    let RegularizeParams {
        min_edge,
        min_angle,
        min_distance,
        min_clearance,
        rings,
        rounds,
    } = *params;
    let nb = surfoxide_core::adjacency::vertex_neighbors(pial);
    let (_, s0, a0, e0, m0) = pial_defects(pial, min_edge, min_angle);
    // Arrêt quand le nombre de défauts ne baisse plus pendant trois passes (sommets bloqués par les
    // contraintes) : chaque passe coûte un contrôle complet des intersections.
    let (mut best, mut stale) = (s0 + a0, 0);
    for _ in 0..rounds {
        let (bad, n_short, n_sharp, ..) = pial_defects(pial, min_edge, min_angle);
        if bad.is_empty() {
            break;
        }
        if n_short + n_sharp < best {
            (best, stale) = (n_short + n_sharp, 0);
        } else {
            stale += 1;
            if stale >= 3 {
                break;
            }
        }
        let mut region: std::collections::HashSet<u32> = bad.into_iter().collect();
        for _ in 0..rings {
            let more: Vec<u32> = region.iter().flat_map(|&v| nb[v as usize].iter().copied()).collect();
            region.extend(more);
        }
        let normals = surfoxide_core::adjacency::vertex_normals(pial);
        let v = pial.vertices().to_vec();
        let mut new = v.clone();
        for &i in &region {
            let n = &nb[i as usize];
            let mean = vec3::scale(
                n.iter().fold([0.0; 3], |acc, &j| vec3::add(acc, v[j as usize])),
                1.0 / n.len() as f64,
            );
            let d = vec3::sub(mean, v[i as usize]);
            let nrm = normals[i as usize];
            let tangential = vec3::sub(d, vec3::scale(nrm, vec3::dot(d, nrm)));
            new[i as usize] = vec3::add(v[i as usize], vec3::scale(tangential, 0.5));
        }
        let before = clearances(pial, min_clearance);
        let held = safe_update_with(pial, &new, |m, f| {
            pial_conflicts(m, white, min_distance, min_clearance, &before, f)
        });
        if held == region.len() {
            break;
        }
    }
    let (_, s1, a1, e1, m1) = pial_defects(pial, min_edge, min_angle);
    RegularizeReport {
        short_edges: (s0, s1),
        sharp_triangles: (a0, a1),
        min_edge: (e0, e1),
        min_angle: (m0, m1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;
    use surfoxide_core::volume::IDENTITY;

    /// Coquille sphérique : blanc pour r < r1, cortex pour r1 ≤ r < r2, voxels de `h` mm.
    fn shell(n: usize, h: f64, r1: f64, r2: f64) -> (Volume<bool>, Volume<bool>) {
        let mut aff = IDENTITY;
        let c = (n as f64 - 1.0) / 2.0 * h;
        for (a, row) in aff.iter_mut().take(3).enumerate() {
            row[a] = h;
            row[3] = -c;
        }
        let mut white = Volume::filled([n, n, n], false, aff);
        let mut cortex = Volume::filled([n, n, n], false, aff);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let p = white.voxel_to_world([i as f64, j as f64, k as f64]);
                    let r = vec3::norm(p);
                    white.set(i, j, k, r < r1);
                    cortex.set(i, j, k, r >= r1 && r < r2);
                }
            }
        }
        (white, cortex)
    }

    #[test]
    fn laplace_entre_spheres_concentriques() {
        let (r1, r2) = (5.0, 8.0);
        let (white, cortex) = shell(45, 0.4, r1, r2);
        let (u, iters) = solve_laplace(&white, &cortex, 1e-7, 5000);
        assert!(iters < 5000);
        // Solution exacte : u(r) = (1/r1 − 1/r) / (1/r1 − 1/r2) ; écart dû à la discrétisation des bords.
        let exact = |r: f64| (1.0 / r1 - 1.0 / r) / (1.0 / r1 - 1.0 / r2);
        let field = Field::new(u);
        for r in [5.8, 6.5, 7.2] {
            let got = field.value([r, 0.0, 0.0]);
            assert!((got - exact(r)).abs() < 0.08, "u({r}) = {got}, attendu {}", exact(r));
        }
    }

    #[test]
    fn lignes_de_courant_radiales_et_piale_valide() {
        let (white_vol, cortex) = shell(45, 0.4, 5.0, 8.0);
        let (u, _) = solve_laplace(&white_vol, &cortex, 1e-7, 5000);
        let field = Field::new(u);
        let white = icosphere(3, 5.0);
        let params = PialParams::default();
        // Ligne de courant radiale.
        let p = white.vertices()[7];
        let path = field.trace(p, vec3::normalize(p), &params);
        let end = *path.last().unwrap();
        let cos = vec3::dot(vec3::normalize(end), vec3::normalize(p));
        assert!(cos > 0.995, "ligne de courant non radiale (cos = {cos})");
        let pial = pial_from_white(&white, &field, &params).unwrap();
        let mean_r = pial.mesh.vertices().iter().map(|q| vec3::norm(*q)).sum::<f64>() / pial.mesh.n_vertices() as f64;
        assert!((mean_r - 7.9).abs() < 0.3, "rayon moyen de la piale {mean_r}");
        assert_eq!(pial.held, 0);
        let pair = surfoxide_check::check_pair(&white, &pial.mesh, 0.05);
        assert!(pair.valid, "{pair:?}");
        assert!(surfoxide_check::check_surface(&pial.mesh).valid);
    }

    /// Deux blocs de blanc séparés par une fente remplie de cortex (sillon enfoui) : la nappe médiane est
    /// détectée au milieu de la fente.
    #[test]
    fn nappe_mediane_d_un_sillon_enfoui() {
        let dims = [30, 12, 12];
        let mut white = Volume::filled(dims, false, IDENTITY);
        let mut cortex = Volume::filled(dims, false, IDENTITY);
        for k in 1..11 {
            for j in 1..11 {
                for i in 1..29 {
                    let wm = (2..=12).contains(&i) || (17..=27).contains(&i);
                    if wm && j < 8 {
                        white.set(i, j, k, true);
                    } else {
                        cortex.set(i, j, k, true);
                    }
                }
            }
        }
        let sk = sulcal_skeleton(&white, &cortex, 1.5);
        // Fente : i de 13 à 16 ; milieu entre 14 et 15.
        assert!(sk.get(14, 4, 5) || sk.get(15, 4, 5), "nappe médiane non détectée");
        assert!(!sk.get(13, 4, 5) && !sk.get(16, 4, 5), "nappe trop épaisse");
        assert!(!sk.get(6, 9, 5), "faux positif sur une couronne");
    }

    /// Sommets tassés sur une piale sphérique : la régularisation rétablit des arêtes et des angles
    /// corrects en restant sur la sphère, sans intersection ni rapprochement de la blanche.
    #[test]
    fn regularisation_d_une_piale_tassee() {
        let white = icosphere(3, 5.0);
        let mut pial = icosphere(3, 8.0);
        let nb = surfoxide_core::adjacency::vertex_neighbors(&pial);
        // Chaque sommet d'un échantillon glisse aux 9/10 vers un voisin, puis revient sur la sphère.
        for v in (0..pial.n_vertices()).step_by(40) {
            let w = nb[v][0] as usize;
            let p = vec3::lerp(pial.vertices()[v], pial.vertices()[w], 0.9);
            pial.vertices_mut()[v] = vec3::scale(vec3::normalize(p), 8.0);
        }
        assert!(surfoxide_check::check_surface(&pial).valid);
        let edge = surfoxide_core::adjacency::mean_edge_length(&pial);
        let params = RegularizeParams {
            min_edge: 0.25 * edge,
            min_angle: 10.0,
            min_distance: 0.05,
            min_clearance: 0.2 * edge,
            rings: 2,
            rounds: 50,
        };
        let r = regularize(&mut pial, &white, &params);
        assert!(r.short_edges.0 > 0 && r.short_edges.1 == 0, "{r:?}");
        assert!(r.sharp_triangles.1 < r.sharp_triangles.0, "{r:?}");
        assert!(surfoxide_check::check_surface(&pial).valid);
        // Le glissement tangentiel ne s'écarte de la sphère que d'une fraction de l'arête.
        for p in pial.vertices() {
            assert!((vec3::norm(*p) - 8.0).abs() < 0.1 * edge, "rayon {}", vec3::norm(*p));
        }
    }
}
