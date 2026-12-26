//! Régions d'une surface tirées d'une segmentation volumique : chaque sommet prend le label le plus fréquent parmi
//! les voxels traversés en avançant le long de sa normale extérieure (de la blanche vers le cortex), restreint aux labels
//! acceptés (par exemple les lobes corticaux d'un hémisphère dans multi-BOUNTI-43). Les sommets qui n'en rencontrent
//! aucun prennent la région du sommet étiqueté le plus proche le long de la surface ; un filtre majoritaire retire les
//! îlots d'un ou deux sommets, puis toute composante d'une région détachée de sa plus grande rejoint la région qui
//! l'entoure. Les sommets exclus (paroi médiale) restent à 0.

use std::collections::{HashMap, VecDeque};

use surfoxide_core::adjacency::vertex_normals;
use surfoxide_core::mesh::TriMesh;
use surfoxide_core::volume::Volume;

/// Réglages de la projection.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionParams {
    /// Profondeurs d'échantillonnage le long de la normale (mm, positives vers l'extérieur de la blanche).
    pub depths: Vec<f64>,
    /// Passes du filtre majoritaire (chaque sommet prend le label le plus fréquent de son premier anneau, lui compris).
    pub smoothing: usize,
}

impl Default for RegionParams {
    fn default() -> Self {
        Self {
            depths: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
            smoothing: 2,
        }
    }
}

/// Bilan de la projection.
#[derive(Debug, Clone, PartialEq)]
pub struct Regions {
    /// Label par sommet (0 : exclu).
    pub labels: Vec<i32>,
    /// Sommets étiquetés directement par la segmentation, les autres l'ayant été par voisinage.
    pub direct: usize,
    /// Sommets des îlots (composantes d'une région détachées de sa plus grande) rendus à la région voisine.
    pub islands: usize,
}

/// Régions de `mesh` (blanche, normales vers l'extérieur) d'après `seg` : seuls les labels pour lesquels `accept`
/// est vrai comptent ; `keep` (masque du cortex) exclut des sommets.
pub fn project_labels(
    mesh: &TriMesh,
    seg: &Volume<i32>,
    accept: impl Fn(i32) -> bool,
    keep: Option<&[bool]>,
    params: &RegionParams,
) -> Regions {
    let n = mesh.n_vertices();
    let kept = |i: usize| keep.is_none_or(|k| k[i]);
    let normals = vertex_normals(mesh);
    let dims = seg.dims();
    let sample = |p: [f64; 3]| -> Option<i32> {
        let v = seg.world_to_voxel(p)?;
        let ijk: Vec<i64> = v.iter().map(|c| c.round() as i64).collect();
        if (0..3).any(|a| ijk[a] < 0 || ijk[a] >= dims[a] as i64) {
            return None;
        }
        Some(seg.get(ijk[0] as usize, ijk[1] as usize, ijk[2] as usize))
    };
    let mut labels = vec![0i32; n];
    let mut direct = 0;
    for (i, (&p, nrm)) in mesh.vertices().iter().zip(&normals).enumerate() {
        if !kept(i) {
            continue;
        }
        let mut votes: HashMap<i32, usize> = HashMap::new();
        for &d in &params.depths {
            let q = [p[0] + d * nrm[0], p[1] + d * nrm[1], p[2] + d * nrm[2]];
            if let Some(l) = sample(q).filter(|&l| accept(l)) {
                *votes.entry(l).or_default() += 1;
            }
        }
        if let Some(l) = mode(&votes) {
            labels[i] = l;
            direct += 1;
        }
    }
    // Sommets gardés sans label : celui du sommet étiqueté le plus proche, en nombre d'arêtes (parcours en largeur).
    let nb = crate::pits::neighbours(mesh);
    let mut file: VecDeque<usize> = (0..n).filter(|&i| labels[i] != 0).collect();
    while let Some(i) = file.pop_front() {
        for &(j, _) in &nb[i] {
            if kept(j) && labels[j] == 0 {
                labels[j] = labels[i];
                file.push_back(j);
            }
        }
    }
    for _ in 0..params.smoothing {
        let before = labels.clone();
        for i in (0..n).filter(|&i| kept(i) && before[i] != 0) {
            let mut votes: HashMap<i32, usize> = HashMap::new();
            *votes.entry(before[i]).or_default() += 1;
            for &(j, _) in &nb[i] {
                if before[j] != 0 {
                    *votes.entry(before[j]).or_default() += 1;
                }
            }
            // Ne change que si une autre région l'emporte strictement.
            let own = votes[&before[i]];
            if let Some(l) = mode(&votes).filter(|l| votes[l] > own) {
                labels[i] = l;
            }
        }
    }
    // Îlots : toute composante connexe d'une région autre que sa plus grande est rendue au voisinage.
    let mut comp = vec![usize::MAX; n];
    let mut sizes: Vec<(i32, usize)> = Vec::new();
    for s in 0..n {
        if labels[s] == 0 || comp[s] != usize::MAX {
            continue;
        }
        let c = sizes.len();
        let mut size = 0;
        let mut stack = vec![s];
        comp[s] = c;
        while let Some(i) = stack.pop() {
            size += 1;
            for &(j, _) in &nb[i] {
                if comp[j] == usize::MAX && labels[j] == labels[s] {
                    comp[j] = c;
                    stack.push(j);
                }
            }
        }
        sizes.push((labels[s], size));
    }
    let mut largest: HashMap<i32, usize> = HashMap::new();
    for (c, &(l, size)) in sizes.iter().enumerate() {
        let e = largest.entry(l).or_insert(c);
        if size > sizes[*e].1 {
            *e = c;
        }
    }
    let island: Vec<bool> = (0..n)
        .map(|i| labels[i] != 0 && largest[&labels[i]] != comp[i])
        .collect();
    let islands = island.iter().filter(|&&b| b).count();
    if islands > 0 {
        let mut file: VecDeque<usize> = (0..n).filter(|&i| labels[i] != 0 && !island[i]).collect();
        let mut done: Vec<bool> = (0..n).map(|i| labels[i] != 0 && !island[i]).collect();
        while let Some(i) = file.pop_front() {
            for &(j, _) in &nb[i] {
                if island[j] && !done[j] {
                    labels[j] = labels[i];
                    done[j] = true;
                    file.push_back(j);
                }
            }
        }
    }
    Regions {
        labels,
        direct,
        islands,
    }
}

/// Label le plus fréquent ; à égalité, le plus petit (résultat indépendant de l'ordre de la table).
fn mode(votes: &HashMap<i32, usize>) -> Option<i32> {
    votes
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(&l, _)| l)
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    /// Sphère de rayon 20 mm dans un volume de 1 mm : coquille corticale (rayon 20 à 23) en deux labels selon le
    /// signe de x, 10 et 12, et un label refusé, 99, sur une calotte z > 15.
    fn scene() -> (TriMesh, Volume<i32>) {
        let s = icosphere(4, 20.0);
        let mut affine = surfoxide_core::volume::IDENTITY;
        for row in affine.iter_mut().take(3) {
            row[3] = -32.0;
        }
        let mut seg = Volume::filled([64, 64, 64], 0, affine);
        for k in 0..64 {
            for j in 0..64 {
                for i in 0..64 {
                    let p = [i as f64 - 32.0, j as f64 - 32.0, k as f64 - 32.0];
                    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                    if (19.5..23.0).contains(&r) {
                        let l = if p[2] > 15.0 {
                            99
                        } else if p[0] < 0.0 {
                            10
                        } else {
                            12
                        };
                        seg.set(i, j, k, l);
                    }
                }
            }
        }
        (s, seg)
    }

    #[test]
    fn deux_lobes_projetes_et_calotte_refusee_comblee() {
        let (s, seg) = scene();
        let r = project_labels(&s, &seg, |l| l == 10 || l == 12, None, &RegionParams::default());
        let v = s.vertices();
        let mut faux = 0;
        for (p, &l) in v.iter().zip(&r.labels) {
            assert!(l == 10 || l == 12, "label {l}");
            if p[0].abs() > 2.0 && (l == 10) != (p[0] < 0.0) {
                faux += 1;
            }
        }
        assert_eq!(faux, 0);
        // La calotte z > 15 (label refusé) est comblée par voisinage : moins de sommets directs que de sommets.
        assert!(r.direct < v.len());
        assert!(r.direct > v.len() / 2);
    }

    #[test]
    fn une_composante_par_region() {
        // Une tache de label 12 dans la moitié 10 (x < -10, |y|, |z| < 4) : îlot rendu à 10.
        let (s, mut seg) = scene();
        for k in 0..64 {
            for j in 0..64 {
                for i in 0..64 {
                    let p = [i as f64 - 32.0, j as f64 - 32.0, k as f64 - 32.0];
                    if p[0] < -10.0 && p[1].abs() < 4.0 && p[2].abs() < 4.0 && seg.get(i, j, k) == 10 {
                        seg.set(i, j, k, 12);
                    }
                }
            }
        }
        let r = project_labels(&s, &seg, |l| l == 10 || l == 12, None, &RegionParams::default());
        assert!(r.islands > 0);
        for (p, &l) in s.vertices().iter().zip(&r.labels) {
            if p[0] < -2.0 {
                assert_eq!(l, 10);
            }
        }
    }

    #[test]
    fn sommets_exclus_a_zero() {
        let (s, seg) = scene();
        let keep: Vec<bool> = s.vertices().iter().map(|p| p[1] > -10.0).collect();
        let r = project_labels(&s, &seg, |l| l == 10 || l == 12, Some(&keep), &RegionParams::default());
        for (&k, &l) in keep.iter().zip(&r.labels) {
            assert_eq!(l == 0, !k);
        }
    }
}
