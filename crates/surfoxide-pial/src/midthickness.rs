//! Surface médiane (« midthickness ») : milieu sommet à sommet de la surface blanche et de la piale.
//!
//! La piale part de la surface blanche et garde sa connectivité (voir le module racine) : les deux surfaces ont la
//! même triangulation, et la surface médiane est leur moyenne, comme dans les pipelines du dHCP et de FreeSurfer.
//! Elle sert d'entrée aux outils externes (recalage sphérique par newMSM, Workbench) ; elle repasse par le contrôle
//! du contrat, mesuré dans le rapport sans conditionner l'écriture (`surfx run --midthickness`) : dans les sillons,
//! le milieu sommet à sommet croise souvent la piale.

use surfoxide_core::TriMesh;

/// Surface médiane de `white` et `pial`, qui doivent avoir la même triangulation (mêmes faces, même nombre de
/// sommets).
pub fn midthickness(white: &TriMesh, pial: &TriMesh) -> Result<TriMesh, String> {
    if white.n_vertices() != pial.n_vertices() {
        return Err(format!(
            "surface médiane : nombres de sommets différents (blanche {}, piale {})",
            white.n_vertices(),
            pial.n_vertices()
        ));
    }
    if white.faces() != pial.faces() {
        return Err("surface médiane : la blanche et la piale n'ont pas la même triangulation".into());
    }
    let vertices = white
        .vertices()
        .iter()
        .zip(pial.vertices())
        .map(|(w, p)| [0.5 * (w[0] + p[0]), 0.5 * (w[1] + p[1]), 0.5 * (w[2] + p[2])])
        .collect();
    TriMesh::new(vertices, white.faces().to_vec()).map_err(|e| format!("surface médiane : {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use surfoxide_core::shapes::icosphere;

    fn scaled(mesh: &TriMesh, s: f64) -> TriMesh {
        let v = mesh.vertices().iter().map(|p| [s * p[0], s * p[1], s * p[2]]).collect();
        TriMesh::new(v, mesh.faces().to_vec()).unwrap()
    }

    #[test]
    fn mediane_de_deux_spheres_concentriques() {
        let white = icosphere(3, 1.0);
        let pial = scaled(&white, 2.0);
        let mid = midthickness(&white, &pial).unwrap();
        assert_eq!(mid.faces(), white.faces());
        for (m, w) in mid.vertices().iter().zip(white.vertices()) {
            for k in 0..3 {
                assert!((m[k] - 1.5 * w[k]).abs() < 1e-12);
            }
        }
        // Imbriquée et conforme : blanche dans la médiane, médiane dans la piale.
        assert!(surfoxide_check::check_surface(&mid).valid);
        assert!(surfoxide_check::check_pair(&white, &mid, 0.01).valid);
        assert!(surfoxide_check::check_pair(&mid, &pial, 0.01).valid);
    }

    #[test]
    fn triangulations_differentes_refusees() {
        let white = icosphere(2, 1.0);
        let other = icosphere(3, 1.0);
        assert!(midthickness(&white, &other).is_err());
        let (v, mut f) = white.clone().into_parts();
        f.swap(0, 1);
        let shuffled = TriMesh::new(v, f).unwrap();
        assert!(midthickness(&white, &shuffled).is_err());
    }
}
