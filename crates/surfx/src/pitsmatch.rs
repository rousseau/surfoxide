//! `surfx pits-match` : appariement des puits sulcaux de deux séances d'un sujet par leur correspondance longitudinale
//! (plan d'intégration, I5 avec I4).
//!
//! Chaque puits de la séance k est porté sur la blanche de la séance k+1 par la correspondance de `surfx longitudinal`
//! (`_desc-corresp_white.surf.gii` : sommet i de la séance k → point de la blanche k+1) ; il est apparié au puits de la
//! séance k+1 qui en est le plus proche voisin réciproque, à moins de `--max-mm`. Les puits de k+1 sans partenaire sont
//! « apparus », ceux de k sans partenaire « disparus » (fusion ou erreur de correspondance).

use std::path::PathBuf;

use crate::register::{read_surface, write_json};

#[derive(clap::Args)]
pub struct PitsMatchArgs {
    /// Puits de la séance k (`surfx pits`, `_pits.json`)
    #[arg(long)]
    pub from_pits: PathBuf,
    /// Puits de la séance k+1 (`_pits.json`)
    #[arg(long)]
    pub to_pits: PathBuf,
    /// Correspondance k → k+1 (`surfx longitudinal`, `_desc-corresp_white.surf.gii`)
    #[arg(long)]
    pub corresp: PathBuf,
    /// Distance maximale d'appariement (mm, sur la blanche k+1)
    #[arg(long, default_value_t = 5.0)]
    pub max_mm: f64,
    /// Distance maximale en fraction de la longueur caractéristique L de la séance k+1, à la place de `--max-mm`
    /// (5 mm est trop large avant 26 SA : le hasard seul y apparie 60 % des puits)
    #[arg(long)]
    pub max_l: Option<f64>,
    /// Bilan JSON écrit
    #[arg(long, short)]
    pub out: PathBuf,
}

type PitList = Vec<(usize, [f64; 3], f64)>;

fn pits(path: &PathBuf) -> Result<(PitList, f64), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let length = v["characteristic_length_mm"].as_f64().unwrap_or(f64::NAN);
    let list = v["pits"]
        .as_array()
        .ok_or_else(|| format!("{} : pas de liste « pits »", path.display()))?;
    list.iter()
        .map(|p| {
            let vertex = p["vertex"].as_u64().ok_or("puits sans sommet")? as usize;
            let pos = p["position"].as_array().ok_or("puits sans position")?;
            let pos = [0, 1, 2].map(|k| pos.get(k).and_then(|x| x.as_f64()).unwrap_or(f64::NAN));
            let depth = p["depth_slam"].as_f64().unwrap_or(f64::NAN);
            Ok((vertex, pos, depth))
        })
        .collect::<Result<PitList, String>>()
        .map(|l| (l, length))
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Plus proches voisins réciproques à moins de `limit` : paires (i, j, distance).
pub(crate) fn reciprocal(a: &[[f64; 3]], b: &[[f64; 3]], limit: f64) -> Vec<(usize, usize, f64)> {
    let nearest = |p: [f64; 3], set: &[[f64; 3]]| {
        set.iter()
            .enumerate()
            .map(|(k, q)| (k, dist(p, *q)))
            .min_by(|x, y| x.1.total_cmp(&y.1))
    };
    let mut out = Vec::new();
    for (i, &p) in a.iter().enumerate() {
        if let Some((j, d)) = nearest(p, b) {
            if d <= limit && nearest(b[j], a).map(|x| x.0) == Some(i) {
                out.push((i, j, d));
            }
        }
    }
    out
}

pub fn run(args: &PitsMatchArgs) -> Result<(), String> {
    let ((from, _), (to, length_to)) = (pits(&args.from_pits)?, pits(&args.to_pits)?);
    let max_mm = match args.max_l {
        Some(f) if length_to.is_finite() => f * length_to,
        Some(_) => return Err(format!("{} : longueur caractéristique absente", args.to_pits.display())),
        None => args.max_mm,
    };
    let (corresp, _) = read_surface(&args.corresp)?;
    let carried: Vec<[f64; 3]> = from
        .iter()
        .map(|&(v, _, _)| {
            corresp
                .vertices()
                .get(v)
                .copied()
                .ok_or(format!("sommet {v} hors de la correspondance"))
        })
        .collect::<Result<_, _>>()?;
    let targets: Vec<[f64; 3]> = to.iter().map(|p| p.1).collect();
    let pairs = reciprocal(&carried, &targets, max_mm);
    let mut d: Vec<f64> = pairs.iter().map(|p| p.2).collect();
    d.sort_by(f64::total_cmp);
    let median = if d.is_empty() { f64::NAN } else { d[d.len() / 2] };
    let matched_to: std::collections::HashSet<usize> = pairs.iter().map(|p| p.1).collect();
    let matched_from: std::collections::HashSet<usize> = pairs.iter().map(|p| p.0).collect();
    let value = serde_json::json!({
        "n_from": from.len(),
        "n_to": to.len(),
        "matched": pairs.len(),
        "max_mm": max_mm,
        "distance_median_mm": median,
        "pairs": pairs.iter().map(|&(i, j, dd)| serde_json::json!({
            "from_vertex": from[i].0, "to_vertex": to[j].0, "distance_mm": dd,
            "from_depth": from[i].2, "to_depth": to[j].2,
        })).collect::<Vec<_>>(),
        "disappeared": (0..from.len()).filter(|i| !matched_from.contains(i)).map(|i| from[i].0).collect::<Vec<_>>(),
        "appeared": (0..to.len()).filter(|j| !matched_to.contains(j)).map(|j| to[j].0).collect::<Vec<_>>(),
    });
    write_json(&args.out, &value)?;
    println!(
        "{} puits sur {} (séance k) et {} (séance k+1) appariés, distance médiane {median:.2} mm ; écrit : {}",
        pairs.len(),
        from.len(),
        to.len(),
        args.out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voisins_reciproques_seulement() {
        let a = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.5, 0.0, 0.0]];
        let b = [[0.5, 0.0, 0.0], [10.2, 0.0, 0.0], [30.0, 0.0, 0.0]];
        let p = reciprocal(&a, &b, 5.0);
        // 0 ↔ 0 ; 10,2 est plus proche de 10,0 que de 10,5 : un seul des deux est apparié ; 30 trop loin.
        assert_eq!(p.len(), 2);
        assert!(p.iter().any(|x| x.0 == 0 && x.1 == 0));
        assert!(p.iter().any(|x| x.0 == 1 && x.1 == 1));
    }
}
