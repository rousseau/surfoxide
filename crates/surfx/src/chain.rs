//! Suite de `surfx run` (plan d'intégration, I6) : après les surfaces, sphère (I2), recalage sur l'atlas fœtal dHCP
//! (I3), puits sulcaux et régions (I5) de chaque hémisphère, en une seule commande, avec les noms de la table des sorties
//! (`surfoxide_io::sorties`). Chaque étape lit les fichiers que la précédente vient d'écrire ; l'échec d'une étape
//! (sphère retournée, newMSM absent ou en erreur) est signalé, n'arrête pas l'autre hémisphère, et rend la commande
//! en échec.

use std::path::{Path, PathBuf};

use surfoxide_core::Hemisphere;
use surfoxide_io::sorties::suffixe;
use surfoxide_mask::LabelTable;

use crate::register::{self, NewMsmArgs, RegisterArgs};

#[derive(clap::Args, Clone, Debug, Default)]
pub struct ChainArgs {
    /// Écrire aussi la sphère conforme relaxée de chaque blanche (`_sphere.surf.gii`, rayon 100 mm)
    #[arg(long)]
    pub sphere: bool,
    /// Recaler la sphère sur l'atlas fœtal dHCP par newMSM (profondeur sulcale seule) ; implique --sphere, demande
    /// --ga et l'atlas (`OXIDE_DHCP_ATLAS`)
    #[arg(long, requires = "ga")]
    pub register: bool,
    /// Âge gestationnel (semaines d'aménorrhée) : la semaine de l'atlas en est l'arrondi, ramené entre 21 et 36
    #[arg(long)]
    pub ga: Option<f64>,
    /// Dossier de l'atlas fœtal dHCP de surfaces (pour --register)
    #[arg(long, env = "OXIDE_DHCP_ATLAS")]
    pub atlas_dir: Option<PathBuf>,
    /// Exécutable de newMSM (pour --register)
    #[arg(long, env = "SURFX_NEWMSM", default_value = "newmsm")]
    pub newmsm: PathBuf,
    /// Fils de calcul de newMSM
    #[arg(long, default_value_t = 1)]
    pub msm_threads: usize,
    /// Puits sulcaux et bassins de chaque blanche (Auzias et al. 2015 ; réglages fœtaux, paroi médiale exclue)
    #[arg(long)]
    pub pits: bool,
    /// Régions corticales de chaque blanche : les six lobes de multi-BOUNTI-43 de l'hémisphère (paroi médiale
    /// exclue) ; segmentation de `surfx run` si elle est en multibounti43, sinon celle de --regions-seg
    #[arg(long)]
    pub regions: bool,
    /// Segmentation multi-BOUNTI-43 de la séance, dans le repère des surfaces (pour --regions quand `surfx run`
    /// part d'une BOUNTI-19)
    #[arg(long, requires = "regions")]
    pub regions_seg: Option<PathBuf>,
}

impl ChainArgs {
    pub fn any(&self) -> bool {
        self.sphere || self.register || self.pits || self.regions
    }

    /// Segmentation lue par `--regions` : `--regions-seg`, sinon celle de `surfx run` (`seg`, table `labels`) si
    /// elle est en multibounti43.
    pub fn regions_seg(&self, seg: &Path, labels: &LabelTable) -> Result<PathBuf, String> {
        match &self.regions_seg {
            Some(p) => Ok(p.clone()),
            None if labels.name == LabelTable::multibounti43().name => Ok(seg.to_path_buf()),
            None => Err(format!(
                "--regions : la segmentation est en {} (sans lobes) : donner --regions-seg (multi-BOUNTI-43)",
                labels.name
            )),
        }
    }

    /// Vérifie, avant tout calcul, ce dont `--regions` et `--register` auront besoin : segmentation à lobes, dossier
    /// de l'atlas et exécutable de newMSM.
    pub fn check(&self, seg: &Path, labels: &LabelTable) -> Result<(), String> {
        if self.regions {
            let p = self.regions_seg(seg, labels)?;
            if !p.is_file() {
                return Err(format!("--regions : segmentation introuvable : {}", p.display()));
            }
        }
        if !self.register {
            return Ok(());
        }
        let atlas = self
            .atlas_dir
            .as_ref()
            .ok_or("--register : dossier de l'atlas absent (--atlas-dir ou OXIDE_DHCP_ATLAS)")?;
        if !atlas.is_dir() {
            return Err(format!(
                "--register : dossier de l'atlas introuvable : {}",
                atlas.display()
            ));
        }
        if find_executable(&self.newmsm).is_none() {
            return Err(format!(
                "--register : newMSM introuvable ({} ; --newmsm ou SURFX_NEWMSM)",
                self.newmsm.display()
            ));
        }
        Ok(())
    }
}

/// Chemin de l'exécutable `exe` : tel quel s'il contient un séparateur, sinon cherché dans le PATH.
fn find_executable(exe: &Path) -> Option<PathBuf> {
    if exe.components().count() > 1 {
        return exe.is_file().then(|| exe.to_path_buf());
    }
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|d| d.join(exe))
        .find(|p| p.is_file())
}

/// Semaine de l'atlas pour l'âge gestationnel `ga` : arrondi, ramené entre 21 et 36.
pub fn atlas_week(ga: f64) -> u32 {
    (ga.round() as i64).clamp(21, 36) as u32
}

/// Étapes demandées pour chaque hémisphère de `hemis`, sur les sorties de préfixe `out`. Rend `true` si toutes ont
/// abouti.
pub fn run(
    out: &Path,
    hemis: &[Hemisphere],
    args: &ChainArgs,
    seg: &Path,
    labels: &LabelTable,
) -> Result<bool, String> {
    let mut ok = true;
    for &hemi in hemis {
        let h = hemi.bids();
        let path = |id: &str| PathBuf::from(format!("{}{}", out.display(), suffixe(id, h)));
        let prefix = PathBuf::from(format!("{}_hemi-{h}", out.display()));
        let white = path("white");
        if !white.exists() {
            println!("hémisphère {hemi} : pas de blanche écrite, suite de la chaîne sautée");
            ok = false;
            continue;
        }
        if args.sphere || args.register {
            let (mesh, _) = register::read_surface(&white)?;
            let (sphere, report, _) = surfoxide_sphere::relaxed_sphere(
                &mesh,
                &surfoxide_sphere::SphereParams::default(),
                &surfoxide_sphere::RelaxParams::default(),
            )?;
            if report.flipped > 0 {
                println!(
                    "hémisphère {hemi}, sphère : {} triangles retournés, non écrite",
                    report.flipped
                );
                ok = false;
            } else {
                let p = path("sphere");
                surfoxide_io::gifti::write_surface(&p, &sphere, &register::sphere_meta(hemi == Hemisphere::Left))
                    .map_err(|e| format!("{}: {e}", p.display()))?;
                println!("hémisphère {hemi}, sphère : écrite ({})", p.display());
                if args.register {
                    let ra = RegisterArgs {
                        sphere: p,
                        surface: white.clone(),
                        sulc: path("sulc"),
                        curv: None,
                        atlas: atlas_week(args.ga.expect("exigé par clap")),
                        hemi: Some(h.to_string()),
                        out: prefix.clone(),
                        msm: NewMsmArgs {
                            atlas_dir: args
                                .atlas_dir
                                .clone()
                                .ok_or("--register : dossier de l'atlas absent (--atlas-dir ou OXIDE_DHCP_ATLAS)")?,
                            newmsm: args.newmsm.clone(),
                            threads: args.msm_threads,
                            conf_sulc: None,
                            conf_curv: None,
                            with_curv: false,
                            keep: false,
                        },
                    };
                    if let Err(e) = register::run(&ra) {
                        println!("hémisphère {hemi}, recalage : erreur : {e}");
                        ok = false;
                    }
                }
            }
        }
        if args.pits {
            let defaults = surfoxide_metrics::PitParams::default();
            // Paroi médiale exclue : masque du cortex écrit par `surfx run`.
            let cortex = path("cortex");
            let pa = crate::pits::PitsArgs {
                surface: white.clone(),
                depth: None,
                ridge: defaults.ridge,
                area: defaults.area,
                distance: defaults.distance,
                adult: false,
                mask: cortex.exists().then_some(cortex),
                out: prefix.clone(),
            };
            if let Err(e) = crate::pits::run(&pa) {
                println!("hémisphère {hemi}, puits : erreur : {e}");
                ok = false;
            }
        }
        if args.regions {
            let cortex = path("cortex");
            let ra = crate::regions::RegionsArgs {
                surface: white.clone(),
                seg: args.regions_seg(seg, labels)?,
                labels: LabelTable::multibounti43(),
                hemi: Some(hemi),
                mask: cortex.exists().then_some(cortex),
                out: prefix.clone(),
            };
            if let Err(e) = crate::regions::run(&ra) {
                println!("hémisphère {hemi}, régions : erreur : {e}");
                ok = false;
            }
        }
    }
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semaine_de_l_atlas() {
        assert_eq!(atlas_week(18.0), 21);
        assert_eq!(atlas_week(28.4), 28);
        assert_eq!(atlas_week(28.6), 29);
        assert_eq!(atlas_week(39.0), 36);
    }

    #[test]
    fn noms_des_sorties_de_la_chaine() {
        // Les préfixes passés aux commandes (`<out>_hemi-L`) donnent les noms de la table des sorties.
        let out = "x";
        for (id, written) in [
            ("sphere_reg", "x_hemi-L_sphere.reg.surf.gii"),
            ("register", "x_hemi-L_register.json"),
            ("atlas_fields", "x_hemi-L_desc-atlas.shape.gii"),
            ("pits", "x_hemi-L_pits.shape.gii"),
            ("pits_json", "x_hemi-L_pits.json"),
            ("regions", "x_hemi-L_desc-multibounti43_regions.shape.gii"),
            ("regions_json", "x_hemi-L_desc-multibounti43_regions.json"),
            ("sphere", "x_hemi-L_sphere.surf.gii"),
        ] {
            assert_eq!(format!("{out}{}", suffixe(id, "L")), written, "sortie {id}");
        }
        assert_eq!(
            format!("{out}{}", suffixe("atlas_space", "L").replace("{week}", "28")),
            "x_hemi-L_space-dhcpweek28.shape.gii"
        );
    }

    #[test]
    fn recalage_verifie_avant_les_calculs() {
        use clap::Parser;
        #[derive(Parser)]
        struct T {
            #[command(flatten)]
            c: ChainArgs,
        }
        let seg = Path::new("/nulle/seg.nii.gz");
        let b19 = LabelTable::bounti19();
        let t = T::parse_from(["t", "--register", "--ga", "28", "--atlas-dir", "/nulle/part"]);
        assert!(t.c.check(seg, &b19).unwrap_err().contains("atlas"));
        let dir = std::env::temp_dir();
        let d = dir.to_str().unwrap();
        let t = T::parse_from([
            "t",
            "--register",
            "--ga",
            "28",
            "--atlas-dir",
            d,
            "--newmsm",
            "/nulle/newmsm",
        ]);
        assert!(t.c.check(seg, &b19).unwrap_err().contains("newMSM"));
        let t = T::parse_from(["t", "--register", "--ga", "28", "--atlas-dir", d, "--newmsm", "sh"]);
        assert!(t.c.check(seg, &b19).is_ok());
        let t = T::parse_from(["t", "--pits"]);
        assert!(t.c.check(seg, &b19).is_ok());
        // --regions : une BOUNTI-19 n'a pas de lobes ; la multi-BOUNTI-43 de `surfx run` ou --regions-seg doit exister.
        let t = T::parse_from(["t", "--regions"]);
        assert!(t.c.check(seg, &b19).unwrap_err().contains("--regions-seg"));
        assert!(t
            .c
            .check(seg, &LabelTable::multibounti43())
            .unwrap_err()
            .contains("introuvable"));
        let here = std::env::current_exe().unwrap();
        assert!(t.c.check(&here, &LabelTable::multibounti43()).is_ok());
        let h = here.to_str().unwrap();
        let t = T::parse_from(["t", "--regions", "--regions-seg", h]);
        assert!(t.c.check(seg, &b19).is_ok());
    }
}
