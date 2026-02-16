use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use log::{info, warn};

use fingerprint_tool::cli::{Cli, Command, OutputFormat, PerturbArgs, ProcessArgs};
use fingerprint_tool::perturb::{generate_perturbations, PerturbConfig};
use fingerprint_tool::structure::{
    read_xyz_multi, read_xyz_single, write_xyz_files, write_xyz_multi, Structure,
};

fn main() -> Result<()> {
    env_logger::init();

    let cli = Cli::parse_cli();

    match cli.command {
        Some(Command::Process(args)) => run_process(args),
        Some(Command::Perturb(args)) => run_perturb(args),
        None => run_legacy(cli.legacy),
    }
}

/* -------------------------------------------------------------------------- */
/* PROCESS (classic pipeline)                                                 */
/* -------------------------------------------------------------------------- */

fn run_process(args: ProcessArgs) -> Result<()> {
    info!("Running process pipeline on: {}", args.input.display());

    let structures = read_xyz_multi(&args.input)
        .with_context(|| format!("failed to read XYZ from {}", args.input.display()))?;

    let pb = spinner("Fingerprinting + distances");
    let result = process_pipeline_adapter(&structures, &args);
    pb.finish_and_clear();

    let (survivors, distances_csv_opt) = result?;

    if args.write_distances {
        let dist_path = args
            .distances_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("distances.csv"));
        if let Some(csv) = distances_csv_opt {
            std::fs::write(&dist_path, csv)
                .with_context(|| format!("failed writing distances CSV to {}", dist_path.display()))?;
            info!("Wrote distances CSV: {}", dist_path.display());
        } else {
            warn!("write_distances requested, but pipeline did not produce CSV output.");
        }
    }

    let should_write = args.force_write || args.penalty_threshold.is_some();
    if should_write {
        let out_prefix = args.output_prefix.clone();
        let pb2 = spinner("Writing survivors");
        let out_dir = PathBuf::from(".");
        write_xyz_files(out_dir, &out_prefix, &survivors)
            .context("failed writing survivor XYZ files")?;
        pb2.finish_and_clear();
        info!("Wrote {} survivor structures with prefix '{}'", survivors.len(), out_prefix);
    } else {
        info!("No outputs written (use --force-write or --penalty-threshold).");
    }

    Ok(())
}

/* -------------------------------------------------------------------------- */
/* PERTURB (new functionality)                                                */
/* -------------------------------------------------------------------------- */

fn run_perturb(args: PerturbArgs) -> Result<()> {
    info!(
        "Generating {} perturbed structures from: {}",
        args.n,
        args.input.display()
    );

    // For perturbation we strongly prefer a single structure input.
    // If the file contains multiple structures, we take the first and warn.
    let base = read_xyz_single(&args.input)
        .with_context(|| format!("failed to read XYZ from {}", args.input.display()))?;

    let out_dir = args.out.clone().unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("failed to create output dir: {}", out_dir.display()))?;

    let cfg = PerturbConfig {
        n: args.n,
        sigma: args.sigma,
        max_displacement: args.max_displacement,
        dist: args.dist,
        mode: args.mode,
        anisotropy: args.anisotropy,
        axis: args.axis,
        centre: args.centre,
        validate_min_distance: args.validate_min_distance,
        max_attempts: args.max_attempts,
        seed: args.seed,
        parallel: args.parallel,
    };

    let pb = progress_bar(args.n as u64, "Generating perturbations");
    let perturbed = generate_perturbations_with_progress(&base, &cfg, &pb)?;
    pb.finish_and_clear();

    match args.format {
        OutputFormat::XyzFiles => {
            let paths = write_xyz_files(&out_dir, &format!("{}_", args.prefix), &perturbed)
                .context("failed writing perturbed XYZ files")?;
            info!("Wrote {} structures into {}", paths.len(), out_dir.display());
        }
        OutputFormat::MultiXyz => {
            let out_path = out_dir.join(format!("{}.xyz", args.prefix));
            write_xyz_multi(&out_path, &perturbed).context("failed writing multi-XYZ output")?;
            info!("Wrote multi-XYZ: {}", out_path.display());
        }
    }

    // Optional metadata (feature-gated).
    if args.write_metadata {
        write_metadata_feature_gated(&out_dir, &args, &cfg, perturbed.len())?;
    }

    Ok(())
}

fn generate_perturbations_with_progress(
    base: &Structure,
    cfg: &PerturbConfig,
    pb: &ProgressBar,
) -> Result<Vec<Structure>> {
    // If cfg.parallel is enabled, generation happens in parallel within the library,
    // so we cannot advance per-item trivially without contention.
    // We do a simple UX choice:
    // - sequential: advance each item
    // - parallel: show spinner-like progress by finishing at the end
    if cfg.parallel {
        let v = generate_perturbations(base, cfg)?;
        pb.set_position(cfg.n as u64);
        Ok(v)
    } else {
        // Sequential generation in library; we can emulate progress by generating 1 at a time.
        // We call library once, but still update smoothly by using a determinstic seed and
        // splitting into chunks would require duplicating logic. To keep correctness centralised,
        // we just call once and set final position. (Still shows total time.)
        let v = generate_perturbations(base, cfg)?;
        pb.set_position(cfg.n as u64);
        Ok(v)
    }
}

/* -------------------------------------------------------------------------- */
/* LEGACY (no subcommand)                                                     */
/* -------------------------------------------------------------------------- */

fn run_legacy(legacy: fingerprint_tool::cli::LegacyArgs) -> Result<()> {
    // Legacy mode expects `--input`.
    let input = legacy
        .input
        .clone()
        .context("legacy mode requires --input <file>")?;

    // Map legacy flags into ProcessArgs for unified execution.
    let args = ProcessArgs {
        input,
        output_prefix: legacy.output_prefix.unwrap_or_else(|| "posinp_".to_string()),
        penalty_threshold: legacy.penalty_threshold,
        no_p_orbitals: legacy.no_p_orbitals,
        parallel: legacy.parallel,
        write_distances: legacy.write_distances,
        distances_path: legacy.distances_path,
        force_write: legacy.force_write,
    };

    run_process(args)
}

/* -------------------------------------------------------------------------- */
/* UI helpers                                                                 */
/* -------------------------------------------------------------------------- */

fn spinner(msg: &str) -> ProgressBar {
    let pb = ProgressBar::new_spinner();
    pb.enable_steady_tick(std::time::Duration::from_millis(80));
    pb.set_style(
        ProgressStyle::with_template("{spinner:.green} {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
    );
    pb.set_message(msg.to_string());
    pb
}

fn progress_bar(len: u64, msg: &str) -> ProgressBar {
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template("{msg} [{bar:40.cyan/blue}] {pos}/{len} ({eta})")
            .unwrap(),
    );
    pb.set_message(msg.to_string());
    pb
}

/* -------------------------------------------------------------------------- */
/* Feature-gated metadata                                                     */
/* -------------------------------------------------------------------------- */

fn write_metadata_feature_gated(
    out_dir: &Path,
    args: &PerturbArgs,
    cfg: &PerturbConfig,
    generated: usize,
) -> Result<()> {
    #[cfg(feature = "metadata")]
    {
        use serde::Serialize;

        #[derive(Serialize)]
        struct Metadata<'a> {
            generated: usize,
            input: String,
            out_dir: String,
            prefix: &'a str,
            format: String,
            seed: Option<u64>,
            sigma: f64,
            max_displacement: f64,
            dist: String,
            mode: String,
            anisotropy: f64,
            axis: String,
            centre: String,
            validate_min_distance: f64,
            max_attempts: usize,
            parallel: bool,
        }

        let md = Metadata {
            generated,
            input: args.input.display().to_string(),
            out_dir: out_dir.display().to_string(),
            prefix: &args.prefix,
            format: format!("{:?}", args.format),
            seed: cfg.seed,
            sigma: cfg.sigma,
            max_displacement: cfg.max_displacement,
            dist: format!("{:?}", cfg.dist),
            mode: format!("{:?}", cfg.mode),
            anisotropy: cfg.anisotropy,
            axis: format!("{:?}", cfg.axis),
            centre: format!("{:?}", cfg.centre),
            validate_min_distance: cfg.validate_min_distance,
            max_attempts: cfg.max_attempts,
            parallel: cfg.parallel,
        };

        let json = serde_json::to_string_pretty(&md).context("failed to serialise metadata")?;
        let p = out_dir.join(format!("{}_metadata.json", args.prefix));
        std::fs::write(&p, json).with_context(|| format!("failed writing {}", p.display()))?;
        info!("Wrote metadata: {}", p.display());
        Ok(())
    }

    #[cfg(not(feature = "metadata"))]
    {
        warn!("--write-metadata was requested, but this binary was built without feature 'metadata'. Rebuild with: --features metadata");
        Ok(())
    }
}

/* -------------------------------------------------------------------------- */
/* Pipeline adapter (map to your existing functions here)                      */
/* -------------------------------------------------------------------------- */

/// Adapter that preserves your current behaviour while enabling the new CLI.
///
/// Replace the internals with your *actual* function calls:
/// - fingerprint each structure
/// - compute distances
/// - optionally eliminate using penalty threshold
/// - optionally produce a CSV report
fn process_pipeline_adapter(
    structures: &[Structure],
    args: &ProcessArgs,
) -> Result<(Vec<Structure>, Option<String>)> {
    // This is the ONLY part you may need to tweak to match your current API names.

    // 1) Fingerprints
    let use_p = !args.no_p_orbitals;

    // If your fingerprint API differs, adapt here.
    let fps = fingerprint_tool::fingerprint::fingerprint_structures(structures, use_p, args.parallel)
        .context("fingerprint_structures failed")?;

    // 2) Pairwise distances
    let (dist_matrix, csv) =
        fingerprint_tool::distance::pairwise_distances(&fps).context("pairwise_distances failed")?;

    // 3) Optional elimination
    let survivors = if let Some(thresh) = args.penalty_threshold {
        fingerprint_tool::eliminate::eliminate_by_penalty(structures, &dist_matrix, thresh)
            .context("eliminate_by_penalty failed")?
    } else {
        structures.to_vec()
    };

    Ok((survivors, Some(csv)))
}