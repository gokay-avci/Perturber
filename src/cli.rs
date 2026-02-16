//! Clap CLI definitions for `fingerprint_tool`.
//!
//! Goals:
//! - Keep backwards compatibility with legacy flag-only usage (no subcommand).
//! - Add subcommands (Process/Perturb) cleanly.
//! - Keep parsing separated from logic.

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    author,
    version,
    about = "Overlap-matrix fingerprints, distances, duplicate elimination, and nanocluster perturbation generation"
)]
pub struct Cli {
    /// Subcommand to run (optional). If omitted, legacy flags are used.
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Legacy top-level flags (kept for backwards compatibility).
    #[command(flatten)]
    pub legacy: LegacyArgs,
}

impl Cli {
    pub fn parse_cli() -> Self {
        Self::parse()
    }
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the classic pipeline: read → fingerprint → distances → (optional) eliminate → (optional) write survivors
    Process(ProcessArgs),

    /// Generate N perturbed variants of a nanocluster while preserving stoichiometry and atom ordering
    Perturb(PerturbArgs),
}

/// Backwards-compatible flags that existed before subcommands.
/// If the user does not specify a subcommand, we interpret these.
#[derive(Debug, Args, Default, Clone)]
pub struct LegacyArgs {
    /// Input XYZ file containing one or more configurations
    #[arg(short, long)]
    pub input: Option<PathBuf>,

    /// Prefix for writing out surviving structures as prefix####.xyz (default: posinp_)
    #[arg(long)]
    pub output_prefix: Option<String>,

    /// Enable elimination and set penalty threshold (e.g. 1e-3).
    /// Higher values keep fewer configs (more aggressive elimination).
    #[arg(long)]
    pub penalty_threshold: Option<f64>,

    /// Use s-only basis (exclude p orbitals)
    #[arg(long)]
    pub no_p_orbitals: bool,

    /// Enable parallel computation (requires building with --features parallel)
    #[arg(long)]
    pub parallel: bool,

    /// Write pairwise distances report to CSV
    #[arg(long)]
    pub write_distances: bool,

    /// Path for distance report (default: distances.csv)
    #[arg(long)]
    pub distances_path: Option<PathBuf>,

    /// Write outputs even if elimination is not enabled
    #[arg(long)]
    pub force_write: bool,
}

/// Explicit version of the classic pipeline arguments.
#[derive(Debug, Args, Clone)]
pub struct ProcessArgs {
    /// Input XYZ file containing one or more configurations
    #[arg(short, long)]
    pub input: PathBuf,

    /// Prefix for writing out surviving structures as prefix####.xyz
    #[arg(long, default_value = "posinp_")]
    pub output_prefix: String,

    /// Enable elimination and set penalty threshold (e.g. 1e-3).
    #[arg(long)]
    pub penalty_threshold: Option<f64>,

    /// Use s-only basis (exclude p orbitals)
    #[arg(long)]
    pub no_p_orbitals: bool,

    /// Enable parallel computation (requires building with --features parallel)
    #[arg(long)]
    pub parallel: bool,

    /// Write pairwise distances report to CSV
    #[arg(long)]
    pub write_distances: bool,

    /// Path for distance report (default: distances.csv)
    #[arg(long)]
    pub distances_path: Option<PathBuf>,

    /// Write outputs even if elimination is not enabled
    #[arg(long)]
    pub force_write: bool,
}

/// Distribution used to sample displacement components.
#[derive(Debug, Copy, Clone, ValueEnum, PartialEq, Eq)]
pub enum PerturbDistribution {
    Gaussian,
    Laplace,
    Uniform,
}

/// Perturbation mode:
/// - `s`: isotropic (spherical)
/// - `sp`: anisotropic with a preferred axis (p-like) plus isotropic background (s-like)
#[derive(Debug, Copy, Clone, ValueEnum, PartialEq, Eq)]
pub enum PerturbMode {
    S,
    Sp,
}

/// Axis choice for `sp` mode.
#[derive(Debug, Copy, Clone, ValueEnum, PartialEq, Eq)]
pub enum PerturbAxis {
    Auto,
    X,
    Y,
    Z,
    Pca,
}

/// How to centre the cluster before/after perturbation.
#[derive(Debug, Copy, Clone, ValueEnum, PartialEq, Eq)]
pub enum PerturbCentre {
    Com,
    Origin,
    None,
}

/// Output format for generated structures.
#[derive(Debug, Copy, Clone, ValueEnum, PartialEq, Eq)]
pub enum OutputFormat {
    /// All generated structures written into a single XYZ file
    MultiXyz,
    /// Individual XYZ files: prefix_0000.xyz, prefix_0001.xyz, ...
    XyzFiles,
}

#[derive(Debug, Args, Clone)]
pub struct PerturbArgs {
    /// Input structure (XYZ; if multi-XYZ, the first structure is used)
    #[arg(short, long)]
    pub input: PathBuf,

    /// Number of perturbed structures to generate
    #[arg(long, default_value_t = 100)]
    pub n: usize,

    /// Base perturbation scale in Å (sigma-like)
    #[arg(long, default_value_t = 0.03)]
    pub sigma: f64,

    /// Hard clip on per-atom displacement magnitude in Å (0 disables clipping)
    #[arg(long, default_value_t = 0.10)]
    pub max_displacement: f64,

    /// Sampling distribution for displacement components
    #[arg(long, value_enum, default_value_t = PerturbDistribution::Gaussian)]
    pub dist: PerturbDistribution,

    /// Perturbation mode: `s` isotropic, or `sp` anisotropic with preferred axis
    #[arg(long, value_enum, default_value_t = PerturbMode::S)]
    pub mode: PerturbMode,

    /// Strength of anisotropy for `sp` mode. Values >1 increase displacement along chosen axis.
    #[arg(long, default_value_t = 2.5)]
    pub anisotropy: f64,

    /// Axis direction for `sp` mode (ignored for `s`)
    #[arg(long, value_enum, default_value_t = PerturbAxis::Auto)]
    pub axis: PerturbAxis,

    /// How to centre the structure before perturbation
    #[arg(long, value_enum, default_value_t = PerturbCentre::Com)]
    pub centre: PerturbCentre,

    /// Minimum allowed interatomic distance in Å. If set > 0, reject samples violating it.
    #[arg(long, default_value_t = 0.0)]
    pub validate_min_distance: f64,

    /// Maximum rejection attempts per generated structure when min-distance validation is enabled
    #[arg(long, default_value_t = 200)]
    pub max_attempts: usize,

    /// Random seed for reproducibility. If omitted, random seed is used.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Where to write outputs (directory). Defaults to current directory.
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Prefix for output files (used for XyzFiles) or basename (used for MultiXyz)
    #[arg(long, default_value = "perturbed")]
    pub prefix: String,

    /// Output format: one multi-XYZ or many individual XYZs
    #[arg(long, value_enum, default_value_t = OutputFormat::XyzFiles)]
    pub format: OutputFormat,

    /// If enabled (requires `--features metadata`), write metadata JSON next to outputs.
    #[arg(long)]
    pub write_metadata: bool,

    /// Enable parallel generation (requires building with --features parallel)
    #[arg(long)]
    pub parallel: bool,
}