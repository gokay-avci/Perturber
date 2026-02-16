//! Stochastic nanocluster perturbation generator.
//!
//! Goal: given a Structure, generate N new Structures with the same stoichiometry
//! and graph *representation intent* (same atom ordering/species), but slightly
//! different coordinates.
//!
//! Modes
//! -----
//! - s  : isotropic displacement distribution (spherical)
//! - sp : anisotropic displacement with a preferred axis ("p-like") + isotropic background ("s-like")
//!
//! Distributions
//! ------------
//! - Gaussian: per-component Normal(0, sigma)
//! - Laplace : per-component Laplace(0, b) with b chosen so Var matches sigma^2
//! - Uniform : per-component Uniform(-a, a) with a chosen so Var matches sigma^2
//!
//! Validation
//! ----------
//! Optional min interatomic distance check with rejection sampling. This is a blunt,
//! but often very effective way to avoid unphysical collisions after perturbation.

use anyhow::{bail, Context, Result};
use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use rand::prelude::*;
use rand::distributions::Uniform;
use rand_distr::{Distribution as RandDistribution, Normal};

use crate::cli::{PerturbAxis, PerturbCentre, PerturbDistribution, PerturbMode};
use crate::structure::Structure;

#[derive(Debug, Clone)]
pub struct PerturbConfig {
    pub n: usize,
    pub sigma: f64,
    pub max_displacement: f64,       // 0 => no clipping
    pub dist: PerturbDistribution,
    pub mode: PerturbMode,
    pub anisotropy: f64,             // only used for sp
    pub axis: PerturbAxis,           // only used for sp
    pub centre: PerturbCentre,
    pub validate_min_distance: f64,  // 0 => disabled
    pub max_attempts: usize,
    pub seed: Option<u64>,
    pub parallel: bool,
}

impl PerturbConfig {
    pub fn sanity_check(&self) -> Result<()> {
        if self.n == 0 {
            bail!("PerturbConfig.n must be > 0");
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            bail!("PerturbConfig.sigma must be finite and > 0");
        }
        if !self.max_displacement.is_finite() || self.max_displacement < 0.0 {
            bail!("PerturbConfig.max_displacement must be finite and >= 0");
        }
        if self.mode == PerturbMode::Sp {
            if !self.anisotropy.is_finite() || self.anisotropy <= 0.0 {
                bail!("PerturbConfig.anisotropy must be finite and > 0 for sp mode");
            }
        }
        if !self.validate_min_distance.is_finite() || self.validate_min_distance < 0.0 {
            bail!("PerturbConfig.validate_min_distance must be finite and >= 0");
        }
        if self.validate_min_distance > 0.0 && self.max_attempts == 0 {
            bail!("PerturbConfig.max_attempts must be > 0 when min-distance validation is enabled");
        }
        Ok(())
    }
}

/// Generate N perturbed structures.
/// Deterministic when `cfg.seed` is provided (and parallel=false).
///
/// If `validate_min_distance > 0`, uses rejection sampling per structure.
/// If no valid structure is found within `max_attempts`, returns an error.
pub fn generate_perturbations(base: &Structure, cfg: &PerturbConfig) -> Result<Vec<Structure>> {
    cfg.sanity_check()?;
    validate_structure(base)?;

    // Precompute axis basis for sp mode (depends on current coordinates).
    // For s mode, this is unused.
    let basis = if cfg.mode == PerturbMode::Sp {
        Some(SpBasis::from_structure(base, cfg.axis)?)
    } else {
        None
    };

    // Centre handling: we apply perturbations in a centred coordinate frame if requested.
    // This improves numerical stability and makes PCA axis meaningful.
    let (centred, centre_shift) = recenter_structure(base, cfg.centre)?;

    // Build RNG seed strategy.
    // - sequential: one RNG drives all samples deterministically.
    // - parallel: derive per-index seeds from a master seed (or entropy).
    let master_seed = cfg.seed.unwrap_or_else(|| {
        // Use OS entropy when no seed specified.
        rand::rngs::OsRng.next_u64()
    });

    // Choose parallel vs sequential generation.
    if cfg.parallel {
        generate_parallel(&centred, cfg, basis.as_ref(), centre_shift, master_seed)
    } else {
        generate_sequential(&centred, cfg, basis.as_ref(), centre_shift, master_seed)
    }
}

fn generate_sequential(
    centred: &Structure,
    cfg: &PerturbConfig,
    basis: Option<&SpBasis>,
    centre_shift: Vector3<f64>,
    master_seed: u64,
) -> Result<Vec<Structure>> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(master_seed);
    let mut out = Vec::with_capacity(cfg.n);

    for _ in 0..cfg.n {
        let s = perturb_with_rejection(centred, cfg, basis, &mut rng)
            .context("failed to generate a valid perturbation")?;
        out.push(restore_centre(s, cfg.centre, centre_shift));
    }

    Ok(out)
}

fn generate_parallel(
    centred: &Structure,
    cfg: &PerturbConfig,
    basis: Option<&SpBasis>,
    centre_shift: Vector3<f64>,
    master_seed: u64,
) -> Result<Vec<Structure>> {
    // Parallelism is optional at compile-time; if the crate is built without the feature,
    // we fall back to sequential behaviour but keep correctness.
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;

        let results: Result<Vec<Structure>> = (0..cfg.n)
            .into_par_iter()
            .map(|i| {
                let seed_i = splitmix64(master_seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed_i);

                let s = perturb_with_rejection(centred, cfg, basis, &mut rng)
                    .with_context(|| format!("failed generating perturbation {}", i))?;
                Ok(restore_centre(s, cfg.centre, centre_shift))
            })
            .collect();

        results
    }

    #[cfg(not(feature = "parallel"))]
    {
        // No rayon: behave sequentially (still deterministic only if user provided seed).
        generate_sequential(centred, cfg, basis, centre_shift, master_seed)
    }
}

fn perturb_with_rejection<R: Rng + ?Sized>(
    base: &Structure,
    cfg: &PerturbConfig,
    basis: Option<&SpBasis>,
    rng: &mut R,
) -> Result<Structure> {
    if cfg.validate_min_distance <= 0.0 {
        return Ok(perturb_once(base, cfg, basis, rng)?);
    }

    for attempt in 0..cfg.max_attempts {
        let candidate = perturb_once(base, cfg, basis, rng)?;
        if passes_min_distance(&candidate, cfg.validate_min_distance) {
            return Ok(candidate);
        }
        // Avoid silent infinite loops; but no logging here—caller can log attempts if desired.
        let _ = attempt;
    }

    bail!(
        "could not generate a structure satisfying min-distance {:.4} Å within {} attempts",
        cfg.validate_min_distance,
        cfg.max_attempts
    )
}

fn perturb_once<R: Rng + ?Sized>(
    base: &Structure,
    cfg: &PerturbConfig,
    basis: Option<&SpBasis>,
    rng: &mut R,
) -> Result<Structure> {
    let mut out = base.clone();

    // Pre-create component samplers based on distribution.
    let mut sampler = ComponentSampler::new(cfg.dist, cfg.sigma)?;

    match cfg.mode {
        PerturbMode::S => {
            for atom in &mut out.atoms {
                let dr = sampler.sample_vec3(rng);
                let dr = clip_magnitude(dr, cfg.max_displacement);
                atom.position += dr;
            }
        }
        PerturbMode::Sp => {
            let b = basis.context("sp mode requested but basis was not provided")?;
            // In sp-mode, we build Δr = Δ∥ u + Δ⊥1 v + Δ⊥2 w
            // where Δ∥ has stddev sigma*anisotropy, and perpendicular components use sigma.
            for atom in &mut out.atoms {
                let d_par = sampler.sample_scalar_scaled(rng, cfg.anisotropy);
                let d_perp1 = sampler.sample_scalar(rng);
                let d_perp2 = sampler.sample_scalar(rng);

                let dr = b.u * d_par + b.v * d_perp1 + b.w * d_perp2;
                let dr = clip_magnitude(dr, cfg.max_displacement);
                atom.position += dr;
            }
        }
    }

    Ok(out)
}

fn clip_magnitude(v: Vector3<f64>, max_mag: f64) -> Vector3<f64> {
    if max_mag <= 0.0 {
        return v;
    }
    let norm = v.norm();
    if norm <= max_mag || norm == 0.0 {
        v
    } else {
        v * (max_mag / norm)
    }
}

/// Simple (O(N^2)) min distance check.
/// This is fine for nanoclusters (often N << 10^4).
fn passes_min_distance(s: &Structure, dmin: f64) -> bool {
    let n = s.atoms.len();
    if n < 2 {
        return true;
    }

    let dmin2 = dmin * dmin;
    for i in 0..n {
        let pi = s.atoms[i].position;
        for j in (i + 1)..n {
            let pj = s.atoms[j].position;
            let d2 = (pi - pj).norm_squared();
            if d2 < dmin2 {
                return false;
            }
        }
    }
    true
}

fn validate_structure(s: &Structure) -> Result<()> {
    if s.atoms.is_empty() {
        bail!("structure has zero atoms");
    }
    for (i, a) in s.atoms.iter().enumerate() {
        if !a.position.x.is_finite() || !a.position.y.is_finite() || !a.position.z.is_finite() {
            bail!("atom {} has non-finite coordinates", i);
        }
        if a.symbol.trim().is_empty() {
            bail!("atom {} has empty symbol", i);
        }
    }
    Ok(())
}

/// Recentre structure according to cfg.
/// Returns (centred_structure, shift_vector), where `shift_vector` is the value subtracted
/// from each coordinate during centring (so it can be added back later).
fn recenter_structure(s: &Structure, centre: PerturbCentre) -> Result<(Structure, Vector3<f64>)> {
    match centre {
        PerturbCentre::None => Ok((s.clone(), Vector3::new(0.0, 0.0, 0.0))),
        PerturbCentre::Origin => {
            // Shift so centroid is at origin.
            let shift = centroid(s);
            Ok((apply_shift(s, -shift), shift))
        }
        PerturbCentre::Com => {
            let shift = centre_of_mass(s);
            Ok((apply_shift(s, -shift), shift))
        }
    }
}

fn restore_centre(mut s: Structure, centre: PerturbCentre, shift: Vector3<f64>) -> Structure {
    match centre {
        PerturbCentre::None => s,
        PerturbCentre::Origin | PerturbCentre::Com => {
            for a in &mut s.atoms {
                a.position += shift;
            }
            s
        }
    }
}

fn apply_shift(s: &Structure, delta: Vector3<f64>) -> Structure {
    let mut out = s.clone();
    for a in &mut out.atoms {
        a.position += delta;
    }
    out
}

fn centroid(s: &Structure) -> Vector3<f64> {
    let n = s.atoms.len() as f64;
    let mut sum = Vector3::new(0.0, 0.0, 0.0);
    for a in &s.atoms {
        sum += a.position;
    }
    sum / n
}

/// COM using approximate atomic masses (fallback 1.0 if unknown).
fn centre_of_mass(s: &Structure) -> Vector3<f64> {
    let mut wsum = 0.0;
    let mut sum = Vector3::new(0.0, 0.0, 0.0);

    for a in &s.atoms {
        let w = atomic_mass_approx(&a.symbol);
        wsum += w;
        sum += a.position * w;
    }

    if wsum > 0.0 {
        sum / wsum
    } else {
        // Should never happen, but be defensive.
        centroid(s)
    }
}

/// Minimal mass table (extend as needed).
fn atomic_mass_approx(sym: &str) -> f64 {
    match sym.trim().to_ascii_uppercase().as_str() {
        "H" => 1.0079,
        "C" => 12.0107,
        "N" => 14.0067,
        "O" => 15.999,
        "F" => 18.998,
        "NA" => 22.989,
        "MG" => 24.305,
        "AL" => 26.982,
        "SI" => 28.085,
        "P" => 30.974,
        "S" => 32.06,
        "CL" => 35.45,
        "K" => 39.098,
        "CA" => 40.078,
        "TI" => 47.867,
        "V" => 50.942,
        "CR" => 51.996,
        "MN" => 54.938,
        "FE" => 55.845,
        "CO" => 58.933,
        "NI" => 58.693,
        "CU" => 63.546,
        "ZN" => 65.38,
        "ZR" => 91.224,
        "MO" => 95.95,
        "RU" => 101.07,
        "RH" => 102.91,
        "PD" => 106.42,
        "AG" => 107.87,
        "CD" => 112.41,
        "W" => 183.84,
        "IR" => 192.22,
        "PT" => 195.08,
        "AU" => 196.97,
        _ => 1.0,
    }
}

/// Basis vectors for `sp` mode.
#[derive(Debug, Clone)]
struct SpBasis {
    u: Vector3<f64>, // preferred axis (unit)
    v: Vector3<f64>, // orthonormal
    w: Vector3<f64>, // orthonormal
}

impl SpBasis {
    fn from_structure(s: &Structure, axis: PerturbAxis) -> Result<Self> {
        let u = match axis {
            PerturbAxis::X => Vector3::new(1.0, 0.0, 0.0),
            PerturbAxis::Y => Vector3::new(0.0, 1.0, 0.0),
            PerturbAxis::Z => Vector3::new(0.0, 0.0, 1.0),
            PerturbAxis::Pca | PerturbAxis::Auto => principal_axis_pca(s)?,
        };

        let u = normalize_or_fallback(u, Vector3::new(1.0, 0.0, 0.0));
        let (v, w) = orthonormal_complement(u);

        Ok(Self { u, v, w })
    }
}

fn principal_axis_pca(s: &Structure) -> Result<Vector3<f64>> {
    // Use centred coordinates for PCA stability.
    let c = centroid(s);
    let mut cov = Matrix3::zeros();

    for a in &s.atoms {
        let x = a.position - c;
        cov += x * x.transpose();
    }

    // Symmetric eigen decomposition.
    let eig = SymmetricEigen::new(cov);

    // Pick eigenvector with largest eigenvalue.
    // nalgebra returns eigenvalues in ascending order (commonly), but don’t assume:
    // compute argmax robustly.
    let mut imax = 0usize;
    let mut vmax = eig.eigenvalues[0];
    for i in 1..3 {
        if eig.eigenvalues[i] > vmax {
            vmax = eig.eigenvalues[i];
            imax = i;
        }
    }

    let v = eig.eigenvectors.column(imax).into_owned();
    if v.norm() == 0.0 || !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
        bail!("PCA axis computation produced an invalid vector");
    }
    Ok(v)
}

fn normalize_or_fallback(v: Vector3<f64>, fallback: Vector3<f64>) -> Vector3<f64> {
    let n = v.norm();
    if n > 0.0 && n.is_finite() {
        v / n
    } else {
        fallback
    }
}

fn orthonormal_complement(u: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    // Pick a vector not parallel to u.
    let a = if u.x.abs() < 0.9 {
        Vector3::new(1.0, 0.0, 0.0)
    } else {
        Vector3::new(0.0, 1.0, 0.0)
    };

    let v = u.cross(&a);
    let v = normalize_or_fallback(v, Vector3::new(0.0, 0.0, 1.0));
    let w = u.cross(&v);
    let w = normalize_or_fallback(w, Vector3::new(0.0, 1.0, 0.0));

    (v, w)
}

/// Component sampler: produces scalar displacements with variance ~ sigma^2.
struct ComponentSampler {
    dist: PerturbDistribution,
    sigma: f64,
    normal: Normal<f64>,
    uniform: Uniform<f64>,
}

impl ComponentSampler {
    fn new(dist: PerturbDistribution, sigma: f64) -> Result<Self> {
        let normal = Normal::new(0.0, sigma).context("failed to construct Normal sampler")?;

        // Uniform(-a, a): Var = a^2 / 3 => a = sigma * sqrt(3)
        let a = sigma * 3f64.sqrt();
        let uniform = Uniform::new_inclusive(-a, a);

        Ok(Self {
            dist,
            sigma,
            normal,
            uniform,
        })
    }

    fn sample_scalar<R: Rng + ?Sized>(&mut self, rng: &mut R) -> f64 {
        match self.dist {
            PerturbDistribution::Gaussian => self.normal.sample(rng),
            PerturbDistribution::Uniform => self.uniform.sample(rng),
            PerturbDistribution::Laplace => sample_laplace(rng, self.sigma),
        }
    }

    fn sample_scalar_scaled<R: Rng + ?Sized>(&mut self, rng: &mut R, scale: f64) -> f64 {
        self.sample_scalar(rng) * scale
    }

    fn sample_vec3<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vector3<f64> {
        Vector3::new(
            self.sample_scalar(rng),
            self.sample_scalar(rng),
            self.sample_scalar(rng),
        )
    }
}

/// Laplace(0, b) sampling via inverse CDF.
/// Choose b so that Var = sigma^2. For Laplace: Var = 2 b^2 -> b = sigma / sqrt(2).
fn sample_laplace<R: Rng + ?Sized>(rng: &mut R, sigma: f64) -> f64 {
    let b = sigma / 2f64.sqrt();
    let u: f64 = rng.gen_range(-0.5..0.5); // u in (-0.5, 0.5)
    // inverse CDF:
    // x = b * sgn(u) * ln(1 - 2|u|)
    let sign = if u < 0.0 { -1.0 } else { 1.0 };
    let inner = 1.0 - 2.0 * u.abs();
    // inner in (0,1]; ln(inner) <= 0
    sign * b * inner.ln() * -1.0
}

/// Deterministic seed mixing for parallel generation.
fn splitmix64(mut x: u64) -> u64 {
    // Public domain SplitMix64 mixer
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/* -------------------------------------------------------------------------- */
/* Assumed Structure types (from your existing codebase)                       */
/* -------------------------------------------------------------------------- */
/*
This module expects:

pub struct Atom {
    pub symbol: String,
    pub position: nalgebra::Vector3<f64>,
}

pub struct Structure {
    pub atoms: Vec<Atom>,
    // ... other fields OK
}

If your Structure differs slightly, update the imports and field names above.
*/