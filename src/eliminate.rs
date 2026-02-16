//! Duplicate / near-duplicate elimination utilities.
//!
//! The intent: given a set of structures and a pairwise distance matrix,
//! remove structures that are too similar (below a threshold), keeping a diverse set.
//!
//! This module provides a stable entrypoint:
//! - `eliminate_by_penalty(structures, dist, threshold)`
//
// Strategy (deterministic, easy to reason about):
// - Greedy keep-set construction:
//   - Iterate structures in input order.
//   - Keep a structure if its minimum distance to any kept structure is >= threshold.
// - This is equivalent to a simple "radius" pruning in fingerprint space.
//
// Why this choice:
// - Deterministic and very fast.
// - The threshold has a clear meaning.
// - Works well as a first-stage pruning before more sophisticated ranking.
//
// You can later replace the policy with a more complex penalty function while
// keeping the same function signature.

use anyhow::{bail, Context, Result};

use crate::distance::DistanceMatrix;
use crate::structure::Structure;

/// Eliminate near-duplicates based on a distance threshold.
///
/// Keeps structure `i` if `min_j dist[i][j]` over already kept `j` is >= `threshold`.
///
/// Returns survivors in original order.
pub fn eliminate_by_penalty(
    structures: &[Structure],
    dist: &DistanceMatrix,
    threshold: f64,
) -> Result<Vec<Structure>> {
    if threshold < 0.0 || !threshold.is_finite() {
        bail!("threshold must be finite and >= 0");
    }
    validate_inputs(structures, dist)?;

    // Trivial cases.
    if structures.len() <= 1 {
        return Ok(structures.to_vec());
    }
    if threshold == 0.0 {
        // Nothing is "too close" if threshold is zero; keep all.
        return Ok(structures.to_vec());
    }

    let n = structures.len();
    let mut kept_indices: Vec<usize> = Vec::new();
    kept_indices.reserve(n);

    for i in 0..n {
        if kept_indices.is_empty() {
            kept_indices.push(i);
            continue;
        }

        let min_d = min_distance_to_kept(i, dist, &kept_indices)?;
        // Decision boundary: keep if sufficiently different
        if min_d >= threshold {
            kept_indices.push(i);
        }
    }

    let survivors = kept_indices.into_iter().map(|i| structures[i].clone()).collect();
    Ok(survivors)
}

/// Compute min distance from i to any kept index.
fn min_distance_to_kept(i: usize, dist: &DistanceMatrix, kept: &[usize]) -> Result<f64> {
    let mut best = f64::INFINITY;
    for &j in kept {
        let d = dist[i][j];
        if !d.is_finite() {
            bail!("non-finite distance encountered at ({},{})", i, j);
        }
        if d < best {
            best = d;
        }
    }
    Ok(best)
}

/// Validate that structures and distance matrix sizes match and matrix is square.
fn validate_inputs(structures: &[Structure], dist: &DistanceMatrix) -> Result<()> {
    let n = structures.len();
    if n == 0 {
        bail!("no structures provided");
    }
    if dist.len() != n {
        bail!(
            "distance matrix size mismatch: dist has {} rows, structures has {} items",
            dist.len(),
            n
        );
    }
    for (i, row) in dist.iter().enumerate() {
        if row.len() != n {
            bail!(
                "distance matrix is not square: row {} has len {}, expected {}",
                i,
                row.len(),
                n
            );
        }
        for (j, v) in row.iter().enumerate() {
            if !v.is_finite() {
                bail!("distance matrix has non-finite value at ({},{})", i, j);
            }
            if *v < 0.0 {
                bail!("distance matrix has negative value at ({},{})", i, j);
            }
        }
        // Optional symmetry check (cheap for small n; comment out if large n)
        // for j in 0..n {
        //     if (dist[i][j] - dist[j][i]).abs() > 1e-12 {
        //         bail!("distance matrix not symmetric at ({},{})", i, j);
        //     }
        // }
    }

    // Validate structures are sane.
    for (i, s) in structures.iter().enumerate() {
        s.validate().with_context(|| format!("structure {} failed validation", i))?;
    }

    Ok(())
}