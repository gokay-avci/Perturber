//! Distance utilities for fingerprints.
//!
//! This module is intentionally conservative and defensive:
//! - validates fingerprint dimensionality
//! - provides stable, reproducible pairwise distance computation
//! - emits a simple CSV report (i,j,distance) suitable for downstream ML/AutoEmulate
//! - optional parallel computation behind feature flag `parallel`

use anyhow::{bail, Context, Result};

/// A dense symmetric distance matrix.
/// `d[i][j]` is the distance between fingerprints i and j.
/// Diagonal is 0.0.
pub type DistanceMatrix = Vec<Vec<f64>>;

/// Compute Euclidean (L2) distance between two vectors.
pub fn euclidean(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        bail!("euclidean distance requires equal lengths: {} vs {}", a.len(), b.len());
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let dx = x - y;
        acc += dx * dx;
    }
    Ok(acc.sqrt())
}

/// Compute a full pairwise distance matrix + a CSV report.
///
/// CSV format:
/// - header: `i,j,distance`
/// - rows for i<j
///
/// Returns:
/// - `DistanceMatrix` size NxN
/// - `String` CSV
pub fn pairwise_distances(fingerprints: &[Vec<f64>]) -> Result<(DistanceMatrix, String)> {
    validate_fingerprints(fingerprints)?;

    let n = fingerprints.len();
    let _dim = fingerprints[0].len();

    // Allocate NxN distance matrix with zeros.
    let mut mat: DistanceMatrix = vec![vec![0.0; n]; n];

    // Compute only upper triangle then mirror.
    // Parallel feature: compute per-i chunks.
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;

        // We compute row by row; each row i writes mat[i][j] for j>i, then mirrored.
        // Safe because each i writes disjoint mat[i][*] row, but mirroring writes mat[j][i]
        // which could collide across threads. So we compute upper triangle into a temp vec
        // and then fill sequentially to avoid races.
        let upper: Vec<(usize, usize, f64)> = (0..n)
            .into_par_iter()
            .flat_map(|i| {
                let fi = &fingerprints[i];
                (i + 1..n).into_par_iter().map(move |j| {
                    let fj = &fingerprints[j];
                    // Euclidean without Result inside the hot loop: we validated dims already.
                    let mut acc = 0.0;
                    for k in 0..dim {
                        let dx = fi[k] - fj[k];
                        acc += dx * dx;
                    }
                    (i, j, acc.sqrt())
                })
            })
            .collect();

        for (i, j, d) in upper {
            mat[i][j] = d;
            mat[j][i] = d;
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..n {
            for j in (i + 1)..n {
                let d = euclidean(&fingerprints[i], &fingerprints[j])
                    .with_context(|| format!("distance failed for pair ({},{})", i, j))?;
                mat[i][j] = d;
                mat[j][i] = d;
            }
        }
    }

    let csv = distances_to_csv(&mat)?;
    Ok((mat, csv))
}

/// Convert a distance matrix into a compact CSV string (i<j pairs only).
pub fn distances_to_csv(mat: &DistanceMatrix) -> Result<String> {
    validate_distance_matrix(mat)?;

    let n = mat.len();
    let mut out = String::with_capacity(n * n / 2 * 16);
    out.push_str("i,j,distance\n");

    for i in 0..n {
        for j in (i + 1)..n {
            // Use scientific formatting for robustness.
            out.push_str(&format!("{},{},{:.16e}\n", i, j, mat[i][j]));
        }
    }
    Ok(out)
}

/// Ensure all fingerprints have equal length and are finite.
fn validate_fingerprints(fps: &[Vec<f64>]) -> Result<()> {
    if fps.is_empty() {
        bail!("no fingerprints provided");
    }
    let dim = fps[0].len();
    if dim == 0 {
        bail!("fingerprints have zero length");
    }
    for (i, f) in fps.iter().enumerate() {
        if f.len() != dim {
            bail!(
                "fingerprint dimensionality mismatch at {}: expected {}, got {}",
                i,
                dim,
                f.len()
            );
        }
        for (k, v) in f.iter().enumerate() {
            if !v.is_finite() {
                bail!("non-finite value in fingerprint {} at index {}", i, k);
            }
        }
    }
    Ok(())
}

/// Validate that `mat` is square and finite.
fn validate_distance_matrix(mat: &DistanceMatrix) -> Result<()> {
    let n = mat.len();
    if n == 0 {
        bail!("distance matrix is empty");
    }
    for (i, row) in mat.iter().enumerate() {
        if row.len() != n {
            bail!(
                "distance matrix is not square: row {} has length {}, expected {}",
                i,
                row.len(),
                n
            );
        }
        for (j, v) in row.iter().enumerate() {
            if !v.is_finite() {
                bail!("distance matrix contains non-finite value at ({},{})", i, j);
            }
        }
    }
    Ok(())
}