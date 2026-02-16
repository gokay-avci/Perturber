//! Structure I/O + geometry helpers.
//!
//! This module is intentionally self-contained and defensive:
//! - robust XYZ parsing (single + multi-structure)
//! - XYZ writing (single structure + multi-XYZ + per-structure files)
//! - geometry helpers (centroid, COM, PCA axis, min-distance checks)
//!
//! These utilities are used by fingerprinting, elimination, and perturbation.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use nalgebra::{Matrix3, SymmetricEigen, Vector3};

#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    pub symbol: String,
    pub position: Vector3<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Structure {
    pub atoms: Vec<Atom>,
    /// Comment line from XYZ (optional, preserved on write if present).
    pub comment: Option<String>,
}

impl Structure {
    pub fn new(atoms: Vec<Atom>) -> Self {
        Self { atoms, comment: None }
    }

    pub fn with_comment(mut self, comment: impl Into<String>) -> Self {
        self.comment = Some(comment.into());
        self
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        if self.atoms.is_empty() {
            bail!("structure has zero atoms");
        }
        for (i, a) in self.atoms.iter().enumerate() {
            if a.symbol.trim().is_empty() {
                bail!("atom {} has empty symbol", i);
            }
            if !a.position.x.is_finite() || !a.position.y.is_finite() || !a.position.z.is_finite() {
                bail!("atom {} has non-finite coordinates", i);
            }
        }
        Ok(())
    }

    /// Compute centroid (arithmetic mean of positions).
    pub fn centroid(&self) -> Vector3<f64> {
        centroid(self)
    }

    /// Compute centre of mass (approximate atomic masses; fallback 1.0 if unknown).
    pub fn centre_of_mass(&self) -> Vector3<f64> {
        centre_of_mass(self)
    }

    /// Return a copy shifted by `delta`.
    pub fn shifted(&self, delta: Vector3<f64>) -> Self {
        let mut out = self.clone();
        for a in &mut out.atoms {
            a.position += delta;
        }
        out
    }

    /// Min interatomic distance (O(N^2)).
    pub fn min_distance(&self) -> Option<f64> {
        min_interatomic_distance(self)
    }

    /// True if all interatomic distances >= dmin.
    pub fn passes_min_distance(&self, dmin: f64) -> bool {
        passes_min_distance(self, dmin)
    }

    /// PCA principal axis (unit vector) using covariance of coordinates.
    pub fn principal_axis_pca(&self) -> Result<Vector3<f64>> {
        principal_axis_pca(self)
    }
}

/* -------------------------------------------------------------------------- */
/* XYZ Parsing / Writing                                                      */
/* -------------------------------------------------------------------------- */

/// Read an XYZ file that may contain one or multiple structures.
/// Returns a vector of structures in the order they appear.
pub fn read_xyz_multi(path: impl AsRef<Path>) -> Result<Vec<Structure>> {
    let path = path.as_ref();
    let f = File::open(path).with_context(|| format!("failed to open XYZ file: {}", path.display()))?;
    let mut reader = BufReader::new(f);

    let mut structures = Vec::new();
    loop {
        // Read first line (natoms) skipping empty lines.
        let mut line = String::new();
        let nread = read_nonempty_line(&mut reader, &mut line)?;
        if nread == 0 {
            break; // EOF cleanly
        }

        let natoms: usize = line
            .trim()
            .parse()
            .with_context(|| format!("invalid natoms line in XYZ: {:?}", line.trim()))?;

        // Comment line (may be empty).
        let mut comment = String::new();
        reader
            .read_line(&mut comment)
            .with_context(|| "failed reading XYZ comment line")?;
        let comment = comment.trim_end().to_string();
        let comment_opt = if comment.is_empty() { None } else { Some(comment) };

        // Atom lines
        let mut atoms = Vec::with_capacity(natoms);
        for idx in 0..natoms {
            let mut aline = String::new();
            let nr = reader.read_line(&mut aline).with_context(|| "failed reading XYZ atom line")?;
            if nr == 0 {
                bail!(
                    "unexpected EOF while reading atom {} of {} in {}",
                    idx + 1,
                    natoms,
                    path.display()
                );
            }
            let atom = parse_xyz_atom_line(&aline)
                .with_context(|| format!("failed parsing XYZ atom line: {:?}", aline.trim_end()))?;
            atoms.push(atom);
        }

        let s = Structure { atoms, comment: comment_opt };
        s.validate().with_context(|| format!("invalid structure parsed from {}", path.display()))?;
        structures.push(s);
    }

    if structures.is_empty() {
        bail!("no structures found in XYZ file: {}", path.display());
    }
    Ok(structures)
}

/// Read exactly one structure from an XYZ file.
/// Errors if the file contains 0 structures; if it contains >1, returns the first and warns via Result context.
pub fn read_xyz_single(path: impl AsRef<Path>) -> Result<Structure> {
    let mut v = read_xyz_multi(path)?;
    Ok(v.remove(0))
}

/// Write a single structure to an XYZ file.
pub fn write_xyz_single(path: impl AsRef<Path>, s: &Structure) -> Result<()> {
    let path = path.as_ref();
    s.validate()?;
    let f = File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(f);
    write_xyz_structure(&mut w, s)?;
    w.flush().ok();
    Ok(())
}

/// Write multiple structures to a single multi-XYZ file.
pub fn write_xyz_multi(path: impl AsRef<Path>, structures: &[Structure]) -> Result<()> {
    let path = path.as_ref();
    if structures.is_empty() {
        bail!("write_xyz_multi called with empty structures slice");
    }
    let f = File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(f);

    for s in structures {
        s.validate()?;
        write_xyz_structure(&mut w, s)?;
    }

    w.flush().ok();
    Ok(())
}

/// Write structures as individual files: `{out_dir}/{prefix}{:04}.xyz`
pub fn write_xyz_files(
    out_dir: impl AsRef<Path>,
    prefix: &str,
    structures: &[Structure],
) -> Result<Vec<PathBuf>> {
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output dir: {}", out_dir.display()))?;

    let mut paths = Vec::with_capacity(structures.len());
    for (i, s) in structures.iter().enumerate() {
        let fname = format!("{}{:04}.xyz", prefix, i);
        let p = out_dir.join(fname);
        write_xyz_single(&p, s)?;
        paths.push(p);
    }
    Ok(paths)
}

fn write_xyz_structure<W: Write>(w: &mut W, s: &Structure) -> Result<()> {
    let nat = s.atoms.len();
    writeln!(w, "{}", nat).with_context(|| "failed writing XYZ natoms line")?;

    // Preserve comment if present, otherwise blank comment line.
    if let Some(c) = &s.comment {
        writeln!(w, "{}", c).with_context(|| "failed writing XYZ comment line")?;
    } else {
        writeln!(w).with_context(|| "failed writing XYZ comment line")?;
    }

    // Use consistent, parseable formatting; avoid the invalid "{: .16e}" pattern.
    for a in &s.atoms {
        writeln!(
            w,
            "{} {:.16e} {:.16e} {:.16e}",
            a.symbol,
            a.position.x,
            a.position.y,
            a.position.z
        )
        .with_context(|| "failed writing XYZ atom line")?;
    }
    Ok(())
}

fn parse_xyz_atom_line(line: &str) -> Result<Atom> {
    // Accept common variants:
    // "C 0.0 0.0 0.0"
    // "C   0.0   0.0   0.0  # comment"
    // We ignore trailing tokens.
    let mut it = line.split_whitespace();
    let sym = it.next().context("missing atom symbol")?.to_string();

    let x: f64 = it.next().context("missing x")?.parse().context("bad x")?;
    let y: f64 = it.next().context("missing y")?.parse().context("bad y")?;
    let z: f64 = it.next().context("missing z")?.parse().context("bad z")?;

    Ok(Atom {
        symbol: sym,
        position: Vector3::new(x, y, z),
    })
}

/// Read next non-empty line (skipping lines that are empty/whitespace).
/// Returns number of bytes read; 0 means EOF.
fn read_nonempty_line<R: BufRead>(r: &mut R, buf: &mut String) -> Result<usize> {
    loop {
        buf.clear();
        let n = r.read_line(buf).with_context(|| "failed reading line")?;
        if n == 0 {
            return Ok(0);
        }
        if !buf.trim().is_empty() {
            return Ok(n);
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Geometry helpers                                                           */
/* -------------------------------------------------------------------------- */

pub fn centroid(s: &Structure) -> Vector3<f64> {
    let n = s.atoms.len() as f64;
    let mut sum = Vector3::new(0.0, 0.0, 0.0);
    for a in &s.atoms {
        sum += a.position;
    }
    sum / n
}

pub fn centre_of_mass(s: &Structure) -> Vector3<f64> {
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
        centroid(s)
    }
}

pub fn atomic_mass_approx(sym: &str) -> f64 {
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

pub fn min_interatomic_distance(s: &Structure) -> Option<f64> {
    let n = s.atoms.len();
    if n < 2 {
        return None;
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        let pi = s.atoms[i].position;
        for j in (i + 1)..n {
            let pj = s.atoms[j].position;
            let d = (pi - pj).norm();
            if d < best {
                best = d;
            }
        }
    }
    Some(best)
}

pub fn passes_min_distance(s: &Structure, dmin: f64) -> bool {
    if dmin <= 0.0 {
        return true;
    }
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

/// PCA principal axis (unit) from covariance of coordinates.
/// Defensive against pathological cases.
pub fn principal_axis_pca(s: &Structure) -> Result<Vector3<f64>> {
    s.validate()?;
    let c = centroid(s);

    let mut cov = Matrix3::zeros();
    for a in &s.atoms {
        let x = a.position - c;
        cov += x * x.transpose();
    }

    let eig = SymmetricEigen::new(cov);

    let mut imax = 0usize;
    let mut vmax = eig.eigenvalues[0];
    for i in 1..3 {
        if eig.eigenvalues[i] > vmax {
            vmax = eig.eigenvalues[i];
            imax = i;
        }
    }

    let v = eig.eigenvectors.column(imax).into_owned();
    let n = v.norm();
    if !n.is_finite() || n == 0.0 {
        bail!("PCA axis is ill-defined (norm=0 or non-finite)");
    }
    Ok(v / n)
}