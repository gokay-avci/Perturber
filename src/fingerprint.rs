use anyhow::{Context, Result};
use nalgebra::{DMatrix, SymmetricEigen};

use crate::structure::{Atom, Structure};

const ANGSTROM_TO_BOHR: f64 = 1.889_726_125;

pub trait FingerprintMethod: Send + Sync {
    fn name(&self) -> &'static str;
    fn compute(&self, structure: &Structure) -> Result<Vec<f64>>;
}

pub fn fingerprint_structures(
    structures: &[Structure],
    use_p_orbitals: bool,
    parallel: bool,
) -> Result<Vec<Vec<f64>>> {
    let method = OverlapFingerprint::new(use_p_orbitals);
    compute_all(&method, structures, parallel)
}

pub fn compute_all<M: FingerprintMethod>(
    method: &M,
    structures: &[Structure],
    parallel: bool,
) -> Result<Vec<Vec<f64>>> {
    if structures.is_empty() {
        return Ok(Vec::new());
    }

    if parallel {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let out: Result<Vec<Vec<f64>>> = structures.par_iter().map(|s| method.compute(s)).collect();
            return out.with_context(|| format!("failed computing fingerprints using {}", method.name()));
        }
        #[cfg(not(feature = "parallel"))]
        {
            return compute_all(method, structures, false);
        }
    }

    let mut fps = Vec::with_capacity(structures.len());
    for s in structures {
        fps.push(method.compute(s)?);
    }
    Ok(fps)
}

#[derive(Debug, Clone)]
pub struct OverlapFingerprint {
    include_p: bool,
}

impl OverlapFingerprint {
    pub fn new(include_p_orbitals: bool) -> Self {
        Self { include_p: include_p_orbitals }
    }
}

impl FingerprintMethod for OverlapFingerprint {
    fn name(&self) -> &'static str {
        "overlap-matrix"
    }

    fn compute(&self, structure: &Structure) -> Result<Vec<f64>> {
        if structure.atoms.is_empty() {
            return Ok(Vec::new());
        }

        let nat = structure.atoms.len();
        let atoms = preprocess_atoms(&structure.atoms);
        let layout = if self.include_p {
            BasisLayout::sp(nat)
        } else {
            BasisLayout::s(nat)
        };

        let mut om = DMatrix::<f64>::zeros(layout.dim(), layout.dim());

        fill_ss(&atoms, &layout, &mut om);

        if self.include_p {
            fill_sp_and_ps(&atoms, &layout, &mut om);
            fill_pp(&atoms, &layout, &mut om);
        }

        for r in 0..om.nrows() {
            for c in (r + 1)..om.ncols() {
                let v = 0.5 * (om[(r, c)] + om[(c, r)]);
                om[(r, c)] = v;
                om[(c, r)] = v;
            }
        }

        let eig = SymmetricEigen::new(om);
        let mut vals = eig.eigenvalues.as_slice().to_vec();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Ok(vals)
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum Orbital {
    S,
    Px,
    Py,
    Pz,
}

#[derive(Debug, Clone)]
struct BasisLayout {
    nat: usize,
    include_p: bool,
}

impl BasisLayout {
    fn s(nat: usize) -> Self {
        Self { nat, include_p: false }
    }

    fn sp(nat: usize) -> Self {
        Self { nat, include_p: true }
    }

    fn dim(&self) -> usize {
        if self.include_p { self.nat * 4 } else { self.nat }
    }

    fn idx(&self, atom: usize, orb: Orbital) -> usize {
        match orb {
            Orbital::S => atom,
            Orbital::Px => self.nat + 3 * atom + 0,
            Orbital::Py => self.nat + 3 * atom + 1,
            Orbital::Pz => self.nat + 3 * atom + 2,
        }
    }
}

#[derive(Debug, Copy, Clone)]
struct AtomData {
    pos: [f64; 3],
    rcov: f64,
}

fn preprocess_atoms(atoms: &[Atom]) -> Vec<AtomData> {
    atoms
        .iter()
        .map(|a| AtomData {
            pos: (a.position * ANGSTROM_TO_BOHR).into(),
            rcov: covalent_radius_bohr(&a.symbol).unwrap_or(1.0),
        })
        .collect()
}

fn covalent_radius_bohr(symbol: &str) -> Option<f64> {
    match symbol.trim() {
        "LJ" => Some(1.00),
        "H" => Some(0.75),
        "He" => Some(0.75),
        "Li" => Some(3.40),
        "Be" => Some(2.30),
        "B" => Some(1.55),
        "C" => Some(1.45),
        "N" => Some(1.42),
        "O" => Some(1.38),
        "F" => Some(1.35),
        "Ne" => Some(1.35),
        "Na" => Some(3.40),
        "Mg" => Some(2.65),
        "Al" => Some(2.23),
        "Si" => Some(2.09),
        "P" => Some(2.00),
        "S" => Some(1.92),
        "Cl" => Some(1.87),
        "Ar" => Some(1.80),
        "K" => Some(4.00),
        "Ca" => Some(3.80),
        "Sc" => Some(2.70),
        "Ti" => Some(2.70),
        "V" => Some(2.60),
        "Cr" => Some(2.60),
        "Mn" => Some(2.50),
        "Fe" => Some(2.50),
        "Co" => Some(2.40),
        "Ni" => Some(2.30),
        "Cu" => Some(2.80),
        "Zn" => Some(2.70),
        "Ga" => Some(2.40),
        "Ge" => Some(2.40),
        "As" => Some(2.30),
        "Se" => Some(2.30),
        "Br" => Some(2.20),
        "Kr" => Some(2.20),
        "Rb" => Some(4.50),
        "Sr" => Some(4.00),
        "Y" => Some(3.50),
        "Zr" => Some(3.00),
        "Nb" => Some(2.92),
        "Mo" => Some(2.83),
        "Tc" => Some(2.75),
        "Ru" => Some(2.67),
        "Rh" => Some(2.58),
        "Pd" => Some(2.50),
        "Ag" => Some(2.90),
        "Cd" => Some(2.80),
        "In" => Some(2.70),
        "Sn" => Some(2.66),
        "Sb" => Some(2.66),
        "Te" => Some(2.53),
        "I" => Some(2.50),
        "Xe" => Some(2.50),
        "Cs" => Some(4.50),
        "Ba" => Some(4.00),
        "La" => Some(3.50),
        "Ce" => Some(3.50),
        "Pr" => Some(3.44),
        "Nd" => Some(3.38),
        "Pm" => Some(3.33),
        "Sm" => Some(3.27),
        "Eu" => Some(3.21),
        "Gd" => Some(3.15),
        "Tb" => Some(3.09),
        "Dy" => Some(3.03),
        "Ho" => Some(2.97),
        "Er" => Some(2.92),
        "Tm" => Some(2.92),
        "Yb" => Some(2.80),
        "Lu" => Some(2.80),
        "Hf" => Some(2.90),
        "Ta" => Some(3.10),
        "W" => Some(2.60),
        "Re" => Some(2.60),
        "Os" => Some(2.50),
        "Ir" => Some(2.60),
        "Pt" => Some(2.60),
        "Au" => Some(4.00),
        "Hg" => Some(3.20),
        "Tl" => Some(3.20),
        "Pb" => Some(3.30),
        "Bi" => Some(2.90),
        "Po" => Some(2.80),
        "At" => Some(2.60),
        "Rn" => Some(2.60),
        _ => None,
    }
}

#[inline]
fn delta(a: &AtomData, b: &AtomData) -> ([f64; 3], f64) {
    let dx = b.pos[0] - a.pos[0];
    let dy = b.pos[1] - a.pos[1];
    let dz = b.pos[2] - a.pos[2];
    let d2 = dx * dx + dy * dy + dz * dz;
    ([dx, dy, dz], d2)
}

#[inline]
fn s_overlap_base(ai: &AtomData, aj: &AtomData, d2: f64) -> (f64, f64) {
    let denom = ai.rcov * ai.rcov + aj.rcov * aj.rcov;
    let r = 0.5 / denom;
    let factor = (4.0 * r * (ai.rcov * aj.rcov)).sqrt();
    let s = factor.powi(3) * (-d2 * r).exp();
    (r, s)
}

fn fill_ss(atoms: &[AtomData], layout: &BasisLayout, om: &mut DMatrix<f64>) {
    let nat = atoms.len();
    for i in 0..nat {
        for j in i..nat {
            let (_, d2) = delta(&atoms[i], &atoms[j]);
            let (_, s) = s_overlap_base(&atoms[i], &atoms[j], d2);
            let ii = layout.idx(i, Orbital::S);
            let jj = layout.idx(j, Orbital::S);
            add_sym(om, ii, jj, s);
        }
    }
}

fn fill_sp_and_ps(atoms: &[AtomData], layout: &BasisLayout, om: &mut DMatrix<f64>) {
    let nat = atoms.len();
    let sqrt8 = 8.0f64.sqrt();

    for i in 0..nat {
        for j in 0..nat {
            if i == j {
                continue;
            }

            let (dvec, d2) = delta(&atoms[i], &atoms[j]);
            let (r, sji) = s_overlap_base(&atoms[i], &atoms[j], d2);

            let tj = sqrt8 * atoms[j].rcov * r * sji;
            let si = layout.idx(i, Orbital::S);

            add_sym(om, layout.idx(j, Orbital::Px), si, tj * dvec[0]);
            add_sym(om, layout.idx(j, Orbital::Py), si, tj * dvec[1]);
            add_sym(om, layout.idx(j, Orbital::Pz), si, tj * dvec[2]);

            let ti = -sqrt8 * atoms[i].rcov * r * sji;
            let sj = layout.idx(j, Orbital::S);

            add_sym(om, layout.idx(i, Orbital::Px), sj, ti * dvec[0]);
            add_sym(om, layout.idx(i, Orbital::Py), sj, ti * dvec[1]);
            add_sym(om, layout.idx(i, Orbital::Pz), sj, ti * dvec[2]);
        }
    }
}

fn fill_pp(atoms: &[AtomData], layout: &BasisLayout, om: &mut DMatrix<f64>) {
    let nat = atoms.len();

    for i in 0..nat {
        for j in i..nat {
            let (dvec, d2) = delta(&atoms[i], &atoms[j]);
            let (r, sji) = s_overlap_base(&atoms[i], &atoms[j], d2);

            let tt = -8.0 * atoms[i].rcov * atoms[j].rcov * r * r * sji;

            let dx = dvec[0];
            let dy = dvec[1];
            let dz = dvec[2];

            let half_over_r = 0.5 / r;

            let ix = layout.idx(i, Orbital::Px);
            let iy = layout.idx(i, Orbital::Py);
            let iz = layout.idx(i, Orbital::Pz);

            let jx = layout.idx(j, Orbital::Px);
            let jy = layout.idx(j, Orbital::Py);
            let jz = layout.idx(j, Orbital::Pz);

            let v_xx = tt * (dx * dx - half_over_r);
            let v_yy = tt * (dy * dy - half_over_r);
            let v_zz = tt * (dz * dz - half_over_r);

            let v_xy = tt * (dx * dy);
            let v_xz = tt * (dx * dz);
            let v_yz = tt * (dy * dz);

            add_sym(om, jx, ix, v_xx);
            add_sym(om, jx, iy, v_xy);
            add_sym(om, jx, iz, v_xz);

            add_sym(om, jy, ix, v_xy);
            add_sym(om, jy, iy, v_yy);
            add_sym(om, jy, iz, v_yz);

            add_sym(om, jz, ix, v_xz);
            add_sym(om, jz, iy, v_yz);
            add_sym(om, jz, iz, v_zz);
        }
    }
}

#[inline]
fn add_sym(om: &mut DMatrix<f64>, r: usize, c: usize, v: f64) {
    om[(r, c)] += v;
    if r != c {
        om[(c, r)] += v;
    }
}