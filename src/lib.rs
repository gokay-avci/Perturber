//! Library entrypoint for `fingerprint_tool`.
//!
//! This crate provides:
//! - Structure IO and geometry utilities
//! - Overlap-matrix fingerprints
//! - Distance metrics
//! - Duplicate elimination heuristics
//! - (NEW) Stochastic perturbation generation for nanoclusters

pub mod structure;
pub mod fingerprint;
pub mod distance;
pub mod eliminate;

// New modules for the Phase-1 CLI + perturbation feature.
pub mod cli;
pub mod perturb;

// Re-export the most commonly used types for ergonomic downstream use.
pub use structure::{Atom, Structure};