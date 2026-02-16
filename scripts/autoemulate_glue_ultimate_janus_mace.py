#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Hard deps for this pipeline:
#   pip install autoemulate torch numpy pandas matplotlib ase janus-core
import torch
import matplotlib.pyplot as plt
from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write

from autoemulate import AutoEmulate


# -----------------------------
# Logging / telemetry utilities
# -----------------------------

def setup_logger(verbose: bool) -> logging.Logger:
    logger = logging.getLogger("nanocluster-ae")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    handler.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def summary_stats(x: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return {"n": 0.0}
    return {
        "n": float(arr.size),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr, ddof=0)),
    }


# -----------------------------
# Nanocluster perturbation
# -----------------------------

@dataclass(frozen=True)
class PerturbSpec:
    sigma: float
    max_disp: float  # Angstrom
    distribution: str  # "normal" | "skew_normal"
    skew_alpha: float  # only for skew_normal
    seed: int


def _skew_normal(rng: np.random.Generator, size: Tuple[int, ...], alpha: float) -> np.ndarray:
    """
    Azzalini skew-normal:
      delta = alpha / sqrt(1 + alpha^2)
      u0, v ~ N(0,1)
      z = delta*|u0| + sqrt(1-delta^2)*v
    """
    if alpha == 0.0:
        return rng.normal(size=size)
    delta = alpha / math.sqrt(1.0 + alpha * alpha)
    u0 = rng.normal(size=size)
    v = rng.normal(size=size)
    return delta * np.abs(u0) + math.sqrt(max(0.0, 1.0 - delta * delta)) * v


def perturb_atoms(base: Atoms, spec: PerturbSpec) -> Atoms:
    rng = np.random.default_rng(spec.seed)
    pos = base.get_positions().astype(float, copy=True)  # Angstrom
    n, _ = pos.shape

    if spec.distribution == "normal":
        disp = rng.normal(loc=0.0, scale=spec.sigma, size=(n, 3))
    elif spec.distribution == "skew_normal":
        disp = _skew_normal(rng, size=(n, 3), alpha=spec.skew_alpha) * spec.sigma
    else:
        raise ValueError(f"Unknown distribution: {spec.distribution}")

    # Per-atom clip to max_disp (norm-based)
    norms = np.linalg.norm(disp, axis=1) + 1e-15
    scale = np.minimum(1.0, spec.max_disp / norms)
    disp = disp * scale[:, None]

    out = base.copy()
    out.set_positions(pos + disp)
    return out


def drms(base: Atoms, other: Atoms) -> float:
    a = base.get_positions()
    b = other.get_positions()
    if a.shape != b.shape:
        raise ValueError("drms requires same number of atoms in same order")
    d = a - b
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


# -----------------------------
# Energy evaluation via janus-core
# -----------------------------

@dataclass
class JanusConfig:
    arch: str          # e.g. "mace_mp" or "mace"
    model: str         # e.g. "small" or a local model path
    device: str        # "cpu" | "cuda" | "mps"
    dtype: str         # "float32" | "float64"
    prefer_python: bool
    janus_bin: str     # "janus" (CLI) path/name
    workdir: Path


class JanusEnergyEvaluator:
    """
    Robust energy evaluator:
      1) Try janus-core python API with a *reused* ASE calculator if possible
      2) Fallback: janus singlepoint CLI and parse the output xyz/extxyz
    """

    def __init__(self, cfg: JanusConfig, logger: logging.Logger):
        self.cfg = cfg
        self.log = logger
        self._calculator = None
        self._python_ok = False
        self._init_python_backend_if_possible()

    def _init_python_backend_if_possible(self) -> None:
        if not self.cfg.prefer_python:
            return
        try:
            # Try to reuse the calculator (fast path).
            from janus_core.helpers.mlip_calculators import choose_calculator  # type: ignore

            kwargs = {}
            # janus-core uses ASE heavily; dtype is typically via calc kwargs
            # (exact kwargs depend on MLIP; safe to pass as "default_dtype" where supported)
            kwargs["default_dtype"] = self.cfg.dtype

            calc, version, model_label = choose_calculator(  # type: ignore
                arch=self.cfg.arch,
                device=self.cfg.device,
                model=self.cfg.model,
                **kwargs,
            )
            self._calculator = calc
            self._python_ok = True
            self.log.info(
                f"janus-core python backend: choose_calculator ok | arch={self.cfg.arch} "
                f"model={model_label} device={self.cfg.device} version={version}"
            )
            return
        except Exception as e:
            self.log.warning(f"janus-core choose_calculator unavailable/failed ({e!r}); will try SinglePoint API.")
        try:
            # Fallback python API: SinglePoint (may reload calculator per call, but works).
            import janus_core  # noqa: F401
            self._python_ok = True
            self._calculator = None
            self.log.info("janus-core python backend: SinglePoint fallback enabled.")
        except Exception as e:
            self._python_ok = False
            self._calculator = None
            self.log.warning(f"janus-core python backend disabled ({e!r}); will use janus CLI fallback.")

    def energy_ev(self, atoms: Atoms, label: str) -> float:
        """
        Returns potential energy in eV.
        """
        if self._python_ok:
            try:
                return self._energy_ev_python(atoms)
            except Exception as e:
                self.log.warning(f"[{label}] janus python energy failed ({e!r}); falling back to CLI.")
        return self._energy_ev_cli(atoms, label=label)

    def _energy_ev_python(self, atoms: Atoms) -> float:
        # Fast path: reused ASE calculator
        if self._calculator is not None:
            a = atoms.copy()
            a.calc = self._calculator
            e = a.get_potential_energy()  # eV (ASE convention)
            return float(e)

        # Slow-but-robust path: SinglePoint
        from janus_core.calculations.single_point import SinglePoint  # type: ignore

        # SinglePoint accepts struct=Atoms directly per docs
        sp = SinglePoint(
            struct=atoms,
            arch=self.cfg.arch,
            device=self.cfg.device,
            model=self.cfg.model,
            calc_kwargs={"default_dtype": self.cfg.dtype},
            properties=("energy",),
        )
        results = sp.run()

        # janus-core typically labels energy in results dict and/or atoms.info
        # Keep it defensive:
        if isinstance(results, dict):
            for k in ("energy", f"{self.cfg.arch}_energy"):
                if k in results:
                    return float(results[k])
        # Try atoms.info (may be set by calculators)
        for k in ("energy", f"{self.cfg.arch}_energy"):
            if k in atoms.info:
                return float(atoms.info[k])

        raise RuntimeError("janus-core SinglePoint returned no accessible energy key")

    def _energy_ev_cli(self, atoms: Atoms, label: str) -> float:
        """
        CLI fallback:
          - write atoms to a temp xyz
          - run: janus singlepoint --struct tmp.xyz --arch ... --model ...
          - parse the output results xyz to get energy
        """
        if shutil.which(self.cfg.janus_bin) is None:
            raise RuntimeError(
                f"janus CLI not found ({self.cfg.janus_bin}). "
                "Install janus-core CLI or set --janus-bin."
            )

        wd = self.cfg.workdir
        wd.mkdir(parents=True, exist_ok=True)
        in_path = wd / f"{label}.xyz"
        out_path = wd / f"{label}-results.xyz"
        log_path = wd / f"{label}.log"

        ase_write(str(in_path), atoms, format="xyz")

        cmd = [
            self.cfg.janus_bin,
            "singlepoint",
            "--struct",
            str(in_path),
            "--arch",
            self.cfg.arch,
            "--model",
            str(self.cfg.model),
            "--properties",
            "energy",
            "--out",
            str(out_path),
            "--log",
            str(log_path),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(
                "janus CLI singlepoint failed\n"
                f"cmd: {' '.join(cmd)}\n"
                f"stdout:\n{p.stdout}\n"
                f"stderr:\n{p.stderr}\n"
            )

        # Parse output extxyz/xyz
        out_atoms = ase_read(str(out_path))
        # janus-core typically stores arch-labelled energy keys too
        for k in (f"{self.cfg.arch}_energy", "energy"):
            if k in out_atoms.info:
                return float(out_atoms.info[k])

        # Last resort: if calculator wrote a SinglePointCalculator,
        # ASE may store energy under calculator results (rare here).
        try:
            e = out_atoms.get_potential_energy()
            return float(e)
        except Exception:
            pass

        raise RuntimeError(f"Could not find energy in {out_path} info dict.")


# -----------------------------
# AutoEmulate helpers (UQ-safe)
# -----------------------------

def to_tensorlike(X: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # AutoEmulate checks for TensorLike; numpy arrays will error (as you saw).
    return torch.as_tensor(X, dtype=dtype)


def extract_mean_std(pred: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    AutoEmulate model.predict(X) can return:
      - torch.Tensor
      - numpy array
      - torch.distributions.Distribution (e.g. Independent) with .mean/.stddev
    We normalise into numpy arrays.
    """
    # Distribution-like
    if hasattr(pred, "mean"):
        mu = pred.mean
        if torch.is_tensor(mu):
            mu_np = mu.detach().cpu().numpy()
        else:
            mu_np = np.asarray(mu)
        std_np = None
        if hasattr(pred, "stddev"):
            sd = pred.stddev
            std_np = sd.detach().cpu().numpy() if torch.is_tensor(sd) else np.asarray(sd)
        elif hasattr(pred, "variance"):
            var = pred.variance
            var_np = var.detach().cpu().numpy() if torch.is_tensor(var) else np.asarray(var)
            std_np = np.sqrt(np.maximum(var_np, 0.0))
        return mu_np, std_np

    # torch.Tensor
    if torch.is_tensor(pred):
        return pred.detach().cpu().numpy(), None

    # numpy-like
    return np.asarray(pred), None


# -----------------------------
# Dataset generation
# -----------------------------

@dataclass
class DatasetConfig:
    sigmas: np.ndarray
    n_repeats: int
    max_disp: float
    distribution: str
    skew_alpha: float
    seed: int
    out_dir: Path


def generate_dataset(
    base: Atoms,
    ds_cfg: DatasetConfig,
    energy_eval: JanusEnergyEvaluator,
    logger: logging.Logger,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    t0 = time.time()

    X_rows: List[List[float]] = []
    Y_rows: List[List[float]] = []
    rows: List[Dict[str, Any]] = []

    energies_all: List[float] = []
    drms_all: List[float] = []

    n_fail = 0
    n_calls = 0
    t_pert = 0.0
    t_energy = 0.0

    for i, sigma in enumerate(ds_cfg.sigmas):
        # For each sigma, we run n_repeats stochastic samples and aggregate.
        e_vals: List[float] = []
        d_vals: List[float] = []

        for r in range(ds_cfg.n_repeats):
            spec = PerturbSpec(
                sigma=float(sigma),
                max_disp=float(ds_cfg.max_disp),
                distribution=ds_cfg.distribution,
                skew_alpha=float(ds_cfg.skew_alpha),
                seed=int(ds_cfg.seed + 1_000_000 * i + r),
            )

            t1 = time.time()
            pert = perturb_atoms(base, spec)
            d = drms(base, pert)
            t_pert += time.time() - t1

            label = f"s{i:04d}_r{r:04d}"
            t2 = time.time()
            try:
                e = energy_eval.energy_ev(pert, label=label)
                n_calls += 1
            except Exception as exc:
                n_fail += 1
                logger.warning(f"Energy failed at sigma={sigma:.6g} repeat={r}: {exc!r}")
                continue
            finally:
                t_energy += time.time() - t2

            e_vals.append(float(e))
            d_vals.append(float(d))

            energies_all.append(float(e))
            drms_all.append(float(d))

            rows.append(
                {
                    "sigma": float(sigma),
                    "repeat": int(r),
                    "energy_ev": float(e),
                    "drms": float(d),
                    "dist": ds_cfg.distribution,
                    "skew_alpha": float(ds_cfg.skew_alpha),
                }
            )

        if len(e_vals) == 0:
            # Keep dataset shape consistent: skip this sigma point
            continue

        # Aggregate into emulator training rows:
        # X: sigma
        # Y: mean energy, mean drms, and a "stability proxy" (fraction below a drms threshold)
        e_mean = float(np.mean(e_vals))
        d_mean = float(np.mean(d_vals))
        stable_frac = float(np.mean(np.asarray(d_vals) <= (0.10)))  # example threshold (Å)

        X_rows.append([float(sigma)])
        Y_rows.append([e_mean, d_mean, stable_frac])

    X = np.asarray(X_rows, dtype=float)
    Y = np.asarray(Y_rows, dtype=float)

    df = pd.DataFrame(rows)

    telemetry = {
        "wall_s": time.time() - t0,
        "n_sim_calls": int(n_calls),
        "n_fail": int(n_fail),
        "timing": {
            "perturb_s": float(t_pert),
            "energy_s": float(t_energy),
            "total_sim_s": float(t_pert + t_energy),
        },
        "energy_ev": summary_stats(energies_all),
        "drms": summary_stats(drms_all),
        "dataset": {
            "n_sigma_rows": int(X.shape[0]),
            "n_outputs": int(Y.shape[1]) if Y.ndim == 2 else 1,
            "outputs": ["energy_ev_mean", "drms_mean", "stable_frac"],
        },
    }

    ds_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(ds_cfg.out_dir / "X.npy", X)
    np.save(ds_cfg.out_dir / "Y.npy", Y)
    df.to_csv(ds_cfg.out_dir / "dataset.csv", index=False)

    return X, Y, df, telemetry


# -----------------------------
# Plotting
# -----------------------------

def plot_1d_gp(
    out_path: Path,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_grid: np.ndarray,
    mu: np.ndarray,
    std: Optional[np.ndarray],
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    plt.figure()
    plt.scatter(X_train[:, 0], y_train, label="train")
    plt.plot(X_grid[:, 0], mu.squeeze(), label="GP mean")
    if std is not None:
        lo = (mu.squeeze() - 1.96 * std.squeeze())
        hi = (mu.squeeze() + 1.96 * std.squeeze())
        plt.fill_between(X_grid[:, 0], lo, hi, alpha=0.2, label="95% CI")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------
# Main
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Nanocluster perturb → janus-core MACE energy → AutoEmulate (GaussianProcessMatern32) + UQ + plots"
    )

    p.add_argument("--base", type=str, required=True, help="Base nanocluster structure (xyz/cif/etc readable by ASE)")
    p.add_argument("--out", type=str, default="ae_runs/run_001", help="Output directory")

    # Dataset sampling
    p.add_argument("--sigma-min", type=float, default=0.02, help="Min sigma (Å)")
    p.add_argument("--sigma-max", type=float, default=0.20, help="Max sigma (Å)")
    p.add_argument("--n-sigma", type=int, default=25, help="Number of sigma points")
    p.add_argument("--n-repeats", type=int, default=16, help="Stochastic repeats per sigma")
    p.add_argument("--max-disp", type=float, default=0.25, help="Max displacement per atom (Å)")
    p.add_argument("--dist", type=str, default="normal", choices=["normal", "skew_normal"])
    p.add_argument("--skew-alpha", type=float, default=0.0, help="Skew alpha for skew_normal")
    p.add_argument("--seed", type=int, default=7)

    # janus-core / MACE
    p.add_argument("--arch", type=str, default="mace_mp", help="janus-core MLIP arch (e.g. mace_mp, mace)")
    p.add_argument("--model", type=str, default="small", help="Model label or path (e.g. small, medium, /path/to/model)")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--dtype", type=str, default="float64", choices=["float32", "float64"])
    p.add_argument("--prefer-python", action="store_true", help="Prefer janus-core python API (recommended)")
    p.add_argument("--janus-bin", type=str, default="janus", help="janus CLI binary name/path (fallback)")

    # AutoEmulate
    p.add_argument("--ae-log-level", type=str, default="info",
                   choices=["progress_bar", "debug", "info", "warning", "error", "critical"])
    p.add_argument("--grid", type=int, default=200, help="Grid points for 1D plots")

    # General
    p.add_argument("--verbose", action="store_true")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(args.verbose)
    logger.info(f"Loading base structure: {args.base}")
    base = ase_read(args.base)

    # Workdir for janus CLI outputs if needed
    janus_work = out_dir / "janus_work"
    janus_cfg = JanusConfig(
        arch=args.arch,
        model=args.model,
        device=args.device,
        dtype=args.dtype,
        prefer_python=bool(args.prefer_python),
        janus_bin=args.janus_bin,
        workdir=janus_work,
    )
    energy_eval = JanusEnergyEvaluator(janus_cfg, logger=logger)

    sigmas = np.linspace(args.sigma_min, args.sigma_max, args.n_sigma, dtype=float)
    logger.info(f"Sampling {args.n_sigma} design points in 1 dimensions: ['sigma']")

    ds_cfg = DatasetConfig(
        sigmas=sigmas,
        n_repeats=int(args.n_repeats),
        max_disp=float(args.max_disp),
        distribution=str(args.dist),
        skew_alpha=float(args.skew_alpha),
        seed=int(args.seed),
        out_dir=out_dir,
    )

    # 1) Dataset generation
    X, Y, df, telemetry = generate_dataset(base, ds_cfg, energy_eval, logger)
    logger.info(f"Dataset generation done in {telemetry['wall_s']:.2f}s. Telemetry:\n{json.dumps(telemetry, indent=2)}")
    logger.info("Saved X.npy, Y.npy, dataset.csv")

    if X.shape[0] < 5:
        raise RuntimeError("Too few successful sigma rows to fit an emulator. Increase repeats or relax settings.")

    # 2) Fit AutoEmulate forcing GaussianProcessMatern32 only
    # AutoEmulate expects torch tensors (numpy will raise ValueError as you saw).   [oai_citation:2‡Alan Turing Institute](https://alan-turing-institute.github.io/autoemulate/tutorials/emulation/01_quickstart.html)
    X_t = to_tensorlike(X, dtype=torch.float32)
    Y_t = to_tensorlike(Y, dtype=torch.float32)

    forced_models = ["GaussianProcessMatern32"]
    logger.info(f"Fitting AutoEmulate with forced models={forced_models}; metric=r2 (AE default)")
    t_fit = time.time()
    ae = AutoEmulate(X_t, Y_t, models=forced_models, log_level=args.ae_log_level)  #  [oai_citation:3‡Alan Turing Institute](https://alan-turing-institute.github.io/autoemulate/tutorials/emulation/01_quickstart.html)
    best = ae.best_result()  # default metric r2_test
    dt_fit = time.time() - t_fit
    logger.info(f"Fit done in {dt_fit:.2f}s. Best forced model: {getattr(best.model, 'untransformed_model_name', type(best.model).__name__)}")

    # 3) Predict with UQ (safe for tensors / distributions)
    model = best.model
    X_grid = np.linspace(float(np.min(X[:, 0])), float(np.max(X[:, 0])), args.grid, dtype=float).reshape(-1, 1)
    X_grid_t = to_tensorlike(X_grid, dtype=torch.float32)

    pred = model.predict(X_grid_t)  # may be Tensor OR Distribution-like
    mu, std = extract_mean_std(pred)

    # Multioutput: pick output 0 for energy_mean, output 1 for drms_mean, output 2 for stable_frac
    mu = np.asarray(mu)
    if mu.ndim == 1:
        mu = mu[:, None]
    if std is not None:
        std = np.asarray(std)
        if std.ndim == 1:
            std = std[:, None]

    # Save predictions
    pred_df = pd.DataFrame(
        {
            "sigma": X_grid[:, 0],
            "energy_ev_mean_mu": mu[:, 0],
            "drms_mean_mu": mu[:, 1] if mu.shape[1] > 1 else np.nan,
            "stable_frac_mu": mu[:, 2] if mu.shape[1] > 2 else np.nan,
            "energy_ev_mean_std": std[:, 0] if std is not None else np.nan,
        }
    )
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    logger.info("Saved predictions.csv")

    # 4) Fancy plots (easy to communicate)
    plot_1d_gp(
        out_path=out_dir / "plot_energy_vs_sigma.png",
        X_train=X,
        y_train=Y[:, 0],
        X_grid=X_grid,
        mu=mu[:, 0],
        std=(std[:, 0] if std is not None else None),
        title="Emulated mean energy vs sigma (janus-core MACE)",
        xlabel="sigma (Å)",
        ylabel="mean energy (eV)",
    )
    logger.info("Saved plot_energy_vs_sigma.png")

    # Optional extra plot: drms
    if Y.shape[1] > 1:
        plot_1d_gp(
            out_path=out_dir / "plot_drms_vs_sigma.png",
            X_train=X,
            y_train=Y[:, 1],
            X_grid=X_grid,
            mu=mu[:, 1],
            std=(std[:, 1] if (std is not None and std.shape[1] > 1) else None),
            title="Emulated mean dRMS vs sigma",
            xlabel="sigma (Å)",
            ylabel="mean dRMS (Å)",
        )
        logger.info("Saved plot_drms_vs_sigma.png")

    # 5) Write a compact run summary JSON
    run_summary = {
        "base": str(Path(args.base).resolve()),
        "out_dir": str(out_dir.resolve()),
        "janus": {
            "arch": args.arch,
            "model": args.model,
            "device": args.device,
            "dtype": args.dtype,
            "prefer_python": bool(args.prefer_python),
        },
        "dataset": telemetry["dataset"],
        "telemetry": telemetry,
        "autoemulate": {
            "forced_models": forced_models,
            "best_model_name": getattr(best.model, "untransformed_model_name", type(best.model).__name__),
            "fit_wall_s": float(dt_fit),
        },
        "artifacts": {
            "X_npy": "X.npy",
            "Y_npy": "Y.npy",
            "dataset_csv": "dataset.csv",
            "predictions_csv": "predictions.csv",
            "plot_energy_vs_sigma": "plot_energy_vs_sigma.png",
            "plot_drms_vs_sigma": "plot_drms_vs_sigma.png" if Y.shape[1] > 1 else None,
        },
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    logger.info("Saved run_summary.json")
    logger.info("Done.")


if __name__ == "__main__":
    main()