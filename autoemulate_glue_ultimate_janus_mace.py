#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase import Atoms
from autoemulate import AutoEmulate


def setup_logger(verbose: bool, out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("nanocluster-ae")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "run.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)
    logger.propagate = False
    return logger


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


@dataclass(frozen=True)
class PerturbSpec:
    sigma: float
    max_disp: float
    distribution: str
    skew_alpha: float
    seed: int


def skew_normal(rng: np.random.Generator, size: Tuple[int, ...], alpha: float) -> np.ndarray:
    if alpha == 0.0:
        return rng.normal(size=size)
    delta = alpha / math.sqrt(1.0 + alpha * alpha)
    u0 = rng.normal(size=size)
    v = rng.normal(size=size)
    return delta * np.abs(u0) + math.sqrt(max(0.0, 1.0 - delta * delta)) * v


def perturb_atoms(base: Atoms, spec: PerturbSpec) -> Atoms:
    rng = np.random.default_rng(spec.seed)
    pos = base.get_positions().astype(float, copy=True)
    n = pos.shape[0]
    if spec.distribution == "normal":
        disp = rng.normal(loc=0.0, scale=spec.sigma, size=(n, 3))
    elif spec.distribution == "skew_normal":
        disp = skew_normal(rng, size=(n, 3), alpha=spec.skew_alpha) * spec.sigma
    else:
        raise ValueError(f"Unknown distribution: {spec.distribution}")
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


@dataclass
class JanusConfig:
    arch: str
    model: str
    device: str
    dtype: str
    prefer_python: bool
    janus_bin: str
    workdir: Path


class JanusEnergyEvaluator:
    def __init__(self, cfg: JanusConfig, logger: logging.Logger):
        self.cfg = cfg
        self.log = logger
        self._calculator = None
        self._python_ok = False
        self._python_mode = "none"
        self._init_python_backend()

    def _init_python_backend(self) -> None:
        if not self.cfg.prefer_python:
            self._python_ok = False
            self._python_mode = "none"
            return
        try:
            from janus_core.helpers.mlip_calculators import choose_calculator  # type: ignore

            calc, version, model_label = choose_calculator(  # type: ignore
                arch=self.cfg.arch,
                device=self.cfg.device,
                model=self.cfg.model,
                default_dtype=self.cfg.dtype,
            )
            self._calculator = calc
            self._python_ok = True
            self._python_mode = "calculator"
            self.log.info(
                f"janus-core python: calculator ok | arch={self.cfg.arch} model={model_label} device={self.cfg.device} version={version} dtype={self.cfg.dtype}"
            )
            return
        except Exception as e:
            self.log.warning(f"janus-core python: choose_calculator failed ({e!r}); trying SinglePoint.")
        try:
            import janus_core  # noqa: F401
            self._python_ok = True
            self._python_mode = "singlepoint"
            self.log.info(f"janus-core python: SinglePoint fallback enabled | arch={self.cfg.arch} device={self.cfg.device} dtype={self.cfg.dtype}")
        except Exception as e:
            self._python_ok = False
            self._python_mode = "none"
            self.log.warning(f"janus-core python unavailable ({e!r}); will use janus CLI fallback.")

    def energy_ev(self, atoms: Atoms, label: str) -> float:
        if self._python_ok:
            try:
                return self._energy_ev_python(atoms)
            except Exception as e:
                self.log.warning(f"[{label}] janus python energy failed ({e!r}); falling back to CLI.")
        return self._energy_ev_cli(atoms, label=label)

    def _energy_ev_python(self, atoms: Atoms) -> float:
        if self._python_mode == "calculator" and self._calculator is not None:
            a = atoms.copy()
            a.calc = self._calculator
            return float(a.get_potential_energy())
        from janus_core.calculations.single_point import SinglePoint  # type: ignore

        sp = SinglePoint(
            struct=atoms,
            arch=self.cfg.arch,
            device=self.cfg.device,
            model=self.cfg.model,
            calc_kwargs={"default_dtype": self.cfg.dtype},
            properties=("energy",),
        )
        results = sp.run()
        if isinstance(results, dict):
            for k in ("energy", f"{self.cfg.arch}_energy", "energy_ev"):
                if k in results:
                    return float(results[k])
        for k in ("energy", f"{self.cfg.arch}_energy", "energy_ev"):
            if k in atoms.info:
                return float(atoms.info[k])
        raise RuntimeError("janus-core SinglePoint returned no accessible energy key")

    def _energy_ev_cli(self, atoms: Atoms, label: str) -> float:
        if shutil.which(self.cfg.janus_bin) is None:
            raise RuntimeError(f"janus CLI not found: {self.cfg.janus_bin}")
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
        out_atoms = ase_read(str(out_path))
        for k in (f"{self.cfg.arch}_energy", "energy", "energy_ev"):
            if k in out_atoms.info:
                return float(out_atoms.info[k])
        try:
            return float(out_atoms.get_potential_energy())
        except Exception:
            raise RuntimeError(f"Could not find energy in {out_path}.")


def to_tensorlike(X: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(X, dtype=dtype)


def extract_mean_std(pred: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if hasattr(pred, "mean"):
        mu = pred.mean
        mu_np = mu.detach().cpu().numpy() if torch.is_tensor(mu) else np.asarray(mu)
        std_np = None
        if hasattr(pred, "stddev") and pred.stddev is not None:
            sd = pred.stddev
            std_np = sd.detach().cpu().numpy() if torch.is_tensor(sd) else np.asarray(sd)
        elif hasattr(pred, "variance") and pred.variance is not None:
            var = pred.variance
            var_np = var.detach().cpu().numpy() if torch.is_tensor(var) else np.asarray(var)
            std_np = np.sqrt(np.maximum(var_np, 0.0))
        return np.asarray(mu_np), (None if std_np is None else np.asarray(std_np))
    if torch.is_tensor(pred):
        return pred.detach().cpu().numpy(), None
    return np.asarray(pred), None


@dataclass
class DatasetConfig:
    sigmas: np.ndarray
    n_repeats: int
    max_disp: float
    distribution: str
    skew_alpha: float
    seed: int
    out_dir: Path
    stable_drms_threshold: float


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
            continue

        e_mean = float(np.mean(e_vals))
        d_mean = float(np.mean(d_vals))
        stable_frac = float(np.mean(np.asarray(d_vals) <= ds_cfg.stable_drms_threshold))

        X_rows.append([float(sigma)])
        Y_rows.append([e_mean, d_mean, stable_frac])

    X = np.asarray(X_rows, dtype=float)
    Y = np.asarray(Y_rows, dtype=float)
    df = pd.DataFrame(rows)

    telemetry = {
        "wall_s": float(time.time() - t0),
        "n_energy_calls": int(n_calls),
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
            "stable_drms_threshold": float(ds_cfg.stable_drms_threshold),
        },
    }

    ds_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(ds_cfg.out_dir / "X.npy", X)
    np.save(ds_cfg.out_dir / "Y.npy", Y)
    df.to_csv(ds_cfg.out_dir / "dataset_raw.csv", index=False)
    pd.DataFrame(
        {
            "sigma": X[:, 0],
            "energy_ev_mean": Y[:, 0],
            "drms_mean": Y[:, 1] if Y.shape[1] > 1 else np.nan,
            "stable_frac": Y[:, 2] if Y.shape[1] > 2 else np.nan,
        }
    ).to_csv(ds_cfg.out_dir / "dataset_agg.csv", index=False)

    return X, Y, df, telemetry


def binned_curve(x: np.ndarray, y: np.ndarray, bins: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    edges = np.linspace(float(x.min()), float(x.max()), bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    mean = np.full(bins, np.nan)
    std = np.full(bins, np.nan)
    for i in range(bins):
        m = (x >= edges[i]) & (x < edges[i + 1] if i < bins - 1 else x <= edges[i + 1])
        if np.any(m):
            mean[i] = float(np.mean(y[m]))
            std[i] = float(np.std(y[m], ddof=0))
    return centres, mean, std


def save_model_curve_plot(
    out_path: Path,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_grid: np.ndarray,
    mu: np.ndarray,
    std: Optional[np.ndarray],
    title: str,
    xlabel: str,
    ylabel: str,
    subtitle: str,
) -> None:
    x_train = np.asarray(x_train).reshape(-1)
    y_train = np.asarray(y_train).reshape(-1)
    x_grid = np.asarray(x_grid).reshape(-1)
    mu = np.asarray(mu).reshape(-1)
    if std is not None:
        std = np.asarray(std).reshape(-1)

    plt.figure(figsize=(10, 6))
    plt.scatter(x_train, y_train, s=20, alpha=0.85, label="training (aggregated)")
    xc, ym, ys = binned_curve(x_train, y_train, bins=14)
    plt.plot(xc, ym, linewidth=2.0, label="binned mean (training)")
    plt.fill_between(xc, ym - ys, ym + ys, alpha=0.18, label="binned ±1σ (training)")

    plt.plot(x_grid, mu, linewidth=2.5, label="GP mean")
    if std is not None:
        lo = mu - 1.96 * std
        hi = mu + 1.96 * std
        plt.fill_between(x_grid, lo, hi, alpha=0.18, label="GP 95% interval")

    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_scatter_joint_plot(
    out_path: Path,
    sigmas: np.ndarray,
    energy: np.ndarray,
    drms_vals: np.ndarray,
    title: str,
    subtitle: str,
) -> None:
    sigmas = np.asarray(sigmas).reshape(-1)
    energy = np.asarray(energy).reshape(-1)
    drms_vals = np.asarray(drms_vals).reshape(-1)

    plt.figure(figsize=(10, 6))
    sc = plt.scatter(drms_vals, energy, c=sigmas, s=14, alpha=0.9)
    cb = plt.colorbar(sc)
    cb.set_label("sigma (Å)")
    plt.xlabel("dRMS (Å)")
    plt.ylabel("Energy (eV)")
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_distribution_plot(out_path: Path, values: np.ndarray, title: str, subtitle: str, xlabel: str) -> None:
    v = np.asarray(values).reshape(-1)
    plt.figure(figsize=(10, 5.5))
    plt.hist(v, bins=40, alpha=0.9)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def save_parity_plot(out_path: Path, y_true: np.ndarray, y_pred: np.ndarray, title: str, subtitle: str, xlabel: str, ylabel: str) -> None:
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))
    pad = 0.05 * (hi - lo + 1e-12)
    lo -= pad
    hi += pad
    plt.figure(figsize=(7.2, 7.2))
    plt.scatter(yt, yp, s=20, alpha=0.85)
    plt.plot([lo, hi], [lo, hi], linewidth=2.0)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=240)
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=str, required=True)
    p.add_argument("--out", type=str, default="ae_runs/run_001")
    p.add_argument("--sigma-min", type=float, default=0.02)
    p.add_argument("--sigma-max", type=float, default=0.20)
    p.add_argument("--n-sigma", type=int, default=25)
    p.add_argument("--n-repeats", type=int, default=16)
    p.add_argument("--max-disp", type=float, default=0.25)
    p.add_argument("--dist", type=str, default="normal", choices=["normal", "skew_normal"])
    p.add_argument("--skew-alpha", type=float, default=0.0)
    p.add_argument("--stable-drms-threshold", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--arch", type=str, default="mace_mp")
    p.add_argument("--model", type=str, default="small")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    p.add_argument("--prefer-python", action="store_true")
    p.add_argument("--janus-bin", type=str, default="janus")
    p.add_argument("--ae-log-level", type=str, default="info", choices=["progress_bar", "debug", "info", "warning", "error", "critical"])
    p.add_argument("--grid", type=int, default=250)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out).expanduser().resolve()
    logger = setup_logger(args.verbose, out_dir)

    base_path = Path(args.base).expanduser().resolve()
    if not base_path.exists():
        raise FileNotFoundError(f"Base structure not found: {args.base}\nResolved: {base_path}")
    logger.info(f"Loading base structure: {base_path}")
    base = ase_read(str(base_path))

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
        stable_drms_threshold=float(args.stable_drms_threshold),
    )

    X, Y, df_raw, telemetry = generate_dataset(base, ds_cfg, energy_eval, logger)
    logger.info(f"Dataset generation done in {telemetry['wall_s']:.2f}s. Telemetry:\n{json.dumps(telemetry, indent=2)}")
    logger.info("Saved X.npy, Y.npy, dataset_raw.csv, dataset_agg.csv")

    if X.shape[0] < 6:
        raise RuntimeError(f"Too few successful sigma rows to fit: {X.shape[0]}")

    X_t = to_tensorlike(X, dtype=torch.float32)
    Y_t = to_tensorlike(Y, dtype=torch.float32)

    forced_models = ["GaussianProcessMatern32"]
    logger.info(f"Fitting AutoEmulate with forced models={forced_models}; metric=r2 (AE default)")
    t_fit0 = time.time()
    ae = AutoEmulate(X_t, Y_t, models=forced_models, log_level=args.ae_log_level)
    best = ae.best_result()
    fit_wall = time.time() - t_fit0
    model = best.model

    best_desc = {"repr": repr(best), "model_class": type(model).__name__}
    for attr in ("name", "model_name", "score", "metrics"):
        if hasattr(best, attr):
            try:
                best_desc[attr] = getattr(best, attr)
            except Exception:
                pass
    (out_dir / "best_model.json").write_text(json.dumps(best_desc, indent=2, sort_keys=True), encoding="utf-8")
    logger.info(f"Fit done in {fit_wall:.2f}s. Best forced model: {best_desc['model_class']}")

    x_grid = np.linspace(float(np.min(X[:, 0])), float(np.max(X[:, 0])), int(args.grid), dtype=float).reshape(-1, 1)
    x_grid_t = to_tensorlike(x_grid, dtype=torch.float32)
    pred = model.predict(x_grid_t)
    mu, std = extract_mean_std(pred)
    mu = np.asarray(mu)
    if mu.ndim == 1:
        mu = mu[:, None]
    if std is not None:
        std = np.asarray(std)
        if std.ndim == 1:
            std = std[:, None]

    pred_df = pd.DataFrame({"sigma": x_grid[:, 0]})
    pred_df["energy_ev_mean_mu"] = mu[:, 0]
    pred_df["drms_mean_mu"] = mu[:, 1] if mu.shape[1] > 1 else np.nan
    pred_df["stable_frac_mu"] = mu[:, 2] if mu.shape[1] > 2 else np.nan
    if std is not None:
        pred_df["energy_ev_mean_std"] = std[:, 0] if std.shape[1] >= 1 else np.nan
        pred_df["drms_mean_std"] = std[:, 1] if std.shape[1] > 1 else np.nan
        pred_df["stable_frac_std"] = std[:, 2] if std.shape[1] > 2 else np.nan
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    logger.info("Saved predictions.csv")

    yhat_train = model.predict(X_t)
    mu_train, _ = extract_mean_std(yhat_train)
    mu_train = np.asarray(mu_train)
    if mu_train.ndim == 1:
        mu_train = mu_train[:, None]

    subtitle = (
        f"janus-core: arch={args.arch} model={args.model} device={args.device} dtype={args.dtype} | "
        f"sampling: n_sigma={args.n_sigma} repeats={args.n_repeats} dist={args.dist} max_disp={args.max_disp:.3g}Å | "
        f"AutoEmulate: GaussianProcessMatern32 | fit={fit_wall:.2f}s"
    )

    save_model_curve_plot(
        out_path=out_dir / "plot_energy_mean_vs_sigma.png",
        x_train=X[:, 0],
        y_train=Y[:, 0],
        x_grid=x_grid[:, 0],
        mu=mu[:, 0],
        std=(std[:, 0] if std is not None and std.shape[1] >= 1 else None),
        title="Mean formation energy vs perturbation scale",
        xlabel="sigma (Å)",
        ylabel="Energy (eV)",
        subtitle=subtitle,
    )

    if Y.shape[1] > 1:
        save_model_curve_plot(
            out_path=out_dir / "plot_drms_mean_vs_sigma.png",
            x_train=X[:, 0],
            y_train=Y[:, 1],
            x_grid=x_grid[:, 0],
            mu=mu[:, 1],
            std=(std[:, 1] if std is not None and std.shape[1] > 1 else None),
            title="Mean structural deviation (dRMS) vs perturbation scale",
            xlabel="sigma (Å)",
            ylabel="dRMS (Å)",
            subtitle=subtitle,
        )

    if Y.shape[1] > 2:
        save_model_curve_plot(
            out_path=out_dir / "plot_stable_frac_vs_sigma.png",
            x_train=X[:, 0],
            y_train=Y[:, 2],
            x_grid=x_grid[:, 0],
            mu=mu[:, 2],
            std=(std[:, 2] if std is not None and std.shape[1] > 2 else None),
            title=f"Stability proxy vs perturbation scale (fraction with dRMS ≤ {args.stable_drms_threshold:.2f} Å)",
            xlabel="sigma (Å)",
            ylabel="stable fraction",
            subtitle=subtitle,
        )

    save_parity_plot(
        out_path=out_dir / "plot_parity_energy_train.png",
        y_true=Y[:, 0],
        y_pred=mu_train[:, 0],
        title="Training parity: energy (aggregated)",
        subtitle=subtitle,
        xlabel="true mean energy (eV)",
        ylabel="predicted mean energy (eV)",
    )

    if Y.shape[1] > 1 and mu_train.shape[1] > 1:
        save_parity_plot(
            out_path=out_dir / "plot_parity_drms_train.png",
            y_true=Y[:, 1],
            y_pred=mu_train[:, 1],
            title="Training parity: dRMS (aggregated)",
            subtitle=subtitle,
            xlabel="true mean dRMS (Å)",
            ylabel="predicted mean dRMS (Å)",
        )

    if not df_raw.empty:
        save_scatter_joint_plot(
            out_path=out_dir / "plot_energy_vs_drms_raw.png",
            sigmas=df_raw["sigma"].to_numpy(),
            energy=df_raw["energy_ev"].to_numpy(),
            drms_vals=df_raw["drms"].to_numpy(),
            title="Raw samples: energy vs dRMS (colour = sigma)",
            subtitle=subtitle,
        )
        save_distribution_plot(
            out_path=out_dir / "plot_energy_distribution_raw.png",
            values=df_raw["energy_ev"].to_numpy(),
            title="Raw sample energy distribution",
            subtitle=subtitle,
            xlabel="Energy (eV)",
        )
        save_distribution_plot(
            out_path=out_dir / "plot_drms_distribution_raw.png",
            values=df_raw["drms"].to_numpy(),
            title="Raw sample dRMS distribution",
            subtitle=subtitle,
            xlabel="dRMS (Å)",
        )

    run_summary = {
        "base": str(base_path),
        "out_dir": str(out_dir),
        "janus": {
            "arch": args.arch,
            "model": args.model,
            "device": args.device,
            "dtype": args.dtype,
            "prefer_python": bool(args.prefer_python),
            "janus_bin": args.janus_bin,
        },
        "sampling": {
            "sigma_min": float(args.sigma_min),
            "sigma_max": float(args.sigma_max),
            "n_sigma": int(args.n_sigma),
            "n_repeats": int(args.n_repeats),
            "max_disp": float(args.max_disp),
            "dist": str(args.dist),
            "skew_alpha": float(args.skew_alpha),
            "seed": int(args.seed),
            "stable_drms_threshold": float(args.stable_drms_threshold),
        },
        "telemetry": telemetry,
        "autoemulate": {
            "forced_models": ["GaussianProcessMatern32"],
            "best_model": best_desc,
            "fit_wall_s": float(fit_wall),
        },
        "artifacts": {
            "X_npy": "X.npy",
            "Y_npy": "Y.npy",
            "dataset_raw_csv": "dataset_raw.csv",
            "dataset_agg_csv": "dataset_agg.csv",
            "predictions_csv": "predictions.csv",
            "best_model_json": "best_model.json",
            "plots": sorted([p.name for p in out_dir.glob("plot_*.png")]),
        },
    }
    (out_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    logger.info("Saved run_summary.json")
    logger.info("Done.")


if __name__ == "__main__":
    main()