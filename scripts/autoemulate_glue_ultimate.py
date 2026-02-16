#!/usr/bin/env python3
"""
autoemulate_glue_ultimate.py

A robust, telemetry-rich glue runner for:
  (Rust fingerprint_tool perturb) -> (Energy driver: stub or Janus Core) -> dataset -> AutoEmulate (forced model) ->
  predictions (+ optional UQ) -> Sobol sensitivity -> artefacts + optional plots

Key guarantees:
- Forces AutoEmulate to use ONLY GaussianProcessMatern32
- Uses torch.Tensor everywhere AutoEmulate expects TensorLike
- Writes reproducible artefacts: config.json, dataset.csv, predictions.csv, X/Y .npy, logs, summary.json
- Rich telemetry: timings, failures, caching, energy/drms stats
- Optional progress bars via tqdm
- Janus hook is a drop-in replacement (CLI template with {xyz})

Run:
  python scripts/autoemulate_glue_ultimate.py \
    --fingerprint-tool target/release/fingerprint_tool \
    --base-xyz posinp.xyz \
    --n-init 200 -v

Optional:
  --use-janus --janus-cmd janus energy --input {xyz} --units ev
  --plots
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from autoemulate import AutoEmulate
from autoemulate.simulations.base import Simulator

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None


# =============================================================================
# Logging
# =============================================================================
class JsonLogHandler(logging.Handler):
    def __init__(self, path: Path) -> None:
        super().__init__()
        self._fp = path.open("w", encoding="utf-8")

    def emit(self, record: logging.LogRecord) -> None:
        obj = {
            "ts": time.time(),
            "level": record.levelname,
            "msg": record.getMessage(),
            "name": record.name,
        }
        self._fp.write(json.dumps(obj) + "\n")
        self._fp.flush()


def configure_logging(verbosity: int, work_dir: Path, log_json: bool) -> logging.Logger:
    work_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ae_glue")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG

    fmt = "%(asctime)s | %(levelname)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    logger.addHandler(ch)

    fh = logging.FileHandler(work_dir / "run.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    logger.addHandler(fh)

    if log_json:
        jh = JsonLogHandler(work_dir / "run.jsonl")
        jh.setLevel(logging.DEBUG)
        logger.addHandler(jh)

    logger.debug("Logging configured. verbosity=%d log_json=%s work_dir=%s", verbosity, log_json, work_dir)
    return logger


# =============================================================================
# Telemetry
# =============================================================================
@dataclass
class Telemetry:
    start_time: float = dataclasses.field(default_factory=time.perf_counter)
    n_sim_calls: int = 0
    n_fail: int = 0
    n_cached: int = 0

    t_perturb_s: float = 0.0
    t_energy_s: float = 0.0
    t_total_sim_s: float = 0.0

    energies: List[float] = dataclasses.field(default_factory=list)
    drms: List[float] = dataclasses.field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        def stats(x: List[float]) -> Dict[str, float]:
            if not x:
                return {"n": 0.0}
            arr = np.asarray(x, dtype=np.float64)
            return {
                "n": float(arr.size),
                "min": float(arr.min()),
                "mean": float(arr.mean()),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
                "max": float(arr.max()),
                "std": float(arr.std(ddof=0)),
            }

        now = time.perf_counter()
        return {
            "wall_s": float(now - self.start_time),
            "n_sim_calls": self.n_sim_calls,
            "n_fail": self.n_fail,
            "n_cached": self.n_cached,
            "timing": {
                "perturb_s": float(self.t_perturb_s),
                "energy_s": float(self.t_energy_s),
                "total_sim_s": float(self.t_total_sim_s),
            },
            "energy_ev": stats(self.energies),
            "drms": stats(self.drms),
        }


# =============================================================================
# XYZ minimal IO
# =============================================================================
@dataclass(frozen=True)
class XYZFrame:
    symbols: List[str]
    positions: np.ndarray  # (N,3), float64


def read_xyz_frames(path: Path) -> List[XYZFrame]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty XYZ file: {path}")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() != ""]
    frames: List[XYZFrame] = []
    i = 0
    while i < len(lines):
        n = int(lines[i])
        # consume comment + n atom lines
        if i + 1 + n >= len(lines) + 1:
            raise ValueError(f"Truncated XYZ frame in {path} at line {i}")
        _comment = lines[i + 1]
        block = lines[i + 2 : i + 2 + n]
        syms: List[str] = []
        pos = np.zeros((n, 3), dtype=np.float64)
        for k, row in enumerate(block):
            parts = row.split()
            if len(parts) < 4:
                raise ValueError(f"Bad XYZ row: {row}")
            syms.append(parts[0])
            pos[k, 0] = float(parts[1])
            pos[k, 1] = float(parts[2])
            pos[k, 2] = float(parts[3])
        frames.append(XYZFrame(symbols=syms, positions=pos))
        i = i + 2 + n
    return frames


def displacement_rms(base: XYZFrame, other: XYZFrame) -> float:
    if base.symbols != other.symbols or base.positions.shape != other.positions.shape:
        raise ValueError("Cannot compare frames with different atoms/symbols")
    d = other.positions - base.positions
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


# =============================================================================
# Energy drivers
# =============================================================================
class EnergyDriver:
    def energy_ev(self, xyz_path: Path) -> float:
        raise NotImplementedError


class DeterministicStubEnergy(EnergyDriver):
    """
    Deterministic pseudo-energy from structure hash.
    Perfect for pipeline wiring. Replace with Janus when ready.
    """

    def __init__(self, scale_ev: float = 5.0) -> None:
        self.scale_ev = float(scale_ev)

    def energy_ev(self, xyz_path: Path) -> float:
        f = read_xyz_frames(xyz_path)[0]
        m = hashlib.blake2b(digest_size=16)
        m.update(("".join(f.symbols)).encode("utf-8"))
        m.update(np.asarray(f.positions, dtype=np.float64).tobytes())
        h = int.from_bytes(m.digest(), "little", signed=False)
        u = (h % 10_000_000) / 10_000_000.0
        return self.scale_ev * (2.0 * u - 1.0)


class JanusCoreEnergyDriver(EnergyDriver):
    """
    Wrap an external Janus Core CLI.
    Expected stdout:
      - either a single float energy in eV
      - or JSON containing {"energy_ev": <float>}
    """

    def __init__(self, cmd_template: List[str], timeout_s: int = 1200) -> None:
        self.cmd_template = cmd_template
        self.timeout_s = int(timeout_s)

    def energy_ev(self, xyz_path: Path) -> float:
        cmd = [c.format(xyz=str(xyz_path)) for c in self.cmd_template]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        if p.returncode != 0:
            raise RuntimeError(
                "Janus command failed\n"
                f"cmd: {cmd}\n"
                f"stdout:\n{p.stdout}\n"
                f"stderr:\n{p.stderr}\n"
            )
        out = p.stdout.strip()
        try:
            return float(out)
        except ValueError:
            obj = json.loads(out)
            return float(obj["energy_ev"])


# =============================================================================
# Rust perturb runner
# =============================================================================
@dataclass(frozen=True)
class PerturbSpec:
    n: int
    sigma: float
    max_displacement: float
    mode: str
    dist: str
    anisotropy: float
    axis: str
    seed: int


def run_rust_perturb(
    fingerprint_tool_bin: Path,
    input_xyz: Path,
    spec: PerturbSpec,
    out_dir: Path,
    prefix: str,
    logger: logging.Logger,
    fmt: str = "xyz-files",
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(fingerprint_tool_bin),
        "perturb",
        "--input",
        str(input_xyz),
        "--n",
        str(spec.n),
        "--sigma",
        str(spec.sigma),
        "--max-displacement",
        str(spec.max_displacement),
        "--mode",
        spec.mode,
        "--dist",
        spec.dist,
        "--seed",
        str(spec.seed),
        "--out",
        str(out_dir),
        "--prefix",
        prefix,
        "--format",
        fmt,
    ]
    if spec.mode == "sp":
        cmd += ["--anisotropy", str(spec.anisotropy), "--axis", spec.axis]

    logger.debug("Perturb cmd: %s", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            "fingerprint_tool perturb failed\n"
            f"cmd: {cmd}\n"
            f"stdout:\n{p.stdout}\n"
            f"stderr:\n{p.stderr}\n"
        )

    if fmt != "xyz-files":
        raise ValueError("This runner expects --format xyz-files for simplicity/robustness.")

    files = sorted(out_dir.glob(f"{prefix}_*.xyz"))
    if len(files) != spec.n:
        raise RuntimeError(f"Expected {spec.n} xyz files, got {len(files)} in {out_dir}")
    return files


def cache_key(spec: Dict[str, Any]) -> str:
    s = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(s.encode("utf-8"), digest_size=12).hexdigest()

def unpack_prediction(pred):
    """
    Normalise AutoEmulate prediction outputs into:
      (mean_tensor, std_tensor_or_None)
    Handles:
      - torch.Tensor
      - (mean, std) tuple
      - torch.distributions.Distribution (e.g. Independent/Normal)
      - numpy arrays / array-likes
    """
    import numpy as np
    import torch

    # Case 1: (mean, std)
    if isinstance(pred, tuple) and len(pred) == 2:
        mu, sd = pred
        mu = mu if torch.is_tensor(mu) else torch.tensor(np.asarray(mu), dtype=torch.float32)
        sd = sd if torch.is_tensor(sd) else torch.tensor(np.asarray(sd), dtype=torch.float32)
        return mu, sd

    # Case 2: Distribution object (Independent, Normal, etc.)
    # Torch distributions typically expose mean and (stddev or variance).
    if hasattr(pred, "mean"):
        mu = pred.mean
        if hasattr(pred, "stddev") and pred.stddev is not None:
            sd = pred.stddev
        elif hasattr(pred, "variance") and pred.variance is not None:
            sd = torch.sqrt(pred.variance)
        else:
            sd = None
        # Ensure tensors
        mu = mu if torch.is_tensor(mu) else torch.tensor(np.asarray(mu), dtype=torch.float32)
        if sd is not None:
            sd = sd if torch.is_tensor(sd) else torch.tensor(np.asarray(sd), dtype=torch.float32)
        return mu, sd

    # Case 3: Tensor-like
    if torch.is_tensor(pred):
        return pred, None

    # Case 4: numpy / list
    mu = torch.tensor(np.asarray(pred), dtype=torch.float32)
    return mu, None
# =============================================================================
# AutoEmulate Simulator (robust param mapping, torch-native)
# =============================================================================
class NanoclusterEnergySimulator(Simulator):
    """
    params -> perturb (rust) -> xyz -> energy (driver) -> outputs

    Output vector: [energy_ev, drms]
    """

    def __init__(
        self,
        *,
        fingerprint_tool_bin: Path,
        base_xyz: Path,
        work_dir: Path,
        energy_driver: EnergyDriver,
        param_ranges: Dict[str, Tuple[float, float]],
        output_names: List[str],
        fixed: Dict[str, Any],
        telemetry: Telemetry,
        logger: logging.Logger,
        seed0: int = 1234,
        keep_temp: bool = False,
        enable_cache: bool = True,
    ) -> None:
        super().__init__(param_ranges, output_names, log_level="error")

        self.fingerprint_tool_bin = fingerprint_tool_bin
        self.base_xyz = base_xyz
        self.work_dir = work_dir
        self.energy_driver = energy_driver
        self.fixed = fixed
        self.telemetry = telemetry
        self.logger = logger
        self._seed0 = int(seed0)
        self._call_idx = 0
        self.keep_temp = keep_temp
        self.enable_cache = enable_cache

        # Critical: keep our own stable param ordering; don't rely on AE internals
        self._param_ranges: Dict[str, Tuple[float, float]] = dict(param_ranges)
        self._param_keys: List[str] = sorted(self._param_ranges.keys())

        base_frames = read_xyz_frames(base_xyz)
        if not base_frames:
            raise ValueError(f"No frames in base xyz: {base_xyz}")
        self._base_frame = base_frames[0]

        self._cache: Dict[str, Tuple[float, float]] = {}

    def _x_to_params(self, x: torch.Tensor) -> Dict[str, float]:
        if x.ndim != 2 or x.shape[0] != 1:
            raise ValueError("Expected x shaped (1, d)")
        if x.shape[1] != len(self._param_keys):
            raise ValueError(f"Dim mismatch: x d={x.shape[1]} keys={len(self._param_keys)} {self._param_keys}")
        return {k: float(x[0, j].item()) for j, k in enumerate(self._param_keys)}

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        self.telemetry.n_sim_calls += 1

        params = self._x_to_params(x)

        sigma = float(params.get("sigma", self.fixed.get("sigma", 0.02)))
        max_disp = float(params.get("max_displacement", self.fixed.get("max_displacement", 0.15)))
        anis = float(params.get("anisotropy", self.fixed.get("anisotropy", 1.0)))

        seed = self._seed0 + self._call_idx
        self._call_idx += 1

        spec_dict = {
            "sigma": sigma,
            "max_displacement": max_disp,
            "anisotropy": anis,
            "mode": str(self.fixed.get("mode", "s")),
            "dist": str(self.fixed.get("dist", "gaussian")),
            "axis": str(self.fixed.get("axis", "pca")),
            "seed": seed,
        }
        ck = cache_key(spec_dict)

        if self.enable_cache and ck in self._cache:
            self.telemetry.n_cached += 1
            e_ev, drms = self._cache[ck]
            self.telemetry.t_total_sim_s += time.perf_counter() - t0
            return torch.tensor([[e_ev, drms]], dtype=torch.float32)

        tmp_dir = self.work_dir / "tmp" / f"call_{self.telemetry.n_sim_calls:06d}_{ck}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # perturb
        t_p0 = time.perf_counter()
        try:
            xyz_paths = run_rust_perturb(
                self.fingerprint_tool_bin,
                self.base_xyz,
                PerturbSpec(
                    n=1,
                    sigma=sigma,
                    max_displacement=max_disp,
                    mode=spec_dict["mode"],
                    dist=spec_dict["dist"],
                    anisotropy=anis,
                    axis=spec_dict["axis"],
                    seed=seed,
                ),
                out_dir=tmp_dir,
                prefix="sample",
                logger=self.logger,
                fmt="xyz-files",
            )
        except Exception as e:
            self.telemetry.n_fail += 1
            self.logger.error("Perturb failed spec=%s err=%s", spec_dict, str(e))
            self.telemetry.t_total_sim_s += time.perf_counter() - t0
            raise
        self.telemetry.t_perturb_s += time.perf_counter() - t_p0
        xyz_path = xyz_paths[0]

        # energy
        t_e0 = time.perf_counter()
        try:
            e_ev = float(self.energy_driver.energy_ev(xyz_path))
        except Exception as e:
            self.telemetry.n_fail += 1
            self.logger.error("Energy failed xyz=%s spec=%s err=%s", str(xyz_path), spec_dict, str(e))
            self.telemetry.t_total_sim_s += time.perf_counter() - t0
            raise
        self.telemetry.t_energy_s += time.perf_counter() - t_e0

        fr = read_xyz_frames(xyz_path)[0]
        drms = displacement_rms(self._base_frame, fr)

        if self.enable_cache:
            self._cache[ck] = (e_ev, drms)

        self.telemetry.energies.append(e_ev)
        self.telemetry.drms.append(drms)

        if not self.keep_temp:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        self.telemetry.t_total_sim_s += time.perf_counter() - t0
        return torch.tensor([[e_ev, drms]], dtype=torch.float32)


# =============================================================================
# IO helpers
# =============================================================================
def save_csv(path: Path, header: List[str], rows: Iterable[List[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def np_save(path: Path, arr: Any) -> None:
    np.save(path, np.asarray(arr))


# =============================================================================
# Plotting (optional, no seaborn)
# =============================================================================
def binned_stats(x: np.ndarray, y: np.ndarray, bins: int = 12):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    edges = np.linspace(x.min(), x.max(), bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    mean = np.full(bins, np.nan)
    std = np.full(bins, np.nan)
    for i in range(bins):
        m = (x >= edges[i]) & (x < edges[i + 1] if i < bins - 1 else x <= edges[i + 1])
        if np.any(m):
            mean[i] = float(np.mean(y[m]))
            std[i] = float(np.std(y[m], ddof=0))
    return centres, mean, std


def make_plots(work_dir: Path, df_dataset: Any, df_pred: Optional[Any], bins: int, logger: logging.Logger) -> None:
    import matplotlib.pyplot as plt  # local import

    sigma = df_dataset["sigma"].to_numpy()
    energy = df_dataset["energy_ev"].to_numpy()
    drms = df_dataset["drms"].to_numpy()

    # Energy vs sigma
    plt.figure()
    plt.scatter(sigma, energy, s=10)
    xc, ym, ys = binned_stats(sigma, energy, bins=bins)
    plt.plot(xc, ym)
    plt.fill_between(xc, ym - ys, ym + ys, alpha=0.2)
    plt.xlabel("sigma (Å)")
    plt.ylabel("Energy (eV)")
    plt.title("Energy vs sigma")
    plt.tight_layout()
    plt.savefig(work_dir / "plot_energy_vs_sigma.png", dpi=200)

    # dRMS vs sigma
    plt.figure()
    plt.scatter(sigma, drms, s=10)
    xc, ym, ys = binned_stats(sigma, drms, bins=bins)
    plt.plot(xc, ym)
    plt.fill_between(xc, ym - ys, ym + ys, alpha=0.2)
    plt.xlabel("sigma (Å)")
    plt.ylabel("dRMS (Å)")
    plt.title("dRMS vs sigma")
    plt.tight_layout()
    plt.savefig(work_dir / "plot_drms_vs_sigma.png", dpi=200)

    # Energy vs dRMS coloured by sigma
    plt.figure()
    sc = plt.scatter(drms, energy, c=sigma, s=12)
    plt.colorbar(sc, label="sigma (Å)")
    plt.xlabel("dRMS (Å)")
    plt.ylabel("Energy (eV)")
    plt.title("Energy vs dRMS (colour = sigma)")
    plt.tight_layout()
    plt.savefig(work_dir / "plot_energy_vs_drms.png", dpi=200)

    # Prediction distribution + optional UQ
    if df_pred is not None:
        yhat = df_pred["energy_hat_ev"].to_numpy()
        plt.figure()
        plt.hist(energy, bins=30, alpha=0.5, label="train truth")
        plt.hist(yhat, bins=30, alpha=0.5, label="test preds")
        plt.xlabel("Energy (eV)")
        plt.ylabel("count")
        plt.title("Energy distribution: truth vs predictions")
        plt.legend()
        plt.tight_layout()
        plt.savefig(work_dir / "plot_energy_truth_vs_pred_dist.png", dpi=200)

        if "energy_std_ev" in df_pred.columns:
            ystd = df_pred["energy_std_ev"].to_numpy()
            plt.figure()
            plt.scatter(yhat, ystd, s=12)
            plt.xlabel("Predicted energy (eV)")
            plt.ylabel("Predicted std (eV)")
            plt.title("Uncertainty vs prediction")
            plt.tight_layout()
            plt.savefig(work_dir / "plot_uq_vs_pred.png", dpi=200)

    logger.info("Plots saved: %s", ", ".join(p.name for p in sorted(work_dir.glob("plot_*.png"))))


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--fingerprint-tool", required=True, type=Path, help="Path to fingerprint_tool binary")
    ap.add_argument("--base-xyz", required=True, type=Path, help="Base nanocluster XYZ (single frame preferred)")
    ap.add_argument("--work-dir", type=Path, default=Path(".ae_work"), help="Output directory")

    ap.add_argument("-v", "--verbose", action="count", default=0, help="Increase verbosity (-v, -vv)")
    ap.add_argument("--log-json", action="store_true", help="Also write JSON lines log (run.jsonl)")
    ap.add_argument("--keep-temp", action="store_true", help="Keep per-call temp dirs (debug)")
    ap.add_argument("--no-cache", action="store_true", help="Disable caching of simulator evaluations")

    ap.add_argument("--n-init", type=int, default=200, help="Training design size")
    ap.add_argument("--n-test", type=int, default=64, help="Test inputs for prediction")
    ap.add_argument("--seed0", type=int, default=1234)

    ap.add_argument("--mode", choices=["s", "sp"], default="s")
    ap.add_argument("--dist", choices=["gaussian", "laplace", "uniform"], default="gaussian")
    ap.add_argument("--axis", default="pca")

    # Keep Sobol dimension low and interpretable; add more knobs only when needed.
    ap.add_argument("--include-maxdisp", action="store_true", help="Include max_displacement as input")
    ap.add_argument("--include-anisotropy", action="store_true", help="Include anisotropy as input (use with mode=sp)")

    ap.add_argument("--sigma-min", type=float, default=0.005)
    ap.add_argument("--sigma-max", type=float, default=0.080)

    ap.add_argument("--maxdisp-fixed", type=float, default=0.15, help="Used if max_displacement is not an input")
    ap.add_argument("--maxdisp-min", type=float, default=0.02)
    ap.add_argument("--maxdisp-max", type=float, default=0.20)

    ap.add_argument("--anis-fixed", type=float, default=1.0, help="Used if anisotropy is not an input")
    ap.add_argument("--anis-min", type=float, default=1.0)
    ap.add_argument("--anis-max", type=float, default=4.0)

    ap.add_argument("--use-janus", action="store_true", help="Use Janus Core CLI instead of stub energy")
    ap.add_argument(
        "--janus-cmd",
        nargs="+",
        default=["janus", "energy", "--input", "{xyz}", "--units", "ev"],
        help="Template with {xyz}. Must print energy (float) or JSON {'energy_ev': ...}",
    )
    ap.add_argument("--janus-timeout", type=int, default=1200)

    ap.add_argument("--plots", action="store_true", help="Generate quick PNG plots from outputs")
    ap.add_argument("--plot-bins", type=int, default=12)

    args = ap.parse_args()

    work_dir: Path = args.work_dir
    logger = configure_logging(args.verbose, work_dir, args.log_json)

    def _sigint(_signum, _frame):
        logger.warning("SIGINT received. Exiting.")
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _sigint)

    logger.info("Starting run in %s", work_dir.resolve())
    logger.info("fingerprint_tool=%s", args.fingerprint_tool)
    logger.info("base_xyz=%s", args.base_xyz)

    # Energy driver
    if args.use_janus:
        energy_driver: EnergyDriver = JanusCoreEnergyDriver(args.janus_cmd, timeout_s=args.janus_timeout)
        logger.info("Energy driver: JanusCoreEnergyDriver(cmd=%s)", " ".join(args.janus_cmd))
    else:
        energy_driver = DeterministicStubEnergy(scale_ev=5.0)
        logger.info("Energy driver: DeterministicStubEnergy(scale_ev=5.0)")

    # Parameter ranges
    param_ranges: Dict[str, Tuple[float, float]] = {"sigma": (args.sigma_min, args.sigma_max)}
    if args.include_maxdisp:
        param_ranges["max_displacement"] = (args.maxdisp_min, args.maxdisp_max)
    if args.include_anisotropy:
        param_ranges["anisotropy"] = (args.anis_min, args.anis_max)

    # Fixed generator knobs (used when not in param_ranges)
    fixed: Dict[str, Any] = {
        "mode": args.mode,
        "dist": args.dist,
        "axis": args.axis,
        "max_displacement": float(args.maxdisp_fixed),
        "anisotropy": float(args.anis_fixed),
    }

    telemetry = Telemetry()

    # Save config (reproducibility)
    config_dump = {
        "fingerprint_tool": str(args.fingerprint_tool),
        "base_xyz": str(args.base_xyz),
        "work_dir": str(work_dir),
        "mode": args.mode,
        "dist": args.dist,
        "axis": args.axis,
        "param_ranges": param_ranges,
        "fixed": fixed,
        "n_init": args.n_init,
        "n_test": args.n_test,
        "seed0": args.seed0,
        "cache": (not args.no_cache),
        "keep_temp": args.keep_temp,
        "use_janus": args.use_janus,
        "janus_cmd": args.janus_cmd,
        "janus_timeout": args.janus_timeout,
        "forced_model": "GaussianProcessMatern32",
    }
    (work_dir / "config.json").write_text(json.dumps(config_dump, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Wrote config.json")

    sim = NanoclusterEnergySimulator(
        fingerprint_tool_bin=args.fingerprint_tool,
        base_xyz=args.base_xyz,
        work_dir=work_dir,
        energy_driver=energy_driver,
        param_ranges=param_ranges,
        output_names=["energy_ev", "drms"],
        fixed=fixed,
        telemetry=telemetry,
        logger=logger,
        seed0=args.seed0,
        keep_temp=args.keep_temp,
        enable_cache=(not args.no_cache),
    )

    # -------------------------------------------------------------------------
    # 1) Generate dataset (Torch-native)
    # -------------------------------------------------------------------------
    logger.info(
        "Sampling %d design points in %d dimensions: %s",
        args.n_init,
        len(param_ranges),
        sorted(param_ranges.keys()),
    )
    X_t = sim.sample_inputs(args.n_init).detach().cpu()  # torch.Tensor (N,d)

    t_data0 = time.perf_counter()
    if tqdm is None:
        Y_t, _ = sim.forward_batch(X_t)
    else:
        # chunked progress is clearer and more resilient
        chunk_size = 16
        chunks = [X_t[i : i + chunk_size] for i in range(0, X_t.shape[0], chunk_size)]
        Ys: List[torch.Tensor] = []
        for ch in tqdm(chunks, desc="Simulating", unit="chunk"):
            y_ch, _ = sim.forward_batch(ch)
            Ys.append(y_ch)
        Y_t = torch.cat(Ys, dim=0)
    t_data = time.perf_counter() - t_data0
    logger.info("Dataset generation done in %.2fs. Telemetry:\n%s", t_data, json.dumps(telemetry.to_dict(), indent=2))

    X = X_t.detach().cpu().numpy()
    Y = Y_t.detach().cpu().numpy()

    np_save(work_dir / "X.npy", X)
    np_save(work_dir / "Y.npy", Y)

    # CSV: ensure same order as simulator mapping: sorted keys
    x_cols = sorted(param_ranges.keys())
    rows = []
    for i in range(X.shape[0]):
        rows.append([int(i)] + [float(X[i, x_cols.index(c)]) for c in x_cols] + [float(Y[i, 0]), float(Y[i, 1])])
    save_csv(work_dir / "dataset.csv", ["id"] + x_cols + ["energy_ev", "drms"], rows)
    logger.info("Saved X.npy, Y.npy, dataset.csv")

    # -------------------------------------------------------------------------
    # 2) Fit AutoEmulate (FORCED model: GaussianProcessMatern32)
    # -------------------------------------------------------------------------
    y_energy_t = Y_t[:, 0:1].to(dtype=torch.float32)  # energy only, (N,1)
    X_fit_t = X_t.to(dtype=torch.float32)

    forced_models = ["GaussianProcessMatern32"]

    logger.info("Fitting AutoEmulate with forced models=%s; metric=r2 (AE default)", forced_models)
    t_fit0 = time.perf_counter()
    ae = AutoEmulate(X_fit_t, y_energy_t, models=forced_models, log_level="info")
    best = ae.best_result()
    model = best.model
    t_fit = time.perf_counter() - t_fit0

    # best might not have a friendly str; save repr plus helpful fields if present
    best_desc = {
        "repr": repr(best),
        "model_class": model.__class__.__name__,
    }
    for attr in ("name", "model_name", "score", "metrics"):
        if hasattr(best, attr):
            try:
                best_desc[attr] = getattr(best, attr)
            except Exception:
                pass
    (work_dir / "best_model.json").write_text(json.dumps(best_desc, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Fit done in %.2fs. Best forced model: %s", t_fit, best_desc.get("model_class"))

    # -------------------------------------------------------------------------
    # 3) Predict on test set (TensorLike only) + optional UQ
    # -------------------------------------------------------------------------
    X_test_t = sim.sample_inputs(args.n_test).detach().cpu().to(dtype=torch.float32)
    y_pred = model.predict(X_test_t)  # may be Tensor, (mu,sd), or a Distribution
    yhat_t, ystd_t = unpack_prediction(y_pred)

    yhat = yhat_t.detach().cpu().numpy()
    ystd = ystd_t.detach().cpu().numpy() if ystd_t is not None else None

    yhat = yhat_t.detach().cpu().numpy()
    ystd = ystd_t.detach().cpu().numpy() if ystd_t is not None else None
    X_test = X_test_t.detach().cpu().numpy()

    np_save(work_dir / "X_test.npy", X_test)
    np_save(work_dir / "yhat.npy", yhat)
    if ystd is not None:
        np_save(work_dir / "ystd.npy", ystd)

    # predictions.csv
    pred_rows = []
    for i in range(X_test.shape[0]):
        r = [int(i)] + [float(X_test[i, x_cols.index(c)]) for c in x_cols] + [float(yhat[i, 0])]
        if ystd is not None:
            r += [float(ystd[i, 0])]
        pred_rows.append(r)
    pred_header = ["id"] + x_cols + ["energy_hat_ev"] + (["energy_std_ev"] if ystd is not None else [])
    save_csv(work_dir / "predictions.csv", pred_header, pred_rows)
    logger.info("Saved predictions.csv (UQ=%s)", "yes" if ystd is not None else "no")

    # -------------------------------------------------------------------------
    # 4) Sobol sensitivity analysis (if available)
    # -------------------------------------------------------------------------
    sobol_text = None
    if hasattr(ae, "sensitivity_analysis"):
        logger.info("Running Sobol sensitivity analysis on forced model...")
        t_sa0 = time.perf_counter()
        sa = ae.sensitivity_analysis(model)
        t_sa = time.perf_counter() - t_sa0
        sobol_text = str(sa)
        (work_dir / "sobol.txt").write_text(sobol_text, encoding="utf-8")
        logger.info("Sobol SA done in %.2fs. See sobol.txt", t_sa)
    else:
        logger.warning("This AutoEmulate install has no sensitivity_analysis; skipping Sobol.")

    # -------------------------------------------------------------------------
    # 5) Summary
    # -------------------------------------------------------------------------
    summary = {
        "best_model": best_desc,
        "uq_available": bool(ystd is not None),
        "sobol_available": bool(sobol_text is not None),
        "telemetry": telemetry.to_dict(),
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("Wrote summary.json")
    logger.info("DONE. Outputs in %s", work_dir.resolve())

    # Optional plots
    if args.plots:
        import pandas as pd

        df_dataset = pd.read_csv(work_dir / "dataset.csv")
        df_pred = None
        pred_path = work_dir / "predictions.csv"
        if pred_path.exists():
            df_pred = pd.read_csv(pred_path)
        make_plots(work_dir, df_dataset, df_pred, bins=args.plot_bins, logger=logger)


if __name__ == "__main__":
    main()