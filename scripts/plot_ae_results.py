#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def binned_stats(x: np.ndarray, y: np.ndarray, bins: int = 10):
    """Return bin centres, mean, std, counts."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    edges = np.linspace(x.min(), x.max(), bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    mean = np.full(bins, np.nan)
    std = np.full(bins, np.nan)
    n = np.zeros(bins, dtype=int)
    for i in range(bins):
        m = (x >= edges[i]) & (x < edges[i + 1] if i < bins - 1 else x <= edges[i + 1])
        n[i] = int(m.sum())
        if n[i] > 0:
            mean[i] = float(np.mean(y[m]))
            std[i] = float(np.std(y[m], ddof=0))
    return centres, mean, std, n


def try_parse_sobol_text(path: Path):
    """
    Very light parser: works if sobol.txt contains JSON-like blocks or lines like:
    sigma: S1=..., ST=...
    If parsing fails, we just return None.
    """
    if not path.exists():
        return None
    txt = path.read_text(encoding="utf-8").strip()
    if not txt:
        return None

    # Attempt JSON first
    try:
        obj = json.loads(txt)
        return obj
    except Exception:
        pass

    # Fallback: line parse
    rows = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        name, rest = line.split(":", 1)
        name = name.strip()
        rest = rest.replace(",", " ")
        s1 = None
        st = None
        for token in rest.split():
            if token.startswith("S1="):
                try: s1 = float(token.split("=", 1)[1])
                except: pass
            if token.startswith("ST="):
                try: st = float(token.split("=", 1)[1])
                except: pass
        if s1 is not None or st is not None:
            rows.append((name, s1, st))
    if rows:
        return {"rows": rows}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path(".ae_work"))
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    wd = args.work_dir
    dataset_csv = wd / "dataset.csv"
    pred_csv = wd / "predictions.csv"
    sobol_txt = wd / "sobol.txt"

    if not dataset_csv.exists():
        raise SystemExit(f"Missing {dataset_csv}. Run the glue script first.")

    df = pd.read_csv(dataset_csv)
    # expected columns: id, sigma, [max_displacement], [anisotropy], energy_ev, drms
    x_cols = [c for c in df.columns if c not in ("id", "energy_ev", "drms")]
    if "sigma" not in x_cols:
        raise SystemExit("dataset.csv must include 'sigma' column to make the main plots.")

    sigma = df["sigma"].to_numpy()
    energy = df["energy_ev"].to_numpy()
    drms = df["drms"].to_numpy()

    # 1) Energy vs sigma
    plt.figure()
    plt.scatter(sigma, energy, s=10)
    xc, ym, ys, n = binned_stats(sigma, energy, bins=args.bins)
    plt.plot(xc, ym)
    plt.fill_between(xc, ym - ys, ym + ys, alpha=0.2)
    plt.xlabel("sigma (Å)")
    plt.ylabel("Energy (eV)")
    plt.title("Energy vs sigma (raw + binned mean ± std)")
    plt.tight_layout()
    plt.savefig(wd / "plot_energy_vs_sigma.png", dpi=200)

    # 2) drms vs sigma
    plt.figure()
    plt.scatter(sigma, drms, s=10)
    xc, ym, ys, n = binned_stats(sigma, drms, bins=args.bins)
    plt.plot(xc, ym)
    plt.fill_between(xc, ym - ys, ym + ys, alpha=0.2)
    plt.xlabel("sigma (Å)")
    plt.ylabel("dRMS (Å)")
    plt.title("dRMS vs sigma (checks perturbation behaviour)")
    plt.tight_layout()
    plt.savefig(wd / "plot_drms_vs_sigma.png", dpi=200)

    # 3) Energy vs drms, coloured by sigma
    plt.figure()
    sc = plt.scatter(drms, energy, c=sigma, s=12)
    plt.colorbar(sc, label="sigma (Å)")
    plt.xlabel("dRMS (Å)")
    plt.ylabel("Energy (eV)")
    plt.title("Energy vs dRMS (colour = sigma)")
    plt.tight_layout()
    plt.savefig(wd / "plot_energy_vs_drms.png", dpi=200)

    # 4) Parity plot if predictions exist
    if pred_csv.exists():
        dp = pd.read_csv(pred_csv)
        # This script saved predictions for energy_hat only;
        # it might include energy_std_ev if UQ is available.
        yhat = dp["energy_hat_ev"].to_numpy()
        ystd = dp["energy_std_ev"].to_numpy() if "energy_std_ev" in dp.columns else None

        # We'll compare yhat distribution with training energy (not strict parity unless you saved truth for test).
        # If you later add test truth, switch to true-vs-pred.
        plt.figure()
        plt.hist(energy, bins=30, alpha=0.5, label="train energy (truth)")
        plt.hist(yhat, bins=30, alpha=0.5, label="test pred energy")
        plt.xlabel("Energy (eV)")
        plt.ylabel("count")
        plt.title("Energy distribution: truth (train) vs surrogate predictions (test)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(wd / "plot_energy_distribution_truth_vs_pred.png", dpi=200)

        # Uncertainty vs prediction magnitude (if available)
        if ystd is not None:
            plt.figure()
            plt.scatter(yhat, ystd, s=12)
            plt.xlabel("Predicted energy (eV)")
            plt.ylabel("Predicted std (eV)")
            plt.title("Surrogate uncertainty vs predicted energy")
            plt.tight_layout()
            plt.savefig(wd / "plot_uq_vs_pred.png", dpi=200)

    # 5) Sobol bar chart (best-effort parse)
    sobol = try_parse_sobol_text(sobol_txt)
    if sobol is not None:
        # simplest: accept {"rows": [(name, s1, st), ...]}
        rows = sobol.get("rows") if isinstance(sobol, dict) else None
        if rows:
            names = [r[0] for r in rows]
            s1 = [0.0 if r[1] is None else r[1] for r in rows]
            st = [0.0 if r[2] is None else r[2] for r in rows]

            x = np.arange(len(names))
            w = 0.35
            plt.figure()
            plt.bar(x - w / 2, s1, width=w, label="S1")
            plt.bar(x + w / 2, st, width=w, label="ST")
            plt.xticks(x, names, rotation=30, ha="right")
            plt.ylabel("Sobol index")
            plt.title("Sobol sensitivity (main vs total)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(wd / "plot_sobol.png", dpi=200)

    print("Saved plots to:")
    for p in sorted(wd.glob("plot_*.png")):
        print(" -", p)


if __name__ == "__main__":
    main()