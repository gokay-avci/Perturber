#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _q(x: np.ndarray, p: float) -> float:
    return float(np.percentile(x, p))


def _subtitle_from_run_summary(run_summary: dict) -> str:
    j = run_summary.get("janus", {})
    s = run_summary.get("sampling", {})
    ae = run_summary.get("autoemulate", {})
    model = ae.get("forced_models", ["?"])
    forced = model[0] if model else "?"
    return (
        f"janus: arch={j.get('arch','?')} model={j.get('model','?')} device={j.get('device','?')} dtype={j.get('dtype','?')} | "
        f"sampling: n_sigma={s.get('n_sigma','?')} repeats={s.get('n_repeats','?')} dist={s.get('dist','?')} max_disp={s.get('max_disp','?')}Å | "
        f"AE: {forced}"
    )


def _maybe_load_inputs(run_dir: Path) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame], dict]:
    raw_path = run_dir / "dataset_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing dataset_raw.csv in {run_dir}")
    df_raw = pd.read_csv(raw_path)

    df_agg = None
    agg_path = run_dir / "dataset_agg.csv"
    if agg_path.exists():
        df_agg = pd.read_csv(agg_path)

    df_pred = None
    pred_path = run_dir / "predictions.csv"
    if pred_path.exists():
        df_pred = pd.read_csv(pred_path)

    run_summary = {}
    rs_path = run_dir / "run_summary.json"
    if rs_path.exists():
        run_summary = _load_json(rs_path)

    return df_raw, df_agg, df_pred, run_summary


def _savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=240)
    plt.close()


def plot_raw_energy_vs_sigma(df_raw: pd.DataFrame, df_pred: Optional[pd.DataFrame], out: Path, title: str, subtitle: str) -> None:
    sigma = df_raw["sigma"].to_numpy(float)
    energy = df_raw["energy_ev"].to_numpy(float)

    plt.figure(figsize=(10.5, 6.2))
    plt.scatter(sigma, energy, s=14, alpha=0.85, label="raw samples (all repeats)")

    if df_pred is not None and "energy_ev_mean_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["energy_ev_mean_mu"].to_numpy(float)
        plt.plot(xg, mu, linewidth=2.3, label="GP mean (energy)")

        std_col = "energy_ev_mean_std"
        if std_col in df_pred.columns and np.isfinite(df_pred[std_col].to_numpy(float)).any():
            sd = df_pred[std_col].to_numpy(float)
            lo = mu - 1.96 * sd
            hi = mu + 1.96 * sd
            plt.fill_between(xg, lo, hi, alpha=0.18, label="GP 95% interval")

    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("energy (eV)")
    plt.legend()
    _savefig(out)


def plot_raw_drms_vs_sigma(df_raw: pd.DataFrame, df_pred: Optional[pd.DataFrame], out: Path, title: str, subtitle: str) -> None:
    sigma = df_raw["sigma"].to_numpy(float)
    dr = df_raw["drms"].to_numpy(float)

    plt.figure(figsize=(10.5, 6.2))
    plt.scatter(sigma, dr, s=14, alpha=0.85, label="raw samples (all repeats)")

    if df_pred is not None and "drms_mean_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["drms_mean_mu"].to_numpy(float)
        if np.isfinite(mu).any():
            plt.plot(xg, mu, linewidth=2.3, label="GP mean (dRMS)")
            std_col = "drms_mean_std"
            if std_col in df_pred.columns and np.isfinite(df_pred[std_col].to_numpy(float)).any():
                sd = df_pred[std_col].to_numpy(float)
                lo = mu - 1.96 * sd
                hi = mu + 1.96 * sd
                plt.fill_between(xg, lo, hi, alpha=0.18, label="GP 95% interval")

    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("dRMS (Å)")
    plt.legend()
    _savefig(out)


def plot_energy_vs_drms_coloured_by_sigma(df_raw: pd.DataFrame, out: Path, title: str, subtitle: str) -> None:
    sigma = df_raw["sigma"].to_numpy(float)
    energy = df_raw["energy_ev"].to_numpy(float)
    dr = df_raw["drms"].to_numpy(float)

    plt.figure(figsize=(10.5, 6.2))
    sc = plt.scatter(dr, energy, c=sigma, s=14, alpha=0.9)
    cb = plt.colorbar(sc)
    cb.set_label("sigma (Å)")
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("dRMS (Å)")
    plt.ylabel("energy (eV)")
    _savefig(out)


def plot_energy_distribution_by_sigma_bins(df_raw: pd.DataFrame, out: Path, title: str, subtitle: str, bins: int = 6) -> None:
    df = df_raw.copy()
    df["sigma_bin"] = pd.qcut(df["sigma"], q=bins, duplicates="drop")
    groups = list(df.groupby("sigma_bin", observed=True))

    plt.figure(figsize=(10.5, 6.2))
    for (b, g) in groups:
        plt.hist(g["energy_ev"].to_numpy(float), bins=35, alpha=0.25, label=str(b))
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("energy (eV)")
    plt.ylabel("count")
    plt.legend(fontsize=8)
    _savefig(out)


def plot_quantile_bands_energy_vs_sigma(df_raw: pd.DataFrame, df_pred: Optional[pd.DataFrame], out: Path, title: str, subtitle: str) -> None:
    df = df_raw.copy()
    by = df.groupby("sigma", observed=True)
    xs = np.array(sorted(by.groups.keys()), dtype=float)

    q10 = np.array([_q(by.get_group(x)["energy_ev"].to_numpy(float), 10) for x in xs])
    q50 = np.array([_q(by.get_group(x)["energy_ev"].to_numpy(float), 50) for x in xs])
    q90 = np.array([_q(by.get_group(x)["energy_ev"].to_numpy(float), 90) for x in xs])

    plt.figure(figsize=(10.5, 6.2))
    plt.fill_between(xs, q10, q90, alpha=0.20, label="raw P10–P90 band (per sigma)")
    plt.plot(xs, q50, linewidth=2.3, label="raw median (per sigma)")
    plt.scatter(df_raw["sigma"].to_numpy(float), df_raw["energy_ev"].to_numpy(float), s=10, alpha=0.25, label="raw points")

    if df_pred is not None and "energy_ev_mean_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["energy_ev_mean_mu"].to_numpy(float)
        plt.plot(xg, mu, linewidth=2.2, label="GP mean")
        std_col = "energy_ev_mean_std"
        if std_col in df_pred.columns and np.isfinite(df_pred[std_col].to_numpy(float)).any():
            sd = df_pred[std_col].to_numpy(float)
            plt.fill_between(xg, mu - 1.96 * sd, mu + 1.96 * sd, alpha=0.14, label="GP 95% interval")

    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("energy (eV)")
    plt.legend()
    _savefig(out)


def plot_raw_telemetry_panel(df_raw: pd.DataFrame, out: Path, title: str, subtitle: str) -> None:
    sigma = df_raw["sigma"].to_numpy(float)
    energy = df_raw["energy_ev"].to_numpy(float)
    dr = df_raw["drms"].to_numpy(float)

    plt.figure(figsize=(11.0, 6.2))
    plt.scatter(sigma, dr, s=14, alpha=0.60, label="dRMS (raw)")
    plt.scatter(sigma, energy, s=14, alpha=0.60, label="energy (raw)")
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("value (mixed units)")
    plt.legend()
    _savefig(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone plot maker for nanocluster AE runs (uses all raw points).")
    p.add_argument("--run-dir", type=str, default=".", help="Directory containing dataset_raw.csv etc (default: current).")
    p.add_argument("--out-dir", type=str, default="plots", help="Output plots directory (default: ./plots).")
    p.add_argument("--sigma-bins", type=int, default=6, help="How many quantile bins for sigma-binned histograms.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    out_dir = (run_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw, df_agg, df_pred, run_summary = _maybe_load_inputs(run_dir)
    subtitle = _subtitle_from_run_summary(run_summary) if run_summary else f"run_dir={run_dir}"

    required = {"sigma", "energy_ev", "drms"}
    missing = required - set(df_raw.columns)
    if missing:
        raise ValueError(f"dataset_raw.csv is missing columns: {sorted(missing)}")

    plot_raw_energy_vs_sigma(
        df_raw=df_raw,
        df_pred=df_pred,
        out=out_dir / "raw_energy_vs_sigma.png",
        title="Energy vs sigma (all raw points)",
        subtitle=subtitle,
    )

    plot_raw_drms_vs_sigma(
        df_raw=df_raw,
        df_pred=df_pred,
        out=out_dir / "raw_drms_vs_sigma.png",
        title="dRMS vs sigma (all raw points)",
        subtitle=subtitle,
    )

    plot_energy_vs_drms_coloured_by_sigma(
        df_raw=df_raw,
        out=out_dir / "raw_energy_vs_drms_coloured_by_sigma.png",
        title="Energy vs dRMS (colour = sigma, all raw points)",
        subtitle=subtitle,
    )

    plot_energy_distribution_by_sigma_bins(
        df_raw=df_raw,
        out=out_dir / "energy_distribution_by_sigma_bins.png",
        title="Energy distributions across sigma bins (all raw points)",
        subtitle=subtitle,
        bins=int(args.sigma_bins),
    )

    plot_quantile_bands_energy_vs_sigma(
        df_raw=df_raw,
        df_pred=df_pred,
        out=out_dir / "energy_quantile_bands_vs_sigma.png",
        title="Energy vs sigma with raw quantile bands (P10–P90) + optional GP overlay",
        subtitle=subtitle,
    )

    plot_raw_telemetry_panel(
        df_raw=df_raw,
        out=out_dir / "raw_telemetry_panel.png",
        title="Raw telemetry panel (energy + dRMS vs sigma)",
        subtitle=subtitle,
    )

    manifest = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "inputs_found": {
            "dataset_raw_csv": True,
            "dataset_agg_csv": (df_agg is not None),
            "predictions_csv": (df_pred is not None),
            "run_summary_json": bool(run_summary),
        },
        "plots": sorted([p.name for p in out_dir.glob("*.png")]),
    }
    (out_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest['plots'])} plots to: {out_dir}")
    print(f"Manifest: {out_dir / 'plot_manifest.json'}")


if __name__ == "__main__":
    main()