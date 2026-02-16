#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _ensure_cols(df: pd.DataFrame, cols: Tuple[str, ...], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _subtitle_from_run_summary(run_summary: dict, fallback: str) -> str:
    if not run_summary:
        return fallback
    j = run_summary.get("janus", {})
    s = run_summary.get("sampling", {})
    ae = run_summary.get("autoemulate", {})
    forced = "?"
    fm = ae.get("forced_models")
    if isinstance(fm, list) and fm:
        forced = str(fm[0])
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
    plt.savefig(path, dpi=260)
    plt.close()


def _nearest_interp_1d(x_grid: np.ndarray, y_grid: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    xg = np.asarray(x_grid, float).reshape(-1)
    yg = np.asarray(y_grid, float).reshape(-1)
    xq = np.asarray(x_query, float).reshape(-1)
    if xg.size == 0:
        return np.full_like(xq, np.nan, dtype=float)
    idx = np.searchsorted(xg, xq, side="left")
    idx = np.clip(idx, 0, xg.size - 1)
    left = np.clip(idx - 1, 0, xg.size - 1)
    right = idx
    choose_right = np.abs(xg[right] - xq) <= np.abs(xg[left] - xq)
    out = np.where(choose_right, yg[right], yg[left])
    return out.astype(float)


def plot_raw_energy_vs_sigma(df_raw: pd.DataFrame, df_pred: Optional[pd.DataFrame], out: Path, title: str, subtitle: str) -> None:
    sigma = df_raw["sigma"].to_numpy(float)
    energy = df_raw["energy_ev"].to_numpy(float)
    plt.figure(figsize=(10.6, 6.2))
    plt.scatter(sigma, energy, s=14, alpha=0.85, label="raw samples (all repeats)")
    if df_pred is not None and "energy_ev_mean_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["energy_ev_mean_mu"].to_numpy(float)
        plt.plot(xg, mu, linewidth=2.4, label="GP mean (energy)")
        if "energy_ev_mean_std" in df_pred.columns:
            sd = df_pred["energy_ev_mean_std"].to_numpy(float)
            if np.isfinite(sd).any():
                plt.fill_between(xg, mu - 1.96 * sd, mu + 1.96 * sd, alpha=0.18, label="GP 95% interval")
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("energy (eV)")
    plt.legend()
    _savefig(out)


def plot_raw_drms_vs_sigma(df_raw: pd.DataFrame, df_pred: Optional[pd.DataFrame], out: Path, title: str, subtitle: str) -> None:
    sigma = df_raw["sigma"].to_numpy(float)
    dr = df_raw["drms"].to_numpy(float)
    plt.figure(figsize=(10.6, 6.2))
    plt.scatter(sigma, dr, s=14, alpha=0.85, label="raw samples (all repeats)")
    if df_pred is not None and "drms_mean_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["drms_mean_mu"].to_numpy(float)
        if np.isfinite(mu).any():
            plt.plot(xg, mu, linewidth=2.4, label="GP mean (dRMS)")
            if "drms_mean_std" in df_pred.columns:
                sd = df_pred["drms_mean_std"].to_numpy(float)
                if np.isfinite(sd).any():
                    plt.fill_between(xg, mu - 1.96 * sd, mu + 1.96 * sd, alpha=0.18, label="GP 95% interval")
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
    plt.figure(figsize=(10.6, 6.2))
    sc = plt.scatter(dr, energy, c=sigma, s=14, alpha=0.9)
    cb = plt.colorbar(sc)
    cb.set_label("sigma (Å)")
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("dRMS (Å)")
    plt.ylabel("energy (eV)")
    _savefig(out)


def plot_energy_distribution_by_sigma_bins_swapped_axes(
    df_raw: pd.DataFrame,
    out: Path,
    title: str,
    subtitle: str,
    bins: int = 6,
) -> None:
    df = df_raw.copy()
    df["sigma_bin"] = pd.qcut(df["sigma"], q=bins, duplicates="drop")
    groups = list(df.groupby("sigma_bin", observed=True))

    plt.figure(figsize=(10.6, 6.4))
    for (b, g) in groups:
        plt.hist(g["energy_ev"].to_numpy(float), bins=36, alpha=0.25, orientation="horizontal", label=str(b))
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("count")
    plt.ylabel("energy (eV)")
    plt.legend(fontsize=8)
    _savefig(out)


def plot_quantile_bands_energy_vs_sigma(df_raw: pd.DataFrame, df_pred: Optional[pd.DataFrame], out: Path, title: str, subtitle: str) -> None:
    df = df_raw.copy()
    by = df.groupby("sigma", observed=True)
    xs = np.array(sorted(by.groups.keys()), dtype=float)
    q10 = np.array([np.percentile(by.get_group(x)["energy_ev"].to_numpy(float), 10) for x in xs], dtype=float)
    q50 = np.array([np.percentile(by.get_group(x)["energy_ev"].to_numpy(float), 50) for x in xs], dtype=float)
    q90 = np.array([np.percentile(by.get_group(x)["energy_ev"].to_numpy(float), 90) for x in xs], dtype=float)

    plt.figure(figsize=(10.6, 6.2))
    plt.fill_between(xs, q10, q90, alpha=0.20, label="raw P10–P90 band (per sigma)")
    plt.plot(xs, q50, linewidth=2.4, label="raw median (per sigma)")
    plt.scatter(df_raw["sigma"].to_numpy(float), df_raw["energy_ev"].to_numpy(float), s=10, alpha=0.25, label="raw points")

    if df_pred is not None and "energy_ev_mean_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["energy_ev_mean_mu"].to_numpy(float)
        plt.plot(xg, mu, linewidth=2.2, label="GP mean")
        if "energy_ev_mean_std" in df_pred.columns:
            sd = df_pred["energy_ev_mean_std"].to_numpy(float)
            if np.isfinite(sd).any():
                plt.fill_between(xg, mu - 1.96 * sd, mu + 1.96 * sd, alpha=0.14, label="GP 95% interval")

    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("energy (eV)")
    plt.legend()
    _savefig(out)


def plot_stable_frac_vs_sigma_raw(
    df_raw: pd.DataFrame,
    out: Path,
    title: str,
    subtitle: str,
    stable_drms_threshold: float,
    df_pred: Optional[pd.DataFrame] = None,
) -> None:
    df = df_raw.copy()
    df["is_stable"] = (df["drms"].to_numpy(float) <= stable_drms_threshold).astype(int)
    by = df.groupby("sigma", observed=True)["is_stable"]
    xs = np.array(sorted(by.groups.keys()), dtype=float)
    frac = np.array([float(by.get_group(x).mean()) for x in xs], dtype=float)

    n_per = df.groupby("sigma", observed=True).size().reindex(xs).to_numpy(float)
    se = np.sqrt(np.maximum(frac * (1.0 - frac) / np.maximum(n_per, 1.0), 0.0))
    lo = np.clip(frac - 1.96 * se, 0.0, 1.0)
    hi = np.clip(frac + 1.96 * se, 0.0, 1.0)

    plt.figure(figsize=(10.6, 6.2))
    plt.scatter(df["sigma"].to_numpy(float), df["is_stable"].to_numpy(float), s=10, alpha=0.18, label="raw stable indicator (0/1)")
    plt.plot(xs, frac, linewidth=2.4, label="stable fraction (per sigma)")
    plt.fill_between(xs, lo, hi, alpha=0.18, label="approx 95% CI (binomial)")

    if df_pred is not None and "stable_frac_mu" in df_pred.columns:
        xg = df_pred["sigma"].to_numpy(float)
        mu = df_pred["stable_frac_mu"].to_numpy(float)
        if np.isfinite(mu).any():
            plt.plot(xg, mu, linewidth=2.2, label="GP mean (stable frac)")
            if "stable_frac_std" in df_pred.columns:
                sd = df_pred["stable_frac_std"].to_numpy(float)
                if np.isfinite(sd).any():
                    plt.fill_between(xg, mu - 1.96 * sd, mu + 1.96 * sd, alpha=0.12, label="GP 95% interval")

    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel("stable fraction / indicator")
    plt.ylim(-0.05, 1.05)
    plt.legend()
    _savefig(out)


def plot_raw_parity_from_gp_at_sigma(
    df_raw: pd.DataFrame,
    df_pred: pd.DataFrame,
    out: Path,
    target: str,
    title: str,
    subtitle: str,
    xlabel: str,
    ylabel: str,
) -> None:
    _ensure_cols(df_pred, ("sigma",), "predictions.csv")
    sigma_raw = df_raw["sigma"].to_numpy(float)

    if target == "energy":
        y_true = df_raw["energy_ev"].to_numpy(float)
        mu_col = "energy_ev_mean_mu"
    elif target == "drms":
        y_true = df_raw["drms"].to_numpy(float)
        mu_col = "drms_mean_mu"
    else:
        raise ValueError("target must be 'energy' or 'drms'")

    if mu_col not in df_pred.columns:
        raise ValueError(f"predictions.csv missing {mu_col}, cannot make parity plot for {target}")

    xg = df_pred["sigma"].to_numpy(float)
    yg = df_pred[mu_col].to_numpy(float)
    y_pred = _nearest_interp_1d(xg, yg, sigma_raw)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]

    if yt.size == 0:
        raise RuntimeError("No finite points for parity plot")

    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))
    pad = 0.06 * (hi - lo + 1e-12)
    lo -= pad
    hi += pad

    plt.figure(figsize=(7.4, 7.4))
    plt.scatter(yt, yp, s=16, alpha=0.70, label=f"raw points (n={yt.size})")
    plt.plot([lo, hi], [lo, hi], linewidth=2.2, label="y = x")
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.legend()
    _savefig(out)


def plot_raw_residuals_vs_sigma(
    df_raw: pd.DataFrame,
    df_pred: pd.DataFrame,
    out: Path,
    target: str,
    title: str,
    subtitle: str,
) -> None:
    sigma_raw = df_raw["sigma"].to_numpy(float)

    if target == "energy":
        y_true = df_raw["energy_ev"].to_numpy(float)
        mu_col = "energy_ev_mean_mu"
        ylabel = "residual (eV)"
    elif target == "drms":
        y_true = df_raw["drms"].to_numpy(float)
        mu_col = "drms_mean_mu"
        ylabel = "residual (Å)"
    else:
        raise ValueError("target must be 'energy' or 'drms'")

    if mu_col not in df_pred.columns:
        return

    xg = df_pred["sigma"].to_numpy(float)
    yg = df_pred[mu_col].to_numpy(float)
    y_pred = _nearest_interp_1d(xg, yg, sigma_raw)
    resid = y_true - y_pred

    mask = np.isfinite(sigma_raw) & np.isfinite(resid)
    plt.figure(figsize=(10.6, 6.2))
    plt.scatter(sigma_raw[mask], resid[mask], s=12, alpha=0.65, label="raw residuals (y_raw - GP_mean)")
    plt.axhline(0.0, linewidth=2.0)
    plt.title(title)
    plt.suptitle(subtitle, y=0.94, fontsize=10)
    plt.xlabel("sigma (Å)")
    plt.ylabel(ylabel)
    plt.legend()
    _savefig(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone plot maker for nanocluster AE runs (uses all raw points).")
    p.add_argument("--run-dir", type=str, default=".", help="Directory containing dataset_raw.csv etc (default: current).")
    p.add_argument("--out-dir", type=str, default="plots", help="Output plots directory (default: ./plots).")
    p.add_argument("--sigma-bins", type=int, default=6, help="Quantile bins for sigma-binned distributions.")
    p.add_argument("--stable-drms-threshold", type=float, default=None, help="Override stability threshold (Å).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    out_dir = (run_dir / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw, _df_agg, df_pred, run_summary = _maybe_load_inputs(run_dir)
    _ensure_cols(df_raw, ("sigma", "energy_ev", "drms"), "dataset_raw.csv")

    fallback_sub = f"run_dir={run_dir}"
    subtitle = _subtitle_from_run_summary(run_summary, fallback_sub)

    stable_thr = None
    if args.stable_drms_threshold is not None:
        stable_thr = float(args.stable_drms_threshold)
    else:
        if run_summary:
            stable_thr = float(run_summary.get("sampling", {}).get("stable_drms_threshold", 0.10))
        else:
            stable_thr = 0.10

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

    plot_energy_distribution_by_sigma_bins_swapped_axes(
        df_raw=df_raw,
        out=out_dir / "energy_distribution_by_sigma_bins_swapped_axes.png",
        title="Energy distributions across sigma bins (swapped axes, all raw points)",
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

    plot_stable_frac_vs_sigma_raw(
        df_raw=df_raw,
        df_pred=df_pred,
        out=out_dir / "stable_frac_vs_sigma_raw.png",
        title=f"Stable fraction vs sigma (stable if dRMS ≤ {stable_thr:.2f} Å)",
        subtitle=subtitle,
        stable_drms_threshold=stable_thr,
    )

    if df_pred is not None:
        if "energy_ev_mean_mu" in df_pred.columns:
            plot_raw_parity_from_gp_at_sigma(
                df_raw=df_raw,
                df_pred=df_pred,
                out=out_dir / "parity_energy_raw_vs_gp_mean.png",
                target="energy",
                title="Parity (non-aggregated): raw energy vs GP mean at same sigma",
                subtitle=subtitle,
                xlabel="raw energy (eV)",
                ylabel="GP mean energy at sigma (eV)",
            )
            plot_raw_residuals_vs_sigma(
                df_raw=df_raw,
                df_pred=df_pred,
                out=out_dir / "residuals_energy_raw_minus_gp_vs_sigma.png",
                target="energy",
                title="Residuals (non-aggregated): raw energy − GP mean vs sigma",
                subtitle=subtitle,
            )

        if "drms_mean_mu" in df_pred.columns:
            plot_raw_parity_from_gp_at_sigma(
                df_raw=df_raw,
                df_pred=df_pred,
                out=out_dir / "parity_drms_raw_vs_gp_mean.png",
                target="drms",
                title="Parity (non-aggregated): raw dRMS vs GP mean at same sigma",
                subtitle=subtitle,
                xlabel="raw dRMS (Å)",
                ylabel="GP mean dRMS at sigma (Å)",
            )
            plot_raw_residuals_vs_sigma(
                df_raw=df_raw,
                df_pred=df_pred,
                out=out_dir / "residuals_drms_raw_minus_gp_vs_sigma.png",
                target="drms",
                title="Residuals (non-aggregated): raw dRMS − GP mean vs sigma",
                subtitle=subtitle,
            )

    manifest: Dict[str, object] = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "inputs_found": {
            "dataset_raw_csv": True,
            "predictions_csv": (df_pred is not None),
            "run_summary_json": bool(run_summary),
        },
        "stable_drms_threshold_used": float(stable_thr),
        "plots": sorted([p.name for p in out_dir.glob("*.png")]),
    }
    (out_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest['plots'])} plots to: {out_dir}")
    print(f"Manifest: {out_dir / 'plot_manifest.json'}")


if __name__ == "__main__":
    main()