"""Visualization module for BTC Monte Carlo simulation results."""

from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # Non-GUI backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns

# Set seaborn style for clean, professional plots
sns.set_style("whitegrid")
sns.set_palette("deep")


def compute_stats_from_paths(paths: pd.DataFrame, percentiles: List[float] = None) -> Dict:
    """
    Compute summary statistics from Monte Carlo paths DataFrame.

    This function treats the paths DataFrame as the source of truth for statistics,
    enabling backward compatibility when meta.json has incomplete stats.

    Args:
        paths: DataFrame of simulation paths (days × paths)
        percentiles: List of percentiles to compute (0-1 range).
                    Defaults to [0.05, 0.25, 0.5, 0.75, 0.95]

    Returns:
        Dictionary with keys:
            - mean_path: List[float] (mean per day)
            - median_path: List[float] (median per day)
            - percentile_X: List[float] for each percentile (per day)
            - final_price_mean: float
            - final_price_median: float
            - final_price_std: float

    Raises:
        ValueError: If paths DataFrame is empty or percentiles are invalid
    """
    if paths.empty:
        raise ValueError("Paths DataFrame cannot be empty")

    if percentiles is None:
        percentiles = [0.05, 0.25, 0.5, 0.75, 0.95]

    # Validate percentiles
    for p in percentiles:
        if not 0 < p < 1:
            raise ValueError(f"Percentile {p} must be between 0 and 1 exclusive")

    stats = {
        "mean_path": paths.mean(axis=1).tolist(),
        "median_path": paths.median(axis=1).tolist(),
        "final_price_mean": float(paths.iloc[-1].mean()),
        "final_price_median": float(paths.iloc[-1].median()),
        "final_price_std": float(paths.iloc[-1].std()),
    }

    # Compute percentiles
    for p in percentiles:
        percentile_key = f"percentile_{int(p * 100)}"
        stats[percentile_key] = paths.quantile(p, axis=1).tolist()

    return stats


def plot_historical_prices(prices: pd.Series, output_path: Path, dpi: int = 150) -> None:
    """
    Plot historical OHLC close prices as line chart.

    Args:
        prices: Historical price time series
        output_path: Path to save PNG file
        dpi: Resolution for output image

    Raises:
        OSError: If file write fails
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(prices.index, prices.values, linewidth=2, color="steelblue")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Price (USD)", fontsize=12)
    ax.set_title("Historical BTC Prices", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Plotter: Cannot save historical prices plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
            f"  Fix: Check directory permissions or disk space"
        ) from e


def plot_mc_paths(
    historical_prices: pd.Series,
    mc_paths: pd.DataFrame,
    stats: Dict,
    output_path: Path,
    max_paths: int = 100,
    dpi: int = 150,
) -> None:
    """
    Plot Monte Carlo simulation paths with confidence bands.

    Shows historical data, sample of simulated paths, mean path,
    and confidence bands using lowest/highest percentiles.

    Args:
        historical_prices: Historical price time series
        mc_paths: DataFrame with simulation paths (days x paths)
        stats: Dictionary with mean_path and percentile keys
        output_path: Path to save PNG file
        max_paths: Maximum number of paths to display (for readability)
        dpi: Resolution for output image

    Raises:
        OSError: If file write fails
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot historical prices
    ax.plot(
        historical_prices.index,
        historical_prices.values,
        linewidth=2,
        color="black",
        label="Historical",
    )

    # Create date range for forecast (continuation from last historical date)
    last_date = historical_prices.index[-1]
    forecast_dates = pd.date_range(start=last_date, periods=len(mc_paths) + 1, freq="D")[1:]

    # Sample paths if too many
    num_paths = mc_paths.shape[1]
    if num_paths > max_paths:
        sample_indices = np.random.choice(num_paths, max_paths, replace=False)
        sample_paths = mc_paths.iloc[:, sample_indices]
    else:
        sample_paths = mc_paths

    # Plot sample paths (light color, low alpha)
    for col in sample_paths.columns:
        ax.plot(
            forecast_dates,
            sample_paths[col].values,
            linewidth=0.5,
            color="gray",
            alpha=0.2,
        )

    # Plot mean path (bold line)
    ax.plot(
        forecast_dates,
        stats["mean_path"],
        linewidth=2,
        color="red",
        label="Mean Forecast",
    )

    # Plot confidence bands (shaded area) - use lowest and highest percentiles
    percentile_keys = sorted(
        [k for k in stats.keys() if k.startswith("percentile_")],
        key=lambda x: int(x.replace("percentile_", "")),
    )
    if len(percentile_keys) >= 2:
        lower_key = percentile_keys[0]
        upper_key = percentile_keys[-1]
        lower_pct = lower_key.replace("percentile_", "")
        upper_pct = upper_key.replace("percentile_", "")

        ax.fill_between(
            forecast_dates,
            stats[lower_key],
            stats[upper_key],
            color="red",
            alpha=0.2,
            label=f"{lower_pct}th-{upper_pct}th Percentile",
        )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Price (USD)", fontsize=12)
    ax.set_title("Monte Carlo Simulation Paths", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Plotter: Cannot save MC paths plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
            f"  Fix: Check directory permissions or disk space"
        ) from e


def plot_final_distribution(
    mc_paths: pd.DataFrame, stats: Dict, output_path: Path, dpi: int = 150
) -> None:
    """
    Plot histogram of final day prices across all simulations.

    Args:
        mc_paths: DataFrame with simulation paths (days x paths)
        stats: Dictionary with final_price_mean, final_price_median
        output_path: Path to save PNG file
        dpi: Resolution for output image

    Raises:
        OSError: If file write fails
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Get final prices (last day across all paths)
    final_prices = mc_paths.iloc[-1, :]

    # Plot histogram
    ax.hist(final_prices, bins=50, color="steelblue", alpha=0.7, edgecolor="black")

    # Add vertical lines for mean and median
    ax.axvline(
        stats["final_price_mean"],
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean: ${stats['final_price_mean']:.2f}",
    )
    ax.axvline(
        stats["final_price_median"],
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"Median: ${stats['final_price_median']:.2f}",
    )

    ax.set_xlabel("Final Price (USD)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Final Price Distribution", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Plotter: Cannot save final distribution plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
            f"  Fix: Check directory permissions or disk space"
        ) from e


def plot_returns(prices: pd.Series, output_path: Path, window: int = 30, dpi: int = 150) -> None:
    """
    Plot 30-day rolling returns time series.

    Args:
        prices: Historical price time series
        output_path: Path to save PNG file
        window: Rolling window size in days (default: 30)
        dpi: Resolution for output image

    Raises:
        OSError: If file write fails
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate rolling returns
    rolling_returns = prices.pct_change(window).dropna()

    ax.plot(rolling_returns.index, rolling_returns.values, linewidth=1.5, color="darkgreen")
    ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Rolling Return", fontsize=12)
    ax.set_title(f"{window}-Day Rolling Returns", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Format y-axis as percentage
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Plotter: Cannot save returns plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
            f"  Fix: Check directory permissions or disk space"
        ) from e


def plot_statistics(stats: Dict, config: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Create text-based statistics panel plot.

    Args:
        stats: Dictionary with simulation statistics
        config: Configuration dictionary with MC parameters
        output_path: Path to save PNG file
        dpi: Resolution for output image

    Raises:
        OSError: If file write fails
    """
    from btc_mc.utils import clean_numerical_noise

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")

    # Clean stats for display
    cleaned_stats = clean_numerical_noise(stats)

    # Build statistics text
    stats_text = [
        "Monte Carlo Simulation Summary",
        "=" * 50,
        "",
        "Configuration:",
        f"  Forecast Days: {config.get('mc', {}).get('forecast_days', 'N/A')}",
        f"  Number of Paths: {config.get('mc', {}).get('num_paths', 'N/A')}",
        f"  Random Seed: {config.get('mc', {}).get('random_seed', 'N/A')}",
        "",
        "Final Price Statistics:",
        f"  Mean: ${cleaned_stats.get('final_price_mean', 0):.2f}",
        f"  Median: ${cleaned_stats.get('final_price_median', 0):.2f}",
        f"  Std Dev: ${cleaned_stats.get('final_price_std', 0):.2f}",
        "",
        "Percentiles (Final Price):",
    ]

    # Add percentiles dynamically (iterate over available percentiles in cleaned_stats)
    percentile_keys = sorted(
        [k for k in cleaned_stats.keys() if k.startswith("percentile_")],
        key=lambda x: int(x.replace("percentile_", "")),
    )
    for key in percentile_keys:
        pct = key.replace("percentile_", "")
        value = cleaned_stats[key][-1]  # Last day (final price)
        label = "Median" if pct == "50" else pct + "th"
        stats_text.append(f"  {label}: ${value:.2f}")

    # Display text on plot
    ax.text(
        0.1,
        0.9,
        "\n".join(stats_text),
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
    )

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Plotter: Cannot save statistics plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
            f"  Fix: Check directory permissions or disk space"
        ) from e


def plot_all(
    historical_prices: pd.Series,
    mc_paths: pd.DataFrame,
    stats: Dict,
    config: Dict,
    plots_dir: Path,
    dpi: int = 150,
) -> List[Path]:
    """
    Generate all standard plots and save to plots directory.

    Creates 5 plots:
    1. Historical prices line chart
    2. MC paths with confidence bands
    3. Final price distribution histogram
    4. 30-day rolling returns
    5. Statistics summary panel

    Args:
        historical_prices: Historical price time series
        mc_paths: DataFrame with simulation paths
        stats: Dictionary with simulation statistics
        config: Configuration dictionary
        plots_dir: Directory to save plots
        dpi: Resolution for output images

    Returns:
        List of paths to created plot files

    Raises:
        OSError: If any plot creation fails
    """
    plot_files = []

    # Ensure plots directory exists
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Historical prices
    path_hist = plots_dir / "01_historical_prices.png"
    plot_historical_prices(historical_prices, path_hist, dpi=dpi)
    plot_files.append(path_hist)

    # 2. MC paths with confidence bands
    path_mc = plots_dir / "02_mc_paths.png"
    plot_mc_paths(historical_prices, mc_paths, stats, path_mc, dpi=dpi)
    plot_files.append(path_mc)

    # 3. Final distribution histogram
    path_dist = plots_dir / "03_final_distribution.png"
    plot_final_distribution(mc_paths, stats, path_dist, dpi=dpi)
    plot_files.append(path_dist)

    # 4. Rolling returns
    path_returns = plots_dir / "04_returns.png"
    plot_returns(historical_prices, path_returns, window=30, dpi=dpi)
    plot_files.append(path_returns)

    # 5. Statistics panel
    path_stats = plots_dir / "05_statistics.png"
    plot_statistics(stats, config, path_stats, dpi=dpi)
    plot_files.append(path_stats)

    return plot_files
