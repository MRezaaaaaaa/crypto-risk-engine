"""GARCH diagnostic plot generation module."""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Set consistent plot style
plt.style.use("seaborn-v0_8-whitegrid")


def plot_volatility(conditional_vol: pd.Series, output_path: Path, dpi: int = 150):
    """
    Generate conditional volatility time series plot.

    Args:
        conditional_vol: Series of conditional volatility (σ̂_t)
        output_path: Path to save volatility.png
        dpi: Resolution in dots per inch (default: 150)
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot conditional volatility (already in percentage from arch library)
    ax.plot(conditional_vol.index, conditional_vol.values, linewidth=1.5, color="#2E86AB")

    ax.set_title("GARCH(1,1) Conditional Volatility", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Conditional Volatility (%)", fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(residuals: pd.Series, output_path: Path, dpi: int = 150):
    """
    Generate standardized residuals time series plot.

    Args:
        residuals: Series of standardized residuals (ẑ_t)
        output_path: Path to save residuals.png
        dpi: Resolution in dots per inch
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot residuals
    ax.plot(residuals.index, residuals.values, linewidth=0.8, color="#A23B72", alpha=0.7)

    # Add reference lines
    ax.axhline(y=0, color="black", linestyle="-", linewidth=1.0, alpha=0.5)
    ax.axhline(y=2, color="red", linestyle="--", linewidth=0.8, alpha=0.5, label="±2σ bounds")
    ax.axhline(y=-2, color="red", linestyle="--", linewidth=0.8, alpha=0.5)

    ax.set_title("Standardized Residuals", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Standardized Residuals (ẑ_t)", fontsize=12)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_acf_pacf(residuals: pd.Series, output_path: Path, lags: int = 20, dpi: int = 150):
    """
    Generate ACF/PACF plots for residuals and squared residuals (2x2 grid).

    Args:
        residuals: Series of standardized residuals (ẑ_t)
        output_path: Path to save acf_pacf.png
        lags: Number of lags to display (default: 20)
        dpi: Resolution in dots per inch
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Compute squared residuals
    residuals_squared = residuals**2

    # ACF of residuals (top-left)
    plot_acf(residuals.dropna(), lags=lags, ax=axes[0, 0], alpha=0.05)
    axes[0, 0].set_title("ACF of Residuals (ẑ_t)", fontsize=12, fontweight="bold")
    axes[0, 0].set_xlabel("Lag", fontsize=10)
    axes[0, 0].set_ylabel("Autocorrelation", fontsize=10)

    # PACF of residuals (top-right)
    plot_pacf(residuals.dropna(), lags=lags, ax=axes[0, 1], alpha=0.05, method="ywm")
    axes[0, 1].set_title("PACF of Residuals (ẑ_t)", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Lag", fontsize=10)
    axes[0, 1].set_ylabel("Partial Autocorrelation", fontsize=10)

    # ACF of squared residuals (bottom-left)
    plot_acf(residuals_squared.dropna(), lags=lags, ax=axes[1, 0], alpha=0.05)
    axes[1, 0].set_title("ACF of Squared Residuals (ẑ²_t)", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Lag", fontsize=10)
    axes[1, 0].set_ylabel("Autocorrelation", fontsize=10)

    # PACF of squared residuals (bottom-right)
    plot_pacf(residuals_squared.dropna(), lags=lags, ax=axes[1, 1], alpha=0.05, method="ywm")
    axes[1, 1].set_title("PACF of Squared Residuals (ẑ²_t)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Lag", fontsize=10)
    axes[1, 1].set_ylabel("Partial Autocorrelation", fontsize=10)

    plt.suptitle(
        "ACF/PACF of Residuals and Squared Residuals", fontsize=14, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_qq(
    residuals: pd.Series, distribution: str, output_path: Path, dpi: int = 150
):
    """
    Generate QQ-plot comparing residuals to theoretical distribution.

    Args:
        residuals: Series of standardized residuals (ẑ_t)
        distribution: Distribution type ("normal" or "studentst")
        output_path: Path to save qq_plot.png
        dpi: Resolution in dots per inch
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Generate QQ-plot
    if distribution == "normal":
        stats.probplot(residuals.dropna(), dist="norm", plot=ax)
        dist_label = "Normal Distribution"
    else:
        # For Student-t, use normal as approximation (would need df parameter for exact)
        stats.probplot(residuals.dropna(), dist="norm", plot=ax)
        dist_label = "Student-t Distribution (approx.)"

    ax.set_title(f"QQ-Plot: Residuals vs {dist_label}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Theoretical Quantiles", fontsize=12)
    ax.set_ylabel("Sample Quantiles", fontsize=12)
    ax.grid(True, alpha=0.3)

    # Adjust line color for better visibility
    line = ax.get_lines()[0]
    line.set_color("#2E86AB")
    line.set_linewidth(1.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_histogram(
    residuals: pd.Series, distribution: str, output_path: Path, dpi: int = 150
):
    """
    Generate histogram of residuals with fitted distribution overlay.

    Args:
        residuals: Series of standardized residuals (ẑ_t)
        distribution: Distribution type ("normal" or "studentst")
        output_path: Path to save histogram.png
        dpi: Resolution in dots per inch
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot histogram
    residuals_clean = residuals.dropna()
    n, bins, patches = ax.hist(
        residuals_clean,
        bins=50,
        density=True,
        alpha=0.7,
        color="#A23B72",
        edgecolor="black",
        label="Empirical",
    )

    # Overlay theoretical distribution
    x = np.linspace(residuals_clean.min(), residuals_clean.max(), 200)
    if distribution == "normal":
        mu, sigma = residuals_clean.mean(), residuals_clean.std()
        pdf = stats.norm.pdf(x, mu, sigma)
        ax.plot(x, pdf, "r-", linewidth=2, label=f"Normal(μ={mu:.2f}, σ={sigma:.2f})")
    else:
        # For Student-t, use normal approximation (would need df for exact fit)
        mu, sigma = residuals_clean.mean(), residuals_clean.std()
        pdf = stats.norm.pdf(x, mu, sigma)
        ax.plot(x, pdf, "r-", linewidth=2, label=f"Student-t (approx.)")

    ax.set_title("Histogram of Standardized Residuals", fontsize=14, fontweight="bold")
    ax.set_xlabel("Residuals (ẑ_t)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_forecast(
    in_sample_tail: List[Dict],
    forecasts: List[Dict],
    output_path: Path,
    dpi: int = 150,
):
    """
    Generate volatility forecast plot with in-sample tail for continuity.

    Args:
        in_sample_tail: List of dicts with {"date": str, "volatility": float}
        forecasts: List of dicts with {"step": int, "volatility": float, "variance": float}
        output_path: Path to save forecast.png
        dpi: Resolution in dots per inch
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Parse in-sample tail
    in_sample_dates = [pd.to_datetime(d["date"]) for d in in_sample_tail]
    in_sample_vols = [d["volatility"] for d in in_sample_tail]

    # Create forecast dates (continuing from last in-sample date)
    last_date = in_sample_dates[-1]
    forecast_dates = pd.date_range(start=last_date, periods=len(forecasts) + 1, freq="D")[1:]
    forecast_vols = [f["volatility"] for f in forecasts]

    # Plot in-sample tail
    ax.plot(
        in_sample_dates,
        in_sample_vols,
        linewidth=1.5,
        color="#2E86AB",
        label="In-Sample Conditional Volatility",
    )

    # Plot forecast
    ax.plot(
        forecast_dates,
        forecast_vols,
        linewidth=1.5,
        color="#F18F01",
        linestyle="--",
        label="Forecast",
    )

    # Add vertical line at forecast start
    ax.axvline(x=last_date, color="gray", linestyle=":", linewidth=1.5, alpha=0.7)

    ax.set_title("GARCH Volatility Forecast", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Volatility (%)", fontsize=12)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    conditional_vol: pd.Series,
    residuals: pd.Series,
    forecasts_data: Optional[Dict],
    distribution: str,
    output_dir: Path,
    dpi: int = 150,
) -> List[Path]:
    """
    Generate diagnostic plots (5 plots, or 6 with forecast if forecasts_data provided).

    Args:
        conditional_vol: Conditional volatility time series
        residuals: Standardized residuals
        forecasts_data: Dictionary with "forecasts" and "in_sample_tail" (None to skip forecast plot)
        distribution: Distribution type ("normal" or "studentst")
        output_dir: Directory to save plots
        dpi: Resolution in dots per inch

    Returns:
        List of paths to generated plot files
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_files = []

    # 1. Conditional volatility
    vol_path = output_dir / "volatility.png"
    plot_volatility(conditional_vol, vol_path, dpi=dpi)
    plot_files.append(vol_path)

    # 2. Standardized residuals
    resid_path = output_dir / "residuals.png"
    plot_residuals(residuals, resid_path, dpi=dpi)
    plot_files.append(resid_path)

    # 3. ACF/PACF
    acf_path = output_dir / "acf_pacf.png"
    plot_acf_pacf(residuals, acf_path, dpi=dpi)
    plot_files.append(acf_path)

    # 4. QQ-plot
    qq_path = output_dir / "qq_plot.png"
    plot_qq(residuals, distribution, qq_path, dpi=dpi)
    plot_files.append(qq_path)

    # 5. Histogram
    hist_path = output_dir / "histogram.png"
    plot_histogram(residuals, distribution, hist_path, dpi=dpi)
    plot_files.append(hist_path)

    # 6. Forecast (optional - skip if forecasts_data is None)
    if forecasts_data is not None:
        forecast_path = output_dir / "forecast.png"
        plot_forecast(
            in_sample_tail=forecasts_data["in_sample_tail"],
            forecasts=forecasts_data["forecasts"],
            output_path=forecast_path,
            dpi=dpi,
        )
        plot_files.append(forecast_path)

    return plot_files
