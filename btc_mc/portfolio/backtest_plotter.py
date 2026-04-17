"""Backtest visualization module.

This module generates comprehensive backtest plots for portfolio analysis,
including performance comparison, risk metrics, and statistical analysis.
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_portfolio_value(
    portfolio_value: pd.Series,
    benchmark_values: Optional[Dict[str, pd.Series]] = None,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot portfolio value timeseries with benchmarks.

    Args:
        portfolio_value: Portfolio value timeseries
        benchmark_values: Dictionary of benchmark name -> value timeseries
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot main portfolio
    ax.plot(
        portfolio_value.index,
        portfolio_value.values,
        label="Portfolio",
        linewidth=2,
        color="#2E86AB",
    )

    # Plot benchmarks
    if benchmark_values:
        colors = ["#A23B72", "#F18F01", "#C73E1D"]
        for i, (name, values) in enumerate(benchmark_values.items()):
            ax.plot(
                values.index,
                values.values,
                label=name,
                linewidth=1.5,
                linestyle="--",
                color=colors[i % len(colors)],
                alpha=0.7,
            )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Portfolio Value ($)", fontsize=12)
    ax.set_title("Portfolio Value Over Time", fontsize=14, fontweight="bold")
    ax.legend(loc="best", frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_cumulative_returns(
    portfolio_returns: pd.Series,
    benchmark_returns: Optional[Dict[str, pd.Series]] = None,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot cumulative returns comparison.

    Args:
        portfolio_returns: Portfolio daily returns
        benchmark_returns: Dictionary of benchmark name -> daily returns
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Calculate cumulative returns
    portfolio_cum = (1 + portfolio_returns).cumprod() - 1
    ax.plot(
        portfolio_cum.index,
        portfolio_cum.values * 100,
        label="Portfolio",
        linewidth=2,
        color="#2E86AB",
    )

    # Plot benchmark cumulative returns
    if benchmark_returns:
        colors = ["#A23B72", "#F18F01", "#C73E1D"]
        for i, (name, returns) in enumerate(benchmark_returns.items()):
            cum_returns = (1 + returns).cumprod() - 1
            ax.plot(
                cum_returns.index,
                cum_returns.values * 100,
                label=name,
                linewidth=1.5,
                linestyle="--",
                color=colors[i % len(colors)],
                alpha=0.7,
            )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Cumulative Return (%)", fontsize=12)
    ax.set_title("Cumulative Returns Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="best", frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_drawdown(
    portfolio_returns: pd.Series,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot drawdown underwater chart.

    Args:
        portfolio_returns: Portfolio daily returns
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    # Calculate cumulative returns and running max
    cum_returns = (1 + portfolio_returns).cumprod()
    running_max = cum_returns.expanding().max()
    drawdown = (cum_returns - running_max) / running_max

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(
        drawdown.index, drawdown.values * 100, 0, color="#C73E1D", alpha=0.4, label="Drawdown"
    )
    ax.plot(drawdown.index, drawdown.values * 100, color="#C73E1D", linewidth=1.5)

    # Mark maximum drawdown
    max_dd_idx = drawdown.idxmin()
    max_dd_value = drawdown.min() * 100
    ax.scatter(
        [max_dd_idx],
        [max_dd_value],
        color="red",
        s=100,
        zorder=5,
        label=f"Max DD: {max_dd_value:.2f}%",
    )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Drawdown (%)", fontsize=12)
    ax.set_title("Portfolio Drawdown", fontsize=14, fontweight="bold")
    ax.legend(loc="best", frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_returns_distribution(
    portfolio_returns: pd.Series,
    var_levels: Optional[Dict[float, float]] = None,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot returns distribution histogram with VaR lines.

    Args:
        portfolio_returns: Portfolio daily returns
        var_levels: Dictionary of confidence level -> VaR value (e.g., {0.95: -0.03, 0.99: -0.05})
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot histogram
    returns_pct = portfolio_returns.values * 100
    n, bins, patches = ax.hist(
        returns_pct,
        bins=50,
        alpha=0.7,
        color="#2E86AB",
        edgecolor="black",
        linewidth=0.5,
        density=True,
        label="Returns Distribution",
    )

    # Overlay normal distribution for comparison
    mu, sigma = portfolio_returns.mean() * 100, portfolio_returns.std() * 100
    x = np.linspace(returns_pct.min(), returns_pct.max(), 100)
    ax.plot(
        x,
        1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma) ** 2),
        "r--",
        linewidth=2,
        label="Normal Distribution",
        alpha=0.7,
    )

    # Plot VaR lines
    if var_levels:
        colors = ["#F18F01", "#C73E1D"]
        for i, (conf, var_val) in enumerate(sorted(var_levels.items(), reverse=True)):
            var_pct = var_val * 100
            ax.axvline(
                x=var_pct,
                color=colors[i % len(colors)],
                linestyle="--",
                linewidth=2,
                label=f"VaR {conf*100:.0f}%: {var_pct:.2f}%",
            )

    ax.set_xlabel("Daily Return (%)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Returns Distribution with VaR Levels", fontsize=14, fontweight="bold")
    ax.legend(loc="best", frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_risk_return_scatter(
    predicted_metrics: dict,
    realized_metrics: dict,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot predicted vs realized risk-return scatter.

    Args:
        predicted_metrics: Dictionary with 'expected_return' and 'volatility'
        realized_metrics: Dictionary with 'total_return' and 'volatility'
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Extract metrics (annualize predicted return if needed)
    pred_return = predicted_metrics.get("expected_return", 0) * 100
    pred_vol = predicted_metrics.get("volatility", 0) * 100
    real_return = realized_metrics.get("total_return", 0) * 100
    real_vol = realized_metrics.get("volatility", 0) * 100

    # Plot predicted and realized points
    ax.scatter(
        [pred_vol],
        [pred_return],
        s=300,
        marker="o",
        color="#2E86AB",
        alpha=0.7,
        label="Predicted",
        edgecolors="black",
        linewidth=2,
    )
    ax.scatter(
        [real_vol],
        [real_return],
        s=300,
        marker="^",
        color="#C73E1D",
        alpha=0.7,
        label="Realized",
        edgecolors="black",
        linewidth=2,
    )

    # Draw connecting line
    ax.plot([pred_vol, real_vol], [pred_return, real_return], "k--", alpha=0.4, linewidth=1.5)

    # Add annotations
    ax.annotate(
        f"Predicted\n({pred_vol:.2f}%, {pred_return:.2f}%)",
        (pred_vol, pred_return),
        textcoords="offset points",
        xytext=(10, 10),
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.7),
    )
    ax.annotate(
        f"Realized\n({real_vol:.2f}%, {real_return:.2f}%)",
        (real_vol, real_return),
        textcoords="offset points",
        xytext=(10, -20),
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.7),
    )

    ax.set_xlabel("Volatility (%)", fontsize=12)
    ax.set_ylabel("Return (%)", fontsize=12)
    ax.set_title("Predicted vs Realized Risk-Return Profile", fontsize=14, fontweight="bold")
    ax.legend(loc="best", frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_rolling_sharpe(
    portfolio_returns: pd.Series,
    risk_free_rate: float = 0.0,
    window: int = 30,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot rolling Sharpe ratio timeseries.

    Args:
        portfolio_returns: Portfolio daily returns
        risk_free_rate: Annual risk-free rate
        window: Rolling window size in days (default: 30)
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    # Calculate daily risk-free rate
    daily_rf = (1 + risk_free_rate) ** (1 / 252) - 1

    # Calculate rolling Sharpe ratio
    excess_returns = portfolio_returns - daily_rf
    rolling_sharpe = (excess_returns.rolling(window=window).mean() * 252) / (
        portfolio_returns.rolling(window=window).std() * np.sqrt(252)
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        rolling_sharpe.index,
        rolling_sharpe.values,
        linewidth=2,
        color="#2E86AB",
        label=f"{window}-day Rolling Sharpe",
    )
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
    ax.axhline(y=1, color="green", linestyle="--", linewidth=1, alpha=0.5, label="Sharpe = 1.0")
    ax.axhline(y=2, color="darkgreen", linestyle="--", linewidth=1, alpha=0.5, label="Sharpe = 2.0")

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Sharpe Ratio", fontsize=12)
    ax.set_title(f"Rolling {window}-Day Sharpe Ratio", fontsize=14, fontweight="bold")
    ax.legend(loc="best", frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle=":")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_monthly_heatmap(
    portfolio_returns: pd.Series,
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot monthly returns heatmap (calendar view).

    Args:
        portfolio_returns: Portfolio daily returns
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    # Calculate monthly returns
    monthly_returns = (1 + portfolio_returns).resample("ME").prod() - 1
    monthly_returns_pct = monthly_returns * 100

    # Create pivot table: rows = years, columns = months
    df = pd.DataFrame(
        {
            "Year": monthly_returns_pct.index.year,
            "Month": monthly_returns_pct.index.month,
            "Return": monthly_returns_pct.values,
        }
    )
    pivot = df.pivot(index="Year", columns="Month", values="Return")

    # Rename columns to month names
    month_names = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    pivot.columns = [month_names[m - 1] for m in pivot.columns]

    # Create heatmap
    fig, ax = plt.subplots(figsize=(14, max(6, len(pivot) * 0.6)))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        cbar_kws={"label": "Return (%)"},
        linewidths=0.5,
        linecolor="gray",
        ax=ax,
    )
    ax.set_title("Monthly Returns Heatmap", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month", fontsize=12)
    ax.set_ylabel("Year", fontsize=12)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_correlation_matrix(
    portfolio_returns: pd.Series,
    benchmark_returns: Dict[str, pd.Series],
    output_path: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Plot correlation matrix between portfolio and benchmarks.

    Args:
        portfolio_returns: Portfolio daily returns
        benchmark_returns: Dictionary of benchmark name -> daily returns
        output_path: Path to save plot (if provided)
        show: Whether to display plot interactively
    """
    # Combine all returns into a DataFrame
    combined = pd.DataFrame({"Portfolio": portfolio_returns})
    for name, returns in benchmark_returns.items():
        combined[name] = returns

    # Calculate correlation matrix
    corr_matrix = combined.corr()

    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=1,
        linecolor="gray",
        cbar_kws={"label": "Correlation"},
        ax=ax,
    )
    ax.set_title("Portfolio-Benchmark Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def generate_all_backtest_plots(
    portfolio_value: pd.Series,
    portfolio_returns: pd.Series,
    benchmark_values: Optional[Dict[str, pd.Series]] = None,
    benchmark_returns: Optional[Dict[str, pd.Series]] = None,
    var_levels: Optional[Dict[float, float]] = None,
    predicted_metrics: Optional[dict] = None,
    realized_metrics: Optional[dict] = None,
    risk_free_rate: float = 0.0,
    output_dir: Optional[Path] = None,
    show: bool = False,
) -> None:
    """Generate all 8 backtest plots.

    Args:
        portfolio_value: Portfolio value timeseries
        portfolio_returns: Portfolio daily returns
        benchmark_values: Dictionary of benchmark name -> value timeseries
        benchmark_returns: Dictionary of benchmark name -> daily returns
        var_levels: Dictionary of confidence level -> VaR value
        predicted_metrics: Predicted risk metrics dictionary
        realized_metrics: Realized risk metrics dictionary
        risk_free_rate: Annual risk-free rate
        output_dir: Directory to save plots (if provided)
        show: Whether to display plots interactively
    """
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Portfolio value timeseries
    plot_portfolio_value(
        portfolio_value,
        benchmark_values,
        output_path=output_dir / "01_portfolio_value.png" if output_dir else None,
        show=show,
    )

    # Plot 2: Cumulative returns comparison
    plot_cumulative_returns(
        portfolio_returns,
        benchmark_returns,
        output_path=output_dir / "02_cumulative_returns.png" if output_dir else None,
        show=show,
    )

    # Plot 3: Drawdown underwater chart
    plot_drawdown(
        portfolio_returns,
        output_path=output_dir / "03_drawdown.png" if output_dir else None,
        show=show,
    )

    # Plot 4: Returns distribution with VaR
    plot_returns_distribution(
        portfolio_returns,
        var_levels,
        output_path=output_dir / "04_returns_distribution.png" if output_dir else None,
        show=show,
    )

    # Plot 5: Predicted vs realized scatter
    if predicted_metrics and realized_metrics:
        plot_risk_return_scatter(
            predicted_metrics,
            realized_metrics,
            output_path=output_dir / "05_risk_return_scatter.png" if output_dir else None,
            show=show,
        )

    # Plot 6: Rolling Sharpe ratio
    plot_rolling_sharpe(
        portfolio_returns,
        risk_free_rate,
        window=30,
        output_path=output_dir / "06_rolling_sharpe.png" if output_dir else None,
        show=show,
    )

    # Plot 7: Monthly returns heatmap
    plot_monthly_heatmap(
        portfolio_returns,
        output_path=output_dir / "07_monthly_heatmap.png" if output_dir else None,
        show=show,
    )

    # Plot 8: Correlation matrix
    if benchmark_returns:
        plot_correlation_matrix(
            portfolio_returns,
            benchmark_returns,
            output_path=output_dir / "08_correlation_matrix.png" if output_dir else None,
            show=show,
        )
