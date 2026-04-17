"""Visualization module for portfolio forward validation results."""

from pathlib import Path
from typing import Dict

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Non-GUI backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns

# Set seaborn style for clean, professional plots
sns.set_style("whitegrid")
sns.set_palette("deep")


def _compute_rolling_cumulative_returns(daily_returns: np.ndarray, horizon_days: int) -> np.ndarray:
    """
    Compute rolling cumulative returns over a specified horizon.

    Given daily returns, this computes the cumulative return for each rolling
    window of horizon_days. Uses the compound return formula:
    cumulative_return = (1+r1)*(1+r2)*...*(1+rn) - 1

    Args:
        daily_returns: Array of daily returns (decimal format, e.g., 0.02 = 2%)
        horizon_days: Rolling window size in days

    Returns:
        Array of rolling cumulative returns (decimal format)
        Length will be len(daily_returns) - horizon_days + 1
    """
    if len(daily_returns) < horizon_days:
        return np.array([])

    rolling_returns = []
    for i in range(len(daily_returns) - horizon_days + 1):
        window = daily_returns[i : i + horizon_days]
        # Compute cumulative return: (1+r1)*(1+r2)*...*(1+rn) - 1
        cumulative_return = np.prod(1 + window) - 1
        rolling_returns.append(cumulative_return)

    return np.array(rolling_returns)


def _create_plots_directory(output_dir: Path) -> None:
    """
    Create plots directory if it doesn't exist.

    Args:
        output_dir: Path to plots directory

    Raises:
        OSError: If directory creation fails
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise OSError(
            f"[ERROR] Cannot create plots directory\n" f"  Path: {output_dir}\n" f"  Error: {e}\n"
        )


def plot_portfolio_allocations(validation_data: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Plot pie charts showing asset weight distributions for each strategy.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Create figure with subplots for each strategy
    fig, axes = plt.subplots(1, len(strategies), figsize=(5 * len(strategies), 5))
    if len(strategies) == 1:
        axes = [axes]

    colors = {"BTC": "steelblue", "CASH": "mediumseagreen"}

    for ax, (strategy_name, strategy_data) in zip(axes, strategies.items()):
        weights = strategy_data.get("weights", {})
        if not weights:
            raise ValueError(f"[ERROR] Missing weights for strategy '{strategy_name}'")

        # Filter out zero weights for cleaner visualization
        nonzero_weights = {k: v for k, v in weights.items() if v > 1e-6}

        if nonzero_weights:
            labels = list(nonzero_weights.keys())
            values = list(nonzero_weights.values())
            plot_colors = [colors.get(label, "gray") for label in labels]

            wedges, texts, autotexts = ax.pie(
                values,
                labels=labels,
                colors=plot_colors,
                autopct="%1.1f%%",
                startangle=90,
                textprops={"fontsize": 10},
            )

            # Make percentage text bold
            for autotext in autotexts:
                autotext.set_color("white")
                autotext.set_fontweight("bold")

        # Format strategy name for title
        title_name = strategy_name.replace("_", " ").title()
        expected_return = strategy_data.get("predicted", {}).get("expected_return", 0)
        ax.set_title(f"{title_name}\nExpected Return: {expected_return:.2%}", fontsize=12)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save portfolio allocations plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def plot_return_comparison(validation_data: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Plot bar chart comparing predicted vs realized returns for all strategies.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Extract data
    strategy_names = []
    predicted_returns = []
    realized_returns = []

    for strategy_name, strategy_data in strategies.items():
        title_name = strategy_name.replace("_", " ").title()
        strategy_names.append(title_name)

        predicted = strategy_data.get("predicted", {}).get("expected_return", 0)
        realized = strategy_data.get("realized", {}).get("realized_return", 0)

        predicted_returns.append(predicted * 100)  # Convert to percentage
        realized_returns.append(realized * 100)

    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(strategy_names))
    width = 0.35

    bars_predicted = ax.bar(
        x - width / 2, predicted_returns, width, label="Predicted", color="steelblue"
    )
    bars_realized = ax.bar(
        x + width / 2, realized_returns, width, label="Realized", color="darkorange"
    )

    # Add value labels on each bar
    for bar, value in zip(bars_predicted, predicted_returns):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{value:.2f}%",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=9,
            fontweight="bold",
        )

    for bar, value in zip(bars_realized, realized_returns):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{value:.2f}%",
            ha="center",
            va="bottom" if height >= 0 else "top",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("Strategy", fontsize=12)
    ax.set_ylabel("Return (%)", fontsize=12)
    ax.set_title("Predicted vs Realized Returns", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(strategy_names)
    ax.legend()
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save return comparison plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def plot_var_cvar_comparison(validation_data: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Plot grouped bar charts comparing predicted vs realized VaR and CVaR at all confidence levels.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Create subplots for each strategy
    fig, axes = plt.subplots(len(strategies), 1, figsize=(12, 5 * len(strategies)))
    if len(strategies) == 1:
        axes = [axes]

    for ax, (strategy_name, strategy_data) in zip(axes, strategies.items()):
        # Get confidence levels from validation settings
        confidence_levels = validation_data.get("validation_settings", {}).get(
            "confidence_levels", [0.9, 0.95, 0.99]
        )

        # Extract VaR and CVaR data (using loss convention - all values >= 0)
        predicted_var = strategy_data.get("predicted", {}).get("var_loss_all_levels", {})
        predicted_cvar = strategy_data.get("predicted", {}).get("cvar_loss_all_levels", {})
        realized_var = strategy_data.get("realized", {}).get("var_loss_all_levels", {})
        realized_cvar = strategy_data.get("realized", {}).get("cvar_loss_all_levels", {})

        # Prepare data for plotting (convert to percentage)
        # Handle both float and string keys in JSON
        labels = [f"{int(cl * 100)}%" for cl in confidence_levels]
        pred_var_values = [
            predicted_var.get(cl, predicted_var.get(str(cl), 0)) * 100 for cl in confidence_levels
        ]
        real_var_values = [
            realized_var.get(cl, realized_var.get(str(cl), 0)) * 100 for cl in confidence_levels
        ]
        pred_cvar_values = [
            predicted_cvar.get(cl, predicted_cvar.get(str(cl), 0)) * 100 for cl in confidence_levels
        ]
        real_cvar_values = [
            realized_cvar.get(cl, realized_cvar.get(str(cl), 0)) * 100 for cl in confidence_levels
        ]

        # Collect all values to determine y-axis scaling
        all_values = pred_var_values + real_var_values + pred_cvar_values + real_cvar_values
        max_value = max(all_values) if all_values else 1.0

        # Create grouped bars
        x = np.arange(len(labels))
        width = 0.2

        ax.bar(x - 1.5 * width, pred_var_values, width, label="Predicted VaR", color="steelblue")
        ax.bar(x - 0.5 * width, real_var_values, width, label="Realized VaR", color="darkorange")
        ax.bar(x + 0.5 * width, pred_cvar_values, width, label="Predicted CVaR", color="lightblue")
        ax.bar(x + 1.5 * width, real_cvar_values, width, label="Realized CVaR", color="coral")

        title_name = strategy_name.replace("_", " ").title()
        ax.set_xlabel("Confidence Level", fontsize=11)
        ax.set_ylabel("Loss (%)", fontsize=11)
        ax.set_title(f"{title_name} - VaR/CVaR Comparison", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        # Set y-axis limits to ensure bars are visible
        ax.set_ylim(0, max_value * 1.2)

        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save VaR/CVaR comparison plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def plot_cvar_coverage(validation_data: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Plot CVaR coverage pass/fail dashboard with color-coded indicators.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Get validation alpha
    validation_alpha = validation_data.get("validation_settings", {}).get("validation_alpha", 0.95)

    # Prepare data
    strategy_names = []
    predicted_cvar = []
    realized_cvar = []
    coverage_status = []

    for strategy_name, strategy_data in strategies.items():
        title_name = strategy_name.replace("_", " ").title()
        strategy_names.append(title_name)

        # Access cvar_coverage with float key (JSON may serialize as string or float)
        cvar_coverage_dict = strategy_data.get("validation", {}).get("cvar_coverage", {})
        # Try float key first, then string key
        cvar_cov = cvar_coverage_dict.get(
            validation_alpha, cvar_coverage_dict.get(str(validation_alpha), {})
        )

        predicted_cvar.append(cvar_cov.get("predicted_cvar_loss", 0) * 100)
        realized_cvar.append(cvar_cov.get("realized_cvar_loss", 0) * 100)
        coverage_status.append(cvar_cov.get("coverage", False))

    # Create table-like figure
    fig, ax = plt.subplots(figsize=(10, 3 + len(strategies) * 0.7))

    # Hide axes
    ax.axis("tight")
    ax.axis("off")

    # Create table data
    table_data = []
    for i, name in enumerate(strategy_names):
        status_text = "✓ PASS" if coverage_status[i] else "✗ FAIL"
        table_data.append(
            [
                name,
                f"{predicted_cvar[i]:.2f}%",
                f"{realized_cvar[i]:.2f}%",
                status_text,
            ]
        )

    # Create table
    table = ax.table(
        cellText=table_data,
        colLabels=[
            "Strategy",
            f"Predicted CVaR ({int(validation_alpha * 100)}%)",
            "Realized CVaR",
            "Coverage",
        ],
        cellLoc="center",
        loc="center",
        bbox=[0, 0, 1, 1],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    # Color code cells
    for i, status in enumerate(coverage_status):
        # Row index is i+1 because row 0 is the header
        cell_color = "lightgreen" if status else "lightcoral"
        table[(i + 1, 3)].set_facecolor(cell_color)
        table[(i + 1, 3)].set_text_props(weight="bold")

    # Style header
    for j in range(4):
        table[(0, j)].set_facecolor("lightgray")
        table[(0, j)].set_text_props(weight="bold")

    # Determine overall title based on coverage results
    all_pass = all(coverage_status)
    all_fail = not any(coverage_status)
    if all_pass:
        title = f"CVaR Coverage ({int(validation_alpha * 100)}%): All Passed"
        title_color = "green"
    elif all_fail:
        title = f"CVaR Coverage ({int(validation_alpha * 100)}%): All Failed"
        title_color = "red"
    else:
        title = f"CVaR Coverage ({int(validation_alpha * 100)}%): Mixed Results"
        title_color = "orange"

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20, color=title_color)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save CVaR coverage plot\n" f"  Path: {output_path}\n" f"  Error: {e}\n"
        )


def plot_forecast_errors(validation_data: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Plot horizontal bar chart showing return forecast errors for all strategies.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Extract data
    strategy_names = []
    error_pcts = []
    absolute_errors = []

    for strategy_name, strategy_data in strategies.items():
        title_name = strategy_name.replace("_", " ").title()
        strategy_names.append(title_name)

        forecast = strategy_data.get("validation", {}).get("return_forecast", {})
        error_pct = forecast.get("error_pct", 0)
        error = forecast.get("error", 0)

        error_pcts.append(error_pct)
        absolute_errors.append(error)

    # Create horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 4 + len(strategies) * 0.5))

    y_pos = np.arange(len(strategy_names))
    colors = ["green" if err > 0 else "red" for err in error_pcts]

    bars = ax.barh(y_pos, error_pcts, color=colors, alpha=0.7)

    # Add value labels
    for i, (bar, err_pct, abs_err) in enumerate(zip(bars, error_pcts, absolute_errors)):
        x_position = err_pct + (5 if err_pct > 0 else -5)
        ha = "left" if err_pct > 0 else "right"
        ax.text(
            x_position,
            i,
            f"{err_pct:.1f}% ({abs_err:+.4f})",
            va="center",
            ha=ha,
            fontsize=9,
            weight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(strategy_names)
    ax.set_xlabel("Forecast Error (%)", fontsize=12)
    ax.set_ylabel("Strategy", fontsize=12)
    ax.set_title("Return Forecast Errors", fontsize=14, fontweight="bold")
    ax.axvline(x=0, color="black", linestyle="-", linewidth=1)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save forecast errors plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def _load_validation_returns(run_id: str) -> Dict[str, np.ndarray]:
    """
    Load realized returns time series for each strategy during validation period.

    Args:
        run_id: Run ID to locate validation data

    Returns:
        Dictionary mapping strategy names to arrays of realized returns

    Raises:
        FileNotFoundError: If validation data files not found
        ValueError: If data is malformed or validation period outside available price history
    """
    from btc_mc.portfolio.artifact_loader import load_validation_returns
    from pathlib import Path
    import json

    # Load validation dates to provide helpful error messages
    run_dir = Path("artifacts/runs") / run_id
    validation_file = run_dir / "portfolio" / "validation_results.json"

    try:
        with open(validation_file) as f:
            validation_data = json.load(f)
        val_period = validation_data.get("validation_period", {})
        start_date = val_period.get("start_date", "Unknown")
        end_date = val_period.get("end_date", "Unknown")
    except:
        start_date = "Unknown"
        end_date = "Unknown"

    try:
        # Load validation returns from artifacts
        returns_dict = load_validation_returns(run_id)

        # Check if any strategy has data
        if not returns_dict or all(len(v) == 0 for v in returns_dict.values()):
            raise ValueError(
                f"[ERROR] No price data available for validation period\n"
                f"  Validation period: {start_date} to {end_date}\n"
                f"  Cause: Price history does not cover these dates\n"
                f"  Fix: Choose a validation period within available price history"
            )

        return returns_dict
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"[ERROR] Validation returns not found for run '{run_id}'\n"
            f"  Ensure forward validation was completed successfully.\n"
            f"  Original error: {e}"
        )
    except ValueError as e:
        # Re-raise ValueError with context
        if "price data" in str(e).lower() or "no data" in str(e).lower():
            raise
        raise ValueError(
            f"[ERROR] Cannot load validation returns for period {start_date} to {end_date}\n"
            f"  Cause: {e}\n"
            f"  Fix: Ensure validation period is within available price history"
        )
    except Exception as e:
        raise ValueError(
            f"[ERROR] Failed to load validation returns for period {start_date} to {end_date}\n"
            f"  Cause: {e}\n"
            f"  Fix: Check that validation completed successfully and price data is available"
        )


def _compute_exceedances(
    returns: np.ndarray, predicted_var_dict: Dict[float, float], confidence_levels: list
) -> Dict[float, Dict[str, float]]:
    """
    Compute VaR exceedance metrics for realized returns.

    Args:
        returns: Array of realized returns
        predicted_var_dict: Dictionary mapping confidence levels to predicted VaR (loss convention)
        confidence_levels: List of confidence levels to analyze

    Returns:
        Dictionary mapping confidence levels to exceedance metrics:
        - breach_count: Number of times loss exceeded predicted VaR
        - breach_rate: Percentage of periods with breaches
        - avg_shortfall: Average excess loss beyond VaR (for breaches only)
        - max_shortfall: Maximum excess loss beyond VaR
    """
    # Convert returns to losses (loss convention: L = max(0, -R))
    losses = np.maximum(0, -returns)

    exceedances = {}
    for cl in confidence_levels:
        predicted_var = predicted_var_dict.get(cl, 0)

        # Identify breaches
        breaches = losses > predicted_var
        breach_count = int(np.sum(breaches))
        breach_rate = (breach_count / len(losses)) * 100 if len(losses) > 0 else 0

        # Calculate shortfall metrics
        if breach_count > 0:
            shortfalls = losses[breaches] - predicted_var
            avg_shortfall = float(np.mean(shortfalls))
            max_shortfall = float(np.max(shortfalls))
        else:
            avg_shortfall = 0.0
            max_shortfall = 0.0

        exceedances[cl] = {
            "breach_count": breach_count,
            "breach_rate": breach_rate,
            "avg_shortfall": avg_shortfall,
            "max_shortfall": max_shortfall,
        }

    return exceedances


def plot_var_cvar_histogram(
    validation_data: Dict, output_path: Path, run_id: str, dpi: int = 150
) -> None:
    """
    Plot histogram of realized returns with VaR/CVaR thresholds overlaid.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        run_id: Run ID to load validation returns
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        FileNotFoundError: If validation returns not found
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Get validation period for error messages
    val_period = validation_data.get("validation_period", {})
    start_date = val_period.get("start_date", "Unknown")
    end_date = val_period.get("end_date", "Unknown")

    # Load realized daily returns
    try:
        returns_dict = _load_validation_returns(run_id)
    except (ValueError, FileNotFoundError) as e:
        # Handle price data unavailability with clear error plot
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis("off")

        error_msg = str(e)
        ax.text(
            0.5,
            0.5,
            f"Cannot Generate VaR/CVaR Histogram\n\n"
            f"{error_msg}\n\n"
            f"Validation Period: {start_date} to {end_date}\n\n"
            f"This plot requires actual price data for the validation period.\n"
            f"Ensure the validation dates are within available price history.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
            bbox=dict(
                boxstyle="round",
                facecolor="lightcoral",
                alpha=0.8,
                edgecolor="darkred",
                linewidth=2,
            ),
            wrap=True,
        )
        ax.set_title(
            "VaR/CVaR Histogram - Price Data Unavailable",
            fontsize=14,
            fontweight="bold",
            color="darkred",
        )
        plt.tight_layout()

        try:
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        except OSError as save_error:
            plt.close(fig)
            raise OSError(
                f"[ERROR] Cannot save VaR/CVaR histogram plot\n"
                f"  Path: {output_path}\n"
                f"  Error: {save_error}\n"
            )
        return

    # Get horizon days for rolling cumulative returns
    horizon_days = validation_data.get("validation_period", {}).get("horizon_days", 30)

    # Get confidence levels
    confidence_levels = validation_data.get("validation_settings", {}).get(
        "confidence_levels", [0.9, 0.95, 0.99]
    )

    # Create subplots for each strategy
    fig, axes = plt.subplots(len(strategies), 1, figsize=(12, 5 * len(strategies)))
    if len(strategies) == 1:
        axes = [axes]

    for ax, (strategy_name, strategy_data) in zip(axes, strategies.items()):
        # Get daily returns for this strategy
        daily_returns = returns_dict.get(strategy_name)
        if daily_returns is None or len(daily_returns) == 0:
            ax.text(
                0.5,
                0.5,
                f"No return data for {strategy_name}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        # Compute rolling cumulative returns over horizon window
        cumulative_returns = _compute_rolling_cumulative_returns(daily_returns, horizon_days)
        if len(cumulative_returns) == 0:
            title_name = strategy_name.replace("_", " ").title()
            ax.text(
                0.5,
                0.5,
                f"Insufficient Price Data\n\n"
                f"{title_name}:\n"
                f"Validation period ({start_date} to {end_date}): {horizon_days} days expected\n"
                f"Price data available: {len(daily_returns)} days\n"
                f"Missing: {horizon_days - len(daily_returns)} days\n\n"
                f"Root Cause: Price history does not fully cover the validation period.\n"
                f"Fix: Choose validation dates within available price history.",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=11,
                bbox=dict(
                    boxstyle="round",
                    facecolor="lightyellow",
                    alpha=0.8,
                    edgecolor="orange",
                    linewidth=2,
                ),
            )
            ax.set_title(
                f"{title_name} - Incomplete Price History",
                fontsize=12,
                fontweight="bold",
                color="darkorange",
            )
            continue

        # Convert cumulative returns to losses (loss convention: loss = -return, displayed as positive)
        losses = np.maximum(0, -cumulative_returns) * 100  # Convert to percentage losses

        # Plot histogram of losses
        ax.hist(losses, bins=30, alpha=0.6, color="gray", edgecolor="black", density=True)

        # Get VaR/CVaR thresholds (already in loss convention)
        predicted_var = strategy_data.get("predicted", {}).get("var_loss_all_levels", {})
        predicted_cvar = strategy_data.get("predicted", {}).get("cvar_loss_all_levels", {})
        realized_var = strategy_data.get("realized", {}).get("var_loss_all_levels", {})
        realized_cvar = strategy_data.get("realized", {}).get("cvar_loss_all_levels", {})

        # Color schemes for different confidence levels
        var_colors = ["steelblue", "blue", "darkblue"]
        cvar_colors = ["lightblue", "cornflowerblue", "royalblue"]

        # Overlay VaR/CVaR threshold lines for all confidence levels
        for i, cl in enumerate(confidence_levels):
            # Predicted VaR/CVaR (dashed lines) - handle both float and string keys
            pred_var_loss = (
                predicted_var.get(cl, predicted_var.get(str(cl), 0)) * 100
            )  # Convert to percentage
            pred_cvar_loss = predicted_cvar.get(cl, predicted_cvar.get(str(cl), 0)) * 100
            ax.axvline(
                pred_var_loss,
                color=var_colors[i],
                linestyle="--",
                linewidth=2,
                label=f"Pred VaR {int(cl*100)}%",
            )
            ax.axvline(
                pred_cvar_loss,
                color=cvar_colors[i],
                linestyle="--",
                linewidth=1.5,
                label=f"Pred CVaR {int(cl*100)}%",
            )

            # Realized VaR/CVaR (solid lines) - handle both float and string keys
            real_var_loss = realized_var.get(cl, realized_var.get(str(cl), 0)) * 100
            real_cvar_loss = realized_cvar.get(cl, realized_cvar.get(str(cl), 0)) * 100
            ax.axvline(
                real_var_loss,
                color="darkorange",
                linestyle="-",
                linewidth=2,
                alpha=0.7,
                label=f"Real VaR {int(cl*100)}%",
            )
            ax.axvline(
                real_cvar_loss,
                color="coral",
                linestyle="-",
                linewidth=1.5,
                alpha=0.7,
                label=f"Real CVaR {int(cl*100)}%",
            )

        title_name = strategy_name.replace("_", " ").title()
        ax.set_xlabel(f"{horizon_days}-Day Cumulative Loss (%) [Loss = -Return]", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(
            f"{title_name} - {horizon_days}-Day Rolling Loss Distribution with VaR/CVaR",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save VaR/CVaR histogram plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def plot_rolling_losses_vs_var(
    validation_data: Dict, output_path: Path, run_id: str, dpi: int = 150
) -> None:
    """
    Plot time-series of rolling losses with VaR/CVaR thresholds and breach markers.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        run_id: Run ID to load validation returns
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        FileNotFoundError: If validation returns not found
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Get validation period for error messages
    val_period = validation_data.get("validation_period", {})
    start_date = val_period.get("start_date", "Unknown")
    end_date = val_period.get("end_date", "Unknown")

    # Load realized daily returns
    try:
        returns_dict = _load_validation_returns(run_id)
    except (ValueError, FileNotFoundError) as e:
        # Handle price data unavailability with clear error plot
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis("off")

        error_msg = str(e)
        ax.text(
            0.5,
            0.5,
            f"Cannot Generate Rolling Losses vs VaR Plot\n\n"
            f"{error_msg}\n\n"
            f"Validation Period: {start_date} to {end_date}\n\n"
            f"This plot requires actual price data for the validation period.\n"
            f"Ensure the validation dates are within available price history.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
            bbox=dict(
                boxstyle="round",
                facecolor="lightcoral",
                alpha=0.8,
                edgecolor="darkred",
                linewidth=2,
            ),
            wrap=True,
        )
        ax.set_title(
            "Rolling Losses vs VaR - Price Data Unavailable",
            fontsize=14,
            fontweight="bold",
            color="darkred",
        )
        plt.tight_layout()

        try:
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        except OSError as save_error:
            plt.close(fig)
            raise OSError(
                f"[ERROR] Cannot save rolling losses plot\n"
                f"  Path: {output_path}\n"
                f"  Error: {save_error}\n"
            )
        return

    # Get horizon days for rolling cumulative returns
    horizon_days = validation_data.get("validation_period", {}).get("horizon_days", 30)

    # Get confidence levels
    confidence_levels = validation_data.get("validation_settings", {}).get(
        "confidence_levels", [0.9, 0.95, 0.99]
    )

    # Create subplots for each strategy
    fig, axes = plt.subplots(len(strategies), 1, figsize=(14, 5 * len(strategies)))
    if len(strategies) == 1:
        axes = [axes]

    for ax, (strategy_name, strategy_data) in zip(axes, strategies.items()):
        # Get daily returns for this strategy
        daily_returns = returns_dict.get(strategy_name)
        if daily_returns is None or len(daily_returns) == 0:
            ax.text(
                0.5,
                0.5,
                f"No return data for {strategy_name}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        # Compute rolling cumulative returns over horizon window
        cumulative_returns = _compute_rolling_cumulative_returns(daily_returns, horizon_days)
        if len(cumulative_returns) == 0:
            title_name = strategy_name.replace("_", " ").title()
            ax.text(
                0.5,
                0.5,
                f"Insufficient Price Data\n\n"
                f"{title_name}:\n"
                f"Validation period ({start_date} to {end_date}): {horizon_days} days expected\n"
                f"Price data available: {len(daily_returns)} days\n"
                f"Missing: {horizon_days - len(daily_returns)} days\n\n"
                f"Root Cause: Price history does not fully cover the validation period.\n"
                f"Fix: Choose validation dates within available price history.",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=11,
                bbox=dict(
                    boxstyle="round",
                    facecolor="lightyellow",
                    alpha=0.8,
                    edgecolor="orange",
                    linewidth=2,
                ),
            )
            ax.set_title(
                f"{title_name} - Incomplete Price History",
                fontsize=12,
                fontweight="bold",
                color="darkorange",
            )
            continue

        # Convert cumulative returns to losses (loss convention)
        losses = np.maximum(0, -cumulative_returns) * 100  # Convert to percentage

        # Plot losses time series
        time_index = np.arange(len(losses))
        ax.plot(time_index, losses, color="black", linewidth=1.5, label="Realized Losses")

        # Get VaR thresholds
        predicted_var = strategy_data.get("predicted", {}).get("var_loss_all_levels", {})
        realized_var = strategy_data.get("realized", {}).get("var_loss_all_levels", {})

        # Overlay VaR threshold lines
        colors_predicted = ["steelblue", "blue", "darkblue"]
        colors_realized = ["darkorange", "orange", "orangered"]

        for i, cl in enumerate(confidence_levels):
            # Predicted VaR (dashed) - handle both float and string keys
            pred_var = predicted_var.get(cl, predicted_var.get(str(cl), 0)) * 100
            ax.axhline(
                pred_var,
                color=colors_predicted[i],
                linestyle="--",
                linewidth=1.5,
                label=f"Predicted VaR ({int(cl*100)}%)",
            )

            # Realized VaR (solid) - handle both float and string keys
            real_var = realized_var.get(cl, realized_var.get(str(cl), 0)) * 100
            ax.axhline(
                real_var,
                color=colors_realized[i],
                linestyle="-",
                linewidth=1.5,
                label=f"Realized VaR ({int(cl*100)}%)",
            )

            # Mark breach events (when loss exceeds predicted VaR)
            breaches = losses > pred_var
            if np.any(breaches):
                ax.scatter(
                    time_index[breaches],
                    losses[breaches],
                    color="red",
                    marker="o",
                    s=50,
                    zorder=5,
                    label=f"VaR Breaches ({int(cl*100)}%)" if i == 0 else "",
                )

        title_name = strategy_name.replace("_", " ").title()
        ax.set_xlabel(f"Rolling {horizon_days}-Day Window", fontsize=11)
        ax.set_ylabel(f"{horizon_days}-Day Cumulative Loss (%)", fontsize=11)
        ax.set_title(
            f"{title_name} - {horizon_days}-Day Rolling Losses vs VaR/CVaR",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save rolling losses plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def plot_exceedance_table(
    validation_data: Dict, output_path: Path, run_id: str, dpi: int = 150
) -> None:
    """
    Plot VaR exceedance summary table with breach counts and severity metrics.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        run_id: Run ID to load validation returns
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        FileNotFoundError: If validation returns not found
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    strategies = validation_data["strategies"]
    if len(strategies) == 0:
        raise ValueError("[ERROR] No strategies found in validation data")

    # Get validation period for error messages
    val_period = validation_data.get("validation_period", {})
    start_date = val_period.get("start_date", "Unknown")
    end_date = val_period.get("end_date", "Unknown")

    # Load realized daily returns
    try:
        returns_dict = _load_validation_returns(run_id)
    except (ValueError, FileNotFoundError) as e:
        # Handle price data unavailability with clear error plot
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis("off")

        error_msg = str(e)
        ax.text(
            0.5,
            0.5,
            f"Cannot Generate VaR Exceedance Table\n\n"
            f"{error_msg}\n\n"
            f"Validation Period: {start_date} to {end_date}\n\n"
            f"This plot requires actual price data for the validation period.\n"
            f"Ensure the validation dates are within available price history.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
            bbox=dict(
                boxstyle="round",
                facecolor="lightcoral",
                alpha=0.8,
                edgecolor="darkred",
                linewidth=2,
            ),
            wrap=True,
        )
        ax.set_title(
            "VaR Exceedance Summary - Price Data Unavailable",
            fontsize=14,
            fontweight="bold",
            color="darkred",
        )
        plt.tight_layout()

        try:
            fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        except OSError as save_error:
            plt.close(fig)
            raise OSError(
                f"[ERROR] Cannot save exceedance table plot\n"
                f"  Path: {output_path}\n"
                f"  Error: {save_error}\n"
            )
        return

    # Get horizon days for rolling cumulative returns
    horizon_days = validation_data.get("validation_period", {}).get("horizon_days", 30)

    # Get confidence levels
    confidence_levels = validation_data.get("validation_settings", {}).get(
        "confidence_levels", [0.9, 0.95, 0.99]
    )

    # Compute exceedances for all strategies
    strategy_exceedances = {}
    for strategy_name, strategy_data in strategies.items():
        daily_returns = returns_dict.get(strategy_name)
        if daily_returns is None or len(daily_returns) == 0:
            continue

        # Compute rolling cumulative returns over horizon window
        cumulative_returns = _compute_rolling_cumulative_returns(daily_returns, horizon_days)
        if len(cumulative_returns) == 0:
            continue

        predicted_var = strategy_data.get("predicted", {}).get("var_loss_all_levels", {})
        exceedances = _compute_exceedances(cumulative_returns, predicted_var, confidence_levels)
        strategy_exceedances[strategy_name] = exceedances

    # Create table-like figure
    fig, ax = plt.subplots(figsize=(14, 3 + len(strategies) * 1.2))

    # Hide axes
    ax.axis("tight")
    ax.axis("off")

    # Build table data
    col_labels = ["Strategy"]
    for cl in confidence_levels:
        col_labels.extend(
            [
                f"{int(cl*100)}% Breaches",
                f"{int(cl*100)}% Rate",
                f"{int(cl*100)}% Avg Shortfall",
                f"{int(cl*100)}% Max Shortfall",
            ]
        )

    table_data = []
    cell_colors = []

    for strategy_name, exceedances in strategy_exceedances.items():
        title_name = strategy_name.replace("_", " ").title()
        row = [title_name]
        row_colors = ["lightgray"]  # Strategy name column

        for cl in confidence_levels:
            exc = exceedances.get(cl, {})
            breach_count = exc.get("breach_count", 0)
            breach_rate = exc.get("breach_rate", 0)
            avg_shortfall = exc.get("avg_shortfall", 0)
            max_shortfall = exc.get("max_shortfall", 0)

            # Format values
            row.append(f"{breach_count}")
            row.append(f"{breach_rate:.1f}%")
            row.append(f"{avg_shortfall:.4f}")
            row.append(f"{max_shortfall:.4f}")

            # Color code based on breach rate
            if breach_count == 0:
                color = "lightgreen"
            elif breach_rate < 10:
                color = "lightyellow"
            else:
                color = "lightcoral"

            # Apply color to all 4 cells for this confidence level
            row_colors.extend([color, color, color, color])

        table_data.append(row)
        cell_colors.append(row_colors)

    # Handle case when no data is available
    if not table_data:
        ax.text(
            0.5,
            0.5,
            f"Insufficient data for exceedance analysis\n\n"
            f"Validation period has fewer days ({horizon_days - 1} or less) than horizon ({horizon_days} days).\n"
            f"Cannot compute rolling {horizon_days}-day cumulative returns.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
        ax.set_title(
            "VaR Exceedance Summary - Insufficient Data",
            fontsize=14,
            fontweight="bold",
            pad=20,
        )
    else:
        # Create table
        table = ax.table(
            cellText=table_data,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
            bbox=[0, 0, 1, 1],
            cellColours=cell_colors,
        )

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # Style header
        for j in range(len(col_labels)):
            table[(0, j)].set_facecolor("darkgray")
            table[(0, j)].set_text_props(weight="bold", color="white")

        ax.set_title(
            "VaR Exceedance Summary - Breach Analysis",
            fontsize=14,
            fontweight="bold",
            pad=20,
        )

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save exceedance table plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def plot_validation_summary(validation_data: Dict, output_path: Path, dpi: int = 150) -> None:
    """
    Plot text summary panel with key validation statistics and settings.

    Args:
        validation_data: Dictionary from validation_results.json
        output_path: Path to save PNG file
        dpi: Resolution for output image (default: 150)

    Raises:
        ValueError: If required data fields are missing
        OSError: If file write fails
    """
    if "strategies" not in validation_data:
        raise ValueError("[ERROR] Missing 'strategies' in validation data")

    # Extract summary information
    run_id = validation_data.get("run_id", "Unknown")
    validation_settings = validation_data.get("validation_settings", {})
    return_definitions = validation_data.get("return_definitions", {})
    validation_period = validation_data.get("validation_period", {})
    strategies = validation_data.get("strategies", {})

    # Build summary text
    summary_lines = []
    summary_lines.append("PORTFOLIO FORWARD VALIDATION SUMMARY")
    summary_lines.append("=" * 80)
    summary_lines.append("")
    summary_lines.append(f"Run ID: {run_id}")
    summary_lines.append("")

    # Validation Settings
    summary_lines.append("VALIDATION SETTINGS")
    summary_lines.append("-" * 80)
    summary_lines.append(
        f"  Confidence Levels: {validation_settings.get('confidence_levels', 'N/A')}"
    )
    summary_lines.append(
        f"  Optimization Alpha: {validation_settings.get('optimization_alpha', 'N/A')}"
    )
    summary_lines.append(
        f"  Validation Alpha: {validation_settings.get('validation_alpha', 'N/A')}"
    )
    summary_lines.append(f"  Time Anchor: {validation_settings.get('time_anchor', 'N/A')}")
    summary_lines.append(f"  Price Field: {validation_settings.get('price_field', 'N/A')}")
    summary_lines.append(f"  Interval: {validation_settings.get('interval', 'N/A')}")
    summary_lines.append(f"  Data Source: {validation_settings.get('data_source', 'N/A')}")
    summary_lines.append(f"  Risk-Free Rate: {validation_settings.get('risk_free_rate', 'N/A')}")
    summary_lines.append("")

    # Return Definitions
    summary_lines.append("RETURN DEFINITIONS")
    summary_lines.append("-" * 80)
    summary_lines.append(f"  Return Method: {return_definitions.get('return_method', 'N/A')}")
    summary_lines.append(f"  Return Type: {return_definitions.get('return_type', 'N/A')}")
    summary_lines.append(f"  Horizon Days: {return_definitions.get('horizon_days', 'N/A')}")
    summary_lines.append(f"  Horizon Type: {return_definitions.get('horizon_type', 'N/A')}")
    summary_lines.append("")

    # Validation Period
    summary_lines.append("VALIDATION PERIOD")
    summary_lines.append("-" * 80)
    summary_lines.append(f"  Start Date: {validation_period.get('start_date', 'N/A')}")
    summary_lines.append(f"  End Date: {validation_period.get('end_date', 'N/A')}")
    horizon_days = validation_period.get(
        "horizon_days", validation_period.get("duration_days", "N/A")
    )
    summary_lines.append(f"  Horizon: {horizon_days} days")
    summary_lines.append("")

    # Strategy Results
    summary_lines.append("STRATEGY RESULTS")
    summary_lines.append("-" * 80)
    for strategy_name, strategy_data in strategies.items():
        title_name = strategy_name.replace("_", " ").title()
        summary_lines.append(f"\n{title_name}:")

        # Portfolio weights
        weights = strategy_data.get("weights", {})
        summary_lines.append(f"  Weights: {weights}")

        # Returns
        predicted_return = strategy_data.get("predicted", {}).get("expected_return", 0)
        realized_return = strategy_data.get("realized", {}).get("realized_return", 0)
        summary_lines.append(
            f"  Predicted Return: {predicted_return:.4f} ({predicted_return*100:.2f}%)"
        )
        summary_lines.append(
            f"  Realized Return: {realized_return:.4f} ({realized_return*100:.2f}%)"
        )

        # Forecast error
        forecast = strategy_data.get("validation", {}).get("return_forecast", {})
        error_pct = forecast.get("error_pct", 0)
        summary_lines.append(f"  Forecast Error: {error_pct:.2f}%")

        # CVaR coverage
        validation_alpha = validation_settings.get("validation_alpha", 0.95)
        # Access cvar_coverage with float key (JSON may serialize as string or float)
        cvar_coverage_dict = strategy_data.get("validation", {}).get("cvar_coverage", {})
        # Try float key first, then string key
        cvar_cov = cvar_coverage_dict.get(
            validation_alpha, cvar_coverage_dict.get(str(validation_alpha), {})
        )
        coverage = cvar_cov.get("coverage", False)
        coverage_status = "PASS ✓" if coverage else "FAIL ✗"
        summary_lines.append(f"  CVaR Coverage ({int(validation_alpha*100)}%): {coverage_status}")

    # Create figure with text
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.axis("off")

    # Display text
    text_content = "\n".join(summary_lines)
    ax.text(
        0.05,
        0.95,
        text_content,
        verticalalignment="top",
        horizontalalignment="left",
        transform=ax.transAxes,
        fontsize=10,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
    )

    plt.tight_layout()

    try:
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except OSError as e:
        plt.close(fig)
        raise OSError(
            f"[ERROR] Cannot save validation summary plot\n"
            f"  Path: {output_path}\n"
            f"  Error: {e}\n"
        )


def generate_validation_plots(
    validation_data: Dict, output_dir: Path, run_id: str, dpi: int = 150
) -> None:
    """
    Generate all 9 validation visualization plots.

    Args:
        validation_data: Dictionary from validation_results.json
        output_dir: Directory to save PNG files
        run_id: Run ID to load validation returns for advanced plots
        dpi: Resolution for output images (default: 150)

    Raises:
        ValueError: If validation data is invalid
        FileNotFoundError: If required data files not found
        OSError: If file operations fail
    """
    # Create output directory
    _create_plots_directory(output_dir)

    # Define plot files
    plots = [
        ("01_portfolio_allocations.png", plot_portfolio_allocations, False),
        ("02_return_comparison.png", plot_return_comparison, False),
        ("03_var_cvar_comparison.png", plot_var_cvar_comparison, False),
        ("04_cvar_coverage.png", plot_cvar_coverage, False),
        ("05_forecast_errors.png", plot_forecast_errors, False),
        ("06_var_cvar_histogram.png", plot_var_cvar_histogram, True),
        ("07_rolling_losses_vs_var.png", plot_rolling_losses_vs_var, True),
        ("08_exceedance_table.png", plot_exceedance_table, True),
        ("09_validation_summary.png", plot_validation_summary, False),
    ]

    # Generate each plot
    for filename, plot_func, needs_run_id in plots:
        output_path = output_dir / filename
        try:
            if needs_run_id:
                plot_func(validation_data, output_path, run_id, dpi)
            else:
                plot_func(validation_data, output_path, dpi)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to generate {filename}: {e}")
