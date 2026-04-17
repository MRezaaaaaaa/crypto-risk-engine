"""Forward validation of portfolio risk forecasts.

This module provides functionality to validate portfolio optimization results
by comparing predicted risk metrics (CVaR, VaR, expected return) against
actual realized returns from future price data. This is an out-of-sample
forward test, not a backtest.

Key Concepts:
- Forward Validation: Test predictions on future data not seen during optimization
- CVaR Coverage: Did actual worst-case losses stay within predicted CVaR bounds?
- VaR Violations: Count days where returns breached VaR threshold
- Return Forecast Error: Difference between actual and predicted returns
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def compute_realized_returns(
    weights: Dict[str, float],
    price_data: pd.DataFrame,
    cash_return: float,
    horizon_days: int,
    price_field: str = "close",
) -> Tuple[pd.Series, float, Dict[str, float]]:
    """Compute realized portfolio returns from weights and price data.

    Args:
        weights: Portfolio weights by asset (e.g., {"BTC": 0.6, "CASH": 0.4})
        price_data: DataFrame with columns ['timestamp', price_field]
        cash_return: Annual risk-free rate for cash holdings
        horizon_days: Validation horizon in days
        price_field: Column name for price data (default: 'close')

    Returns:
        Tuple containing:
        - Daily portfolio returns (pandas Series)
        - Cumulative portfolio return over horizon
        - Per-asset returns dictionary
    """
    # Extract price series from DataFrame
    if price_field not in price_data.columns:
        raise ValueError(
            f"[ERROR] Realized Returns: price_field '{price_field}' not in price_data\n"
            f"  Available columns: {list(price_data.columns)}\n"
            f"  Fix: Ensure load_validation_prices returns correct price_field column"
        )

    btc_prices = price_data[price_field]

    # Calculate daily BTC simple returns
    btc_daily_returns = btc_prices.pct_change().dropna()

    # Calculate daily cash returns (risk-free rate pro-rated daily)
    daily_cash_return = cash_return / 365.0

    # Get weights (handle BTC-only portfolios where CASH may not be present)
    btc_weight = weights.get("BTC", 1.0)
    cash_weight = weights.get("CASH", 0.0)

    # Compute daily portfolio returns
    portfolio_daily_returns = btc_weight * btc_daily_returns + cash_weight * daily_cash_return

    # Compute cumulative portfolio return: (1+r1)*(1+r2)*...*(1+rn) - 1
    cumulative_return = (1 + portfolio_daily_returns).prod() - 1

    # Compute per-asset cumulative returns
    btc_cumulative_return = (1 + btc_daily_returns).prod() - 1
    cash_cumulative_return = (1 + daily_cash_return) ** len(btc_daily_returns) - 1

    per_asset_returns = {
        "BTC": btc_cumulative_return,
        "CASH": cash_cumulative_return,
    }

    return portfolio_daily_returns, cumulative_return, per_asset_returns


def check_cvar_coverage(
    realized_returns: pd.Series, predicted_cvar_loss: float, alpha: float
) -> Tuple[bool, float]:
    """Check if actual CVaR stayed within predicted bounds.

    Args:
        realized_returns: Daily portfolio returns
        predicted_cvar_loss: Predicted CVaR loss from optimization (>= 0)
        alpha: Confidence level (e.g., 0.95)

    Returns:
        Tuple containing:
        - Boolean: True if actual CVaR <= predicted CVaR (coverage holds)
        - Actual CVaR loss computed from realized returns
    """
    # Convert Series to numpy array
    returns_array = realized_returns.values

    # Compute VaR: (1-alpha) quantile of returns
    var = np.quantile(returns_array, 1 - alpha)

    # Compute CVaR: mean of returns in tail (returns <= VaR)
    tail_returns = returns_array[returns_array <= var]

    if tail_returns.size == 0:
        # Edge case: all returns better than VaR
        actual_cvar_return = var
    else:
        actual_cvar_return = float(tail_returns.mean())

    # Convert to loss convention (negative return = positive loss)
    # CVaR return is typically negative in the tail, so -cvar_return gives loss
    actual_cvar_loss = -actual_cvar_return

    # Coverage holds if actual loss <= predicted loss
    coverage = actual_cvar_loss <= predicted_cvar_loss

    return coverage, actual_cvar_loss


def count_var_violations(
    realized_returns: pd.Series, predicted_var: float, alpha: float
) -> Tuple[int, float, float]:
    """Count days where returns breached VaR threshold.

    Args:
        realized_returns: Daily portfolio returns
        predicted_var: Predicted VaR from optimization (negative value)
        alpha: Confidence level (e.g., 0.95)

    Returns:
        Tuple containing:
        - Count of violations (days worse than VaR)
        - Violation rate (violations / total days)
        - Expected violation rate (1 - alpha)
    """
    # Count days where actual return is worse than (less than) predicted VaR
    # VaR is negative (e.g., -0.05 means 5% loss), so returns < VaR are violations
    violations = np.sum(realized_returns.values < predicted_var)

    # Calculate violation rate
    total_days = len(realized_returns)
    violation_rate = float(violations) / total_days if total_days > 0 else 0.0

    # Expected violation rate is (1 - alpha)
    # For alpha=0.95, we expect 5% violations
    expected_rate = 1.0 - alpha

    return int(violations), violation_rate, expected_rate


def validate_portfolio_forward(
    run_id: str,
    validation_config: Optional[Dict] = None,
    base_dir: Optional[Path] = None,
    alpha: float = 0.95,
    cash_return: float = 0.03,
) -> Dict:
    """Validate portfolio risk forecasts using future realized price data.

    This is the main orchestration function that:
    1. Loads analysis results from the run directory
    2. Fetches realized BTC prices from MC end date + horizon
    3. Computes actual returns for each strategy
    4. Validates CVaR coverage, counts VaR violations
    5. Computes return forecast errors
    6. Returns validation results dictionary

    Args:
        run_id: Portfolio run identifier (e.g., "20240101_120000")
        validation_config: Validation configuration dict with date_range and data_source
                          If None, auto-calculate from meta.json + forecast_days
        base_dir: Base directory for artifacts (defaults to artifacts/runs/)
        alpha: Confidence level for risk metrics (default: 0.95)
        cash_return: Annual risk-free rate for cash holdings (default: 0.03)

    Returns:
        Dictionary containing validation results for all strategies

    """
    from btc_mc.portfolio.artifact_loader import load_analysis_results
    from btc_mc.portfolio.risk_metrics import compute_metrics

    # Set default base directory
    if base_dir is None:
        base_dir = Path("artifacts/runs")

    # 1. Load analysis results and configuration
    analysis_results = load_analysis_results(run_id, str(base_dir))

    # Load meta.json for return definitions
    run_dir = base_dir / run_id
    with open(run_dir / "meta.json") as f:
        meta = json.load(f)

    # Extract return definitions from config
    portfolio_config = meta["config"].get("portfolio", {})
    return_method = portfolio_config.get("return_method", "horizon")
    return_type = portfolio_config.get("return_type", "log")
    confidence_levels = portfolio_config.get("confidence_levels", [0.90, 0.95, 0.99])
    optimization_alpha = portfolio_config.get("optimization_alpha", 0.95)

    # Load risk_free_rate from portfolio config, fallback to function parameter
    config_risk_free_rate = portfolio_config.get("risk_free_rate", None)
    if config_risk_free_rate is not None:
        cash_return = config_risk_free_rate
    # else: use the cash_return parameter passed to the function

    # 2. Determine validation period
    if validation_config is None:
        # Auto-calculate from meta.json
        start_date, end_date, horizon_days = determine_validation_period(run_id, base_dir)
        # Use defaults for validation settings
        time_anchor = "close"
        price_field = "close"
        interval = meta["config"].get("interval", "1d")
        data_source = "binance"
    else:
        start_date = validation_config["date_range"]["start_date"]
        end_date = validation_config["date_range"]["end_date"]
        # Calculate horizon_days from date range
        start = datetime.fromisoformat(start_date)
        end = datetime.fromisoformat(end_date)
        horizon_days = (end - start).days + 1
        # Extract validation settings
        time_anchor = validation_config.get("time_anchor", "close")
        price_field = validation_config.get("price_field", "close")
        interval = validation_config.get("interval", "1d")
        data_source = validation_config.get("data_source", "binance")

    # 3. Load realized BTC prices
    btc_prices = load_validation_prices(validation_config, start_date, end_date)

    # Calculate actual horizon_days from realized price data (trading days, not calendar days)
    # This handles weekends/holidays that Binance skips
    actual_horizon_days = len(btc_prices) - 1  # Number of daily returns = price_points - 1

    # Initialize validation results with metadata
    validation_results = {
        "run_id": run_id,
        "validation_settings": {
            "confidence_levels": [float(cl) for cl in confidence_levels],
            "optimization_alpha": float(optimization_alpha),
            "validation_alpha": float(alpha),
            "time_anchor": time_anchor,
            "price_field": price_field,
            "interval": interval,
            "data_source": data_source,
            "risk_free_rate": float(cash_return),
        },
        "return_definitions": {
            "return_method": return_method,
            "return_type": return_type,
            "horizon_days": actual_horizon_days,
            "horizon_type": "cumulative",
            "risk_free_rate": float(cash_return),
        },
        "validation_period": {
            "start_date": start_date,
            "end_date": end_date,
            "horizon_days": actual_horizon_days,
        },
        "strategies": {},
        # Store OUT-OF-SAMPLE price data for plotting
        # Convert timestamps to ISO format strings for JSON serialization
        "oos_prices": {
            col: (
                [ts.isoformat() if hasattr(ts, "isoformat") else ts for ts in btc_prices[col]]
                if col == "timestamp"
                else btc_prices[col].tolist()
            )
            for col in btc_prices.columns
        },
    }

    # 4. Validate each strategy
    strategy_keys = ["min_cvar_strategy", "target_return_strategy"]
    if (
        "max_return_strategy" in analysis_results
        and analysis_results["max_return_strategy"].get("status") != "failed"
    ):
        strategy_keys.append("max_return_strategy")

    for strategy_key in strategy_keys:
        strategy_data = analysis_results[strategy_key]

        # Compute realized returns
        weights = strategy_data["weights"]
        portfolio_returns, cum_return, per_asset_returns = compute_realized_returns(
            weights, btc_prices, cash_return, actual_horizon_days, price_field
        )

        # Compute comprehensive realized risk metrics at all confidence levels
        realized_metrics = compute_metrics(portfolio_returns.values, confidence_levels)

        # Extract predicted metrics with proper loss convention
        predicted_return = strategy_data["expected_return"]
        predicted_cvar_loss = strategy_data["cvar_loss"]
        predicted_cvar_return = strategy_data["cvar_return"]

        # Get VaR/CVaR at all levels from analysis results if available
        predicted_var_all = strategy_data.get("var_all_levels", {})
        predicted_cvar_all = strategy_data.get("cvar_all_levels", {})

        # Check CVaR coverage at optimization alpha
        cvar_coverage, actual_cvar_loss = check_cvar_coverage(
            portfolio_returns, predicted_cvar_loss, optimization_alpha
        )

        # Count VaR violations at optimization alpha
        # Extract VaR for optimization_alpha from var_all_levels
        if predicted_var_all and str(optimization_alpha) in predicted_var_all:
            predicted_var_loss = -predicted_var_all[str(optimization_alpha)]  # Convert to loss
        else:
            predicted_var_loss = predicted_cvar_loss  # Fallback approximation

        predicted_var_return = -predicted_var_loss
        var_violations, var_violation_rate, expected_rate = count_var_violations(
            portfolio_returns, predicted_var_return, optimization_alpha
        )

        # Build predicted metrics with all confidence levels (enforce loss convention)
        predicted_metrics = {
            "expected_return": float(predicted_return),
            "cvar_loss": float(predicted_cvar_loss),  # Must be >= 0
            "cvar_return": float(predicted_cvar_return),  # Must be <= 0
            "volatility": float(strategy_data.get("volatility", 0.0)),
        }

        # Add VaR/CVaR at all confidence levels with loss convention
        if predicted_var_all:
            predicted_metrics["var_loss_all_levels"] = {
                float(alpha_str): float(-val) if val < 0 else float(val)
                for alpha_str, val in predicted_var_all.items()
            }
            predicted_metrics["var_return_all_levels"] = {
                float(alpha_str): float(val) for alpha_str, val in predicted_var_all.items()
            }

        if predicted_cvar_all:
            predicted_metrics["cvar_loss_all_levels"] = {
                float(alpha_str): float(-val) if val < 0 else float(val)
                for alpha_str, val in predicted_cvar_all.items()
            }
            predicted_metrics["cvar_return_all_levels"] = {
                float(alpha_str): float(val) for alpha_str, val in predicted_cvar_all.items()
            }

        # Build realized metrics with all confidence levels (enforce loss convention)
        # Loss convention: L = max(0, -R) ensures all losses >= 0
        # Negative "losses" represent gains, clamped to 0
        realized_metrics_dict = {
            "realized_return": float(cum_return),
            "realized_volatility": float(realized_metrics.volatility),
            "var_loss_all_levels": {
                float(a): float(max(0.0, -realized_metrics.var[a])) for a in confidence_levels
            },  # L = max(0, -R)
            "var_return_all_levels": {
                float(a): float(realized_metrics.var[a]) for a in confidence_levels
            },
            "cvar_loss_all_levels": {
                float(a): float(max(0.0, -realized_metrics.cvar[a])) for a in confidence_levels
            },  # L = max(0, -R)
            "cvar_return_all_levels": {
                float(a): float(realized_metrics.cvar[a]) for a in confidence_levels
            },
            "var_violations": {
                float(optimization_alpha): {
                    "count": int(var_violations),
                    "rate": float(var_violation_rate),
                    "expected_rate": float(expected_rate),
                    "coverage": bool(
                        var_violation_rate <= expected_rate * 1.5
                    ),  # Allow 50% tolerance
                }
            },
        }

        # Validation summary
        realized_cvar_loss_at_alpha = float(max(0.0, -realized_metrics.cvar[optimization_alpha]))
        validation_summary = {
            "cvar_coverage": {
                float(optimization_alpha): {
                    "predicted_cvar_loss": float(predicted_cvar_loss),
                    "realized_cvar_loss": realized_cvar_loss_at_alpha,
                    "coverage": bool(realized_cvar_loss_at_alpha <= predicted_cvar_loss),
                }
            },
            "return_forecast": {
                "predicted_return": float(predicted_return),
                "realized_return": float(cum_return),
                "error": float(cum_return - predicted_return),
                "error_pct": float(
                    ((cum_return - predicted_return) / predicted_return * 100)
                    if predicted_return != 0
                    else 0.0
                ),
            },
        }

        # Store validation results for this strategy
        validation_results["strategies"][strategy_key] = {
            "weights": weights,
            "predicted": predicted_metrics,
            "realized": realized_metrics_dict,
            "validation": validation_summary,
        }

    return validation_results


def determine_validation_period(
    run_id: str, base_dir: Path = Path("artifacts/runs")
) -> Tuple[str, str, int]:
    """Auto-calculate validation period from meta.json + forecast_days.

    This function computes the validation period when no explicit validation
    config is provided. It extracts the MC simulation end date from meta.json
    and calculates the validation period as the forecast period immediately
    following the MC simulation.

    Args:
        run_id: Portfolio run identifier
        base_dir: Base directory for artifacts (defaults to artifacts/runs/)

    Returns:
        Tuple of (start_date, end_date, horizon_days) in ISO format

    Example:
        If MC simulation ended on 2024-01-01 with forecast_days=30:
        - start_date: "2024-01-02" (MC end + 1 day)
        - end_date: "2024-01-31" (start + 30 days)
        - horizon_days: 30
    """
    # Load meta.json
    run_dir = base_dir / run_id
    meta_file = run_dir / "meta.json"

    if not meta_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Validation Period: meta.json not found for run '{run_id}'\n"
            f"  Expected: {meta_file}\n"
            f"  Fix: Check run_id or run 'btc-mc run' to create simulation"
        )

    with open(meta_file) as f:
        meta = json.load(f)

    # Extract MC end date and forecast days
    mc_end_date_str = meta["config"]["date_range"]["end_date"]
    forecast_days = meta["config"]["mc"]["forecast_days"]

    # Parse MC end date
    mc_end_date = datetime.fromisoformat(mc_end_date_str)

    # Calculate validation period
    # Validation starts the day after MC simulation ended
    validation_start = mc_end_date + timedelta(days=1)
    # Validation ends after forecast_days
    validation_end = validation_start + timedelta(days=forecast_days - 1)

    # Convert to ISO format strings
    start_date = validation_start.strftime("%Y-%m-%d")
    end_date = validation_end.strftime("%Y-%m-%d")

    return start_date, end_date, forecast_days


def _parse_interval_to_seconds(interval: str) -> int:
    """Parse interval string to seconds.

    Args:
        interval: Interval string (e.g., '1d', '4h', '1h', '15m')

    Returns:
        Number of seconds in the interval

    Raises:
        ValueError: If interval format is invalid
    """
    import re

    match = re.match(r"(\d+)([mhdw])", interval.lower())
    if not match:
        raise ValueError(f"Invalid interval format: {interval}")

    value, unit = int(match.group(1)), match.group(2)

    multipliers = {
        "m": 60,  # minutes
        "h": 3600,  # hours
        "d": 86400,  # days
        "w": 604800,  # weeks
    }

    return value * multipliers[unit]


def load_validation_prices(
    validation_config: Optional[Dict], start_date: str, end_date: str
) -> pd.DataFrame:
    """Load validation price data from Binance API or CSV.

    Supports two data sources:
    1. Binance API: Fetches OHLC data automatically
    2. CSV file: Loads from user-provided CSV file

    Args:
        validation_config: Optional validation config with data_source, time_anchor,
                          price_field, interval, and csv_path
                          If None, defaults to Binance API with close time/price
        start_date: Validation period start date (ISO format YYYY-MM-DD)
        end_date: Validation period end date (ISO format YYYY-MM-DD)

    Returns:
        DataFrame with columns: ['timestamp', price_field]
        - 'timestamp': datetime column (not index) based on time_anchor
        - price_field: selected price column (e.g., 'close', 'open')

    Raises:
        ValueError: If CSV format is invalid or date range mismatch
        FileNotFoundError: If CSV file not found
        FetchError: If Binance API request fails
    """
    # Get config parameters with defaults
    data_source = (
        validation_config.get("data_source", "binance") if validation_config else "binance"
    )
    time_anchor = validation_config.get("time_anchor", "close") if validation_config else "close"
    price_field = validation_config.get("price_field", "close") if validation_config else "close"
    interval = validation_config.get("interval", "1d") if validation_config else "1d"

    if data_source == "binance":
        # Use Binance API to fetch prices
        from btc_mc.fetcher import BinanceFetcher

        # Convert ISO dates to timestamps (milliseconds)
        start_dt = datetime.fromisoformat(start_date)
        end_dt = datetime.fromisoformat(end_date)
        start_ts = int(start_dt.timestamp() * 1000)
        end_ts = int(end_dt.timestamp() * 1000)

        # Fetch OHLC data
        fetcher = BinanceFetcher(symbol="BTCUSDT", interval=interval)
        df = fetcher.fetch_ohlc(start_ts, end_ts)

        # Validate DataFrame is not empty
        if df is None or df.empty:
            raise ValueError(
                f"[ERROR] Validation: No data returned from Binance API\n"
                f"  Period: {start_date} to {end_date}\n"
                f"  Interval: {interval}\n"
                f"  Fix: Check date range and internet connection"
            )

        # BinanceFetcher returns timestamp as INDEX, reset it to get as column
        # Columns after reset: timestamp, open, high, low, close, volume
        df = df.reset_index()

        # Select timestamp based on time_anchor
        if time_anchor == "close":
            # Calculate close_time by adding interval to open time
            interval_seconds = _parse_interval_to_seconds(interval)
            df["timestamp"] = df["timestamp"] + pd.Timedelta(seconds=interval_seconds)
        # else: timestamp already in df as open time, keep as-is

        # Validate price_field exists
        if price_field not in df.columns:
            raise ValueError(
                f"[ERROR] Validation: price_field '{price_field}' not in Binance data\n"
                f"  Available: {list(df.columns)}\n"
                f"  Fix: Use 'open', 'high', 'low', or 'close'"
            )

        # Return DataFrame with timestamp and selected price field
        result_df = df[["timestamp", price_field]].copy()
        result_df = result_df.sort_values("timestamp").reset_index(drop=True)

    elif data_source == "csv":
        # Load from CSV file
        csv_path = validation_config.get("csv_path")
        if not csv_path:
            raise ValueError(
                "[ERROR] Validation: csv_path required when data_source='csv'\n"
                "  Fix: Add csv_path to validation config"
            )

        # Check file exists
        csv_file = Path(csv_path)
        if not csv_file.exists():
            raise FileNotFoundError(
                f"[ERROR] Validation: CSV file not found at '{csv_path}'\n"
                f"  Fix: Check file path or use data_source='binance'"
            )

        # Load CSV
        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            raise ValueError(
                f"[ERROR] Validation: Failed to read CSV file '{csv_path}'\n"
                f"  Error: {e}\n"
                f"  Fix: Ensure valid CSV format"
            ) from e

        # CSV can have 'timestamp' (open time) or if from prices.json, column names are timestamps
        # If columns look like timestamps, need to transpose
        if len(df.columns) > 0 and all(
            col.replace("-", "")
            .replace(":", "")
            .replace("T", "")
            .replace("Z", "")
            .replace(".", "")
            .isdigit()
            or col.startswith("20")
            for col in df.columns[:5]
        ):
            # This looks like prices.json format where columns are timestamps
            # Transpose to get timestamp as rows
            df = df.T
            df.index.name = "timestamp"
            df.reset_index(inplace=True)
            # Rename value column
            if len(df.columns) == 2:
                df.columns = ["timestamp", "close"]

        # Validate timestamp column exists
        if "timestamp" not in df.columns:
            raise ValueError(
                f"[ERROR] Validation: CSV missing 'timestamp' column\n"
                f"  Found columns: {list(df.columns)}\n"
                f"  Fix: CSV must have 'timestamp' column with open time"
            )

        # Parse timestamp column (support ISO and Unix formats)
        try:
            # Try parsing as ISO format first
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        except Exception:
            try:
                # Try parsing as Unix timestamp (milliseconds)
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            except Exception as e:
                raise ValueError(
                    f"[ERROR] Validation: Invalid timestamp format in CSV\n"
                    f"  Error: {e}\n"
                    f"  Fix: Use ISO format (YYYY-MM-DD) or Unix timestamp (ms)"
                ) from e

        # Validate price_field exists
        if price_field not in df.columns:
            raise ValueError(
                f"[ERROR] Validation: CSV missing price_field '{price_field}'\n"
                f"  Available columns: {list(df.columns)}\n"
                f"  Fix: CSV must have '{price_field}' column"
            )

        # Validate prices are numeric and positive
        try:
            df[price_field] = df[price_field].astype(float)
        except Exception as e:
            raise ValueError(
                f"[ERROR] Validation: Non-numeric values in '{price_field}' column\n"
                f"  Error: {e}\n"
                f"  Fix: Ensure {price_field} column contains only numeric values"
            ) from e

        if (df[price_field] <= 0).any():
            raise ValueError(
                f"[ERROR] Validation: Found non-positive prices in '{price_field}' column\n"
                "  Fix: All prices must be > 0"
            )

        # Check date range coverage BEFORE shifting timestamps (normalize to date-only for comparison)
        df_start = df["timestamp"].min().normalize()
        df_end = df["timestamp"].max().normalize()
        requested_start = pd.to_datetime(start_date).normalize()
        requested_end = pd.to_datetime(end_date).normalize()

        if df_start > requested_start or df_end < requested_end:
            raise ValueError(
                f"[ERROR] Validation: CSV date range insufficient\n"
                f"  Requested: {start_date} to {end_date}\n"
                f"  CSV has: {df_start.strftime('%Y-%m-%d')} to {df_end.strftime('%Y-%m-%d')}\n"
                f"  Fix: Provide CSV with full date range coverage"
            )

        # Compute close_time if time_anchor is 'close' (AFTER date range validation)
        if time_anchor == "close":
            # Add interval to timestamp to get close time
            interval_seconds = _parse_interval_to_seconds(interval)
            df["timestamp"] = df["timestamp"] + pd.Timedelta(seconds=interval_seconds)

        # Return DataFrame with timestamp and selected price field
        result_df = df[["timestamp", price_field]].copy()
        result_df = result_df.sort_values("timestamp").reset_index(drop=True)

    else:
        raise ValueError(
            f"[ERROR] Validation: Invalid data_source '{data_source}'\n"
            f"  Valid options: 'binance' or 'csv'\n"
            f"  Fix: Set data_source to 'binance' or 'csv' in validation config"
        )

    # Validate result has required structure
    if "timestamp" not in result_df.columns or price_field not in result_df.columns:
        raise ValueError(
            f"[ERROR] Validation: Result missing required columns\n"
            f"  Expected: ['timestamp', '{price_field}']\n"
            f"  Got: {list(result_df.columns)}"
        )

    # Ensure timestamps are monotonic increasing
    if not result_df["timestamp"].is_monotonic_increasing:
        result_df = result_df.sort_values("timestamp").reset_index(drop=True)

    return result_df
