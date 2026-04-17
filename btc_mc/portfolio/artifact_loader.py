"""Load Monte Carlo simulation outputs from artifacts directory.

This module provides functionality to load MC simulation results from
the artifacts/runs/<run_id>/ directory structure, supporting both
explicit run ID specification and automatic latest run detection.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class RunData:
    """Monte Carlo run data loaded from artifacts.

    Attributes:
        run_id: Unique run identifier (timestamp-based)
        mc_paths: DataFrame of simulated price paths (num_paths x forecast_days)
        meta: Dictionary containing run metadata and configuration
        run_dir: Path to run directory
    """

    run_id: str
    mc_paths: pd.DataFrame
    meta: dict
    run_dir: Path


def load_run(run_id: Optional[str] = None, base_dir: str = "artifacts/runs") -> RunData:
    """Load Monte Carlo simulation output from artifacts.

    Args:
        run_id: Optional run ID. If None, loads latest run.
        base_dir: Base artifacts directory path.

    Returns:
        RunData containing MC paths and metadata.

    Raises:
        FileNotFoundError: If run directory or required files not found.
        ValueError: If artifact files are malformed or invalid.
    """
    base_path = Path(base_dir)

    # Validate base directory exists
    if not base_path.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: Base artifacts directory not found at '{base_dir}'\n"
            f"  Expected: Valid artifacts/runs/ directory\n"
            f"  Fix: Run 'btc-mc run' first to create simulation artifacts"
        )

    # Find run directory
    if run_id is None:
        # Find latest run by sorting directories
        run_dirs = sorted([d for d in base_path.iterdir() if d.is_dir()])
        if not run_dirs:
            raise FileNotFoundError(
                f"[ERROR] Artifact Loader: No run directories found in '{base_dir}'\n"
                f"  Expected: At least one run directory (e.g., 20251223_200325)\n"
                f"  Fix: Run 'btc-mc run' first to create simulation artifacts"
            )
        run_dir = run_dirs[-1]
        run_id = run_dir.name
    else:
        run_dir = base_path / run_id
        if not run_dir.exists():
            raise FileNotFoundError(
                f"[ERROR] Artifact Loader: Run directory '{run_id}' not found in '{base_dir}'\n"
                f"  Expected: Valid run directory artifacts/runs/{run_id}/\n"
                f"  Fix: Check run_id or run 'btc-mc run' to create new simulation"
            )

    # Load and validate mc_paths.json
    mc_paths_file = run_dir / "mc_paths.json"
    if not mc_paths_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: mc_paths.json not found in run '{run_id}'\n"
            f"  Expected: {mc_paths_file}\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        )

    try:
        with open(mc_paths_file) as f:
            mc_paths_data = json.load(f)
        mc_paths = pd.DataFrame(mc_paths_data)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"[ERROR] Artifact Loader: mc_paths.json is malformed in run '{run_id}'\n"
            f"  Error: {e}\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        ) from e
    except Exception as e:
        raise ValueError(
            f"[ERROR] Artifact Loader: Failed to load mc_paths.json from run '{run_id}'\n"
            f"  Error: {e}\n"
            f"  Fix: Check file format or run 'btc-mc run' to create new simulation"
        ) from e

    # Validate mc_paths structure
    if mc_paths.empty:
        raise ValueError(
            f"[ERROR] Artifact Loader: mc_paths.json is empty in run '{run_id}'\n"
            f"  Expected: Non-empty DataFrame with shape (num_paths, forecast_days)\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        )

    # Load and validate meta.json
    meta_file = run_dir / "meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: meta.json not found in run '{run_id}'\n"
            f"  Expected: {meta_file}\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        )

    try:
        with open(meta_file) as f:
            meta = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"[ERROR] Artifact Loader: meta.json is malformed in run '{run_id}'\n"
            f"  Error: {e}\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        ) from e

    # Validate meta structure
    required_meta_keys = ["run_id", "config"]
    for key in required_meta_keys:
        if key not in meta:
            raise ValueError(
                f"[ERROR] Artifact Loader: meta.json missing required key '{key}' in run '{run_id}'\n"
                f"  Expected: meta.json with keys: {required_meta_keys}\n"
                f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
            )

    # Validate meta.config.mc structure
    if "mc" not in meta["config"]:
        raise ValueError(
            f"[ERROR] Artifact Loader: meta.json missing config.mc in run '{run_id}'\n"
            f"  Expected: meta.config.mc with MC configuration\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        )

    required_mc_keys = ["forecast_days", "num_paths"]
    for key in required_mc_keys:
        if key not in meta["config"]["mc"]:
            raise ValueError(
                f"[ERROR] Artifact Loader: meta.json missing config.mc.{key} in run '{run_id}'\n"
                f"  Expected: meta.config.mc with keys: {required_mc_keys}\n"
                f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
            )

    # Validate mc_paths dimensions match meta
    expected_num_paths = meta["config"]["mc"]["num_paths"]
    expected_forecast_days = meta["config"]["mc"]["forecast_days"]
    actual_shape = mc_paths.shape

    if actual_shape != (expected_num_paths, expected_forecast_days):
        raise ValueError(
            f"[ERROR] Artifact Loader: mc_paths.json shape mismatch in run '{run_id}'\n"
            f"  Expected: ({expected_num_paths}, {expected_forecast_days}) "
            f"from meta.json (num_paths x forecast_days)\n"
            f"  Actual: {actual_shape}\n"
            f"  Fix: Run directory may be corrupted. Run 'btc-mc run' to create new simulation"
        )

    return RunData(
        run_id=run_id,
        mc_paths=mc_paths,
        meta=meta,
        run_dir=run_dir,
    )


def load_analysis_results(run_id: Optional[str] = None, base_dir: str = "artifacts/runs") -> dict:
    """Load portfolio analysis results from artifacts.

    Args:
        run_id: Optional run ID. If None, loads latest run.
        base_dir: Base artifacts directory path.

    Returns:
        Dictionary containing portfolio analysis results with strategy weights
        and predicted risk metrics.

    Raises:
        FileNotFoundError: If analysis results file not found.
        ValueError: If analysis results file is malformed or missing required fields.
    """
    base_path = Path(base_dir)

    # Find run directory (same logic as load_run)
    if run_id is None:
        run_dirs = sorted([d for d in base_path.iterdir() if d.is_dir()])
        if not run_dirs:
            raise FileNotFoundError(
                f"[ERROR] Artifact Loader: No run directories found in '{base_dir}'\n"
                f"  Expected: At least one run directory\n"
                f"  Fix: Run 'btc-mc run' first to create simulation artifacts"
            )
        run_dir = run_dirs[-1]
        run_id = run_dir.name
    else:
        run_dir = base_path / run_id
        if not run_dir.exists():
            raise FileNotFoundError(
                f"[ERROR] Artifact Loader: Run directory '{run_id}' not found\n"
                f"  Expected: Valid run directory artifacts/runs/{run_id}/\n"
                f"  Fix: Check run_id or run 'btc-mc run'"
            )

    # Load analysis_results.json from portfolio subdirectory
    analysis_file = run_dir / "portfolio" / "analysis_results.json"
    if not analysis_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: analysis_results.json not found for run '{run_id}'\n"
            f"  Expected: {analysis_file}\n"
            f"  Fix: Run 'btc-mc portfolio analyze' first to generate portfolio analysis"
        )

    try:
        with open(analysis_file) as f:
            analysis_results = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"[ERROR] Artifact Loader: analysis_results.json is malformed in run '{run_id}'\n"
            f"  Error: {e}\n"
            f"  Fix: Re-run 'btc-mc portfolio analyze' to regenerate analysis"
        ) from e

    # Validate required fields
    required_keys = ["run_id", "asset_names", "min_cvar_strategy", "target_return_strategy"]
    for key in required_keys:
        if key not in analysis_results:
            raise ValueError(
                f"[ERROR] Artifact Loader: analysis_results.json missing required key '{key}'\n"
                f"  Expected: Keys {required_keys}\n"
                f"  Fix: Re-run 'btc-mc portfolio analyze' to regenerate analysis"
            )

    # Validate strategy structure
    for strategy_key in ["min_cvar_strategy", "target_return_strategy"]:
        strategy = analysis_results[strategy_key]
        required_strategy_keys = ["weights", "expected_return", "cvar_loss", "cvar_return"]

        for key in required_strategy_keys:
            if key not in strategy:
                raise ValueError(
                    f"[ERROR] Artifact Loader: {strategy_key} missing required key '{key}'\n"
                    f"  Expected: Keys {required_strategy_keys}\n"
                    f"  Fix: Re-run 'btc-mc portfolio analyze' to regenerate analysis"
                )

    return analysis_results


def load_validation_returns(run_id: str, base_dir: str = "artifacts/runs") -> Dict[str, np.ndarray]:
    """Load realized return time series for all strategies from validation period.

    Args:
        run_id: Portfolio run identifier (e.g., "20240101_120000")
        base_dir: Base artifacts directory path (default: "artifacts/runs")

    Returns:
        Dictionary mapping strategy names to numpy arrays of realized daily returns

    Raises:
        FileNotFoundError: If validation results or price data not found
        ValueError: If validation data is malformed
    """
    base_path = Path(base_dir)
    run_dir = base_path / run_id

    # Load validation_results.json
    validation_file = run_dir / "portfolio" / "validation_results.json"
    if not validation_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Validation results not found for run '{run_id}'\n"
            f"  Expected file: {validation_file}\n"
            f"  Fix: Run 'btc-mc portfolio validate-forward {run_id}' first"
        )

    with open(validation_file) as f:
        validation_data = json.load(f)

    # Extract validation settings
    val_settings = validation_data.get("validation_settings", {})
    val_period = validation_data.get("validation_period", {})
    start_date = val_period.get("start_date")
    end_date = val_period.get("end_date")
    horizon_days = val_period.get("horizon_days")
    cash_return = val_settings.get("risk_free_rate", 0.03)
    price_field = val_settings.get("price_field", "close")

    if not all([start_date, end_date, horizon_days]):
        raise ValueError(
            f"[ERROR] Missing validation period information in {validation_file}\n"
            "  Required fields: start_date, end_date, horizon_days"
        )

    # Try to load cached validation prices first
    prices_file = run_dir / "portfolio" / "validation_prices.json"

    if prices_file.exists():
        # Load prices from saved artifact (OUT-OF-SAMPLE data)
        with open(prices_file) as f:
            prices_dict = json.load(f)
        btc_prices = pd.DataFrame(prices_dict)
        # Convert timestamp strings back to datetime
        if "timestamp" in btc_prices.columns:
            btc_prices["timestamp"] = pd.to_datetime(btc_prices["timestamp"])
    else:
        # Fallback: fetch from data source (original behavior)
        from btc_mc.portfolio.forward_validator import load_validation_prices

        # Build minimal validation config for price loading
        validation_config = {
            "date_range": {"start_date": start_date, "end_date": end_date},
            "data_source": val_settings.get("data_source", "binance"),
            "price_field": price_field,
            "interval": val_settings.get("interval", "1d"),
            "time_anchor": val_settings.get("time_anchor", "close"),
        }

        btc_prices = load_validation_prices(validation_config, start_date, end_date)

    # Import compute_realized_returns here
    from btc_mc.portfolio.forward_validator import compute_realized_returns

    # Compute returns for each strategy
    returns_dict = {}
    strategies = validation_data.get("strategies", {})

    for strategy_name, strategy_data in strategies.items():
        weights = strategy_data.get("weights", {})
        if not weights:
            continue

        # Compute realized returns
        portfolio_returns, _, _ = compute_realized_returns(
            weights, btc_prices, cash_return, horizon_days, price_field
        )

        # Store as numpy array
        returns_dict[strategy_name] = portfolio_returns.values

    return returns_dict


def load_portfolio_weights(
    run_id: str,
    strategy: str = "min_cvar",
    base_dir: str = "artifacts/runs",
) -> Dict[str, float]:
    """Load portfolio weights from optimization artifacts.

    Args:
        run_id: Portfolio run identifier (e.g., "20240101_120000")
        strategy: Strategy name ("min_cvar", "target_return", or "max_return")
        base_dir: Base artifacts directory path (default: "artifacts/runs")

    Returns:
        Dictionary mapping asset names to weights (e.g., {"BTC": 0.6, "cash": 0.4})

    Raises:
        FileNotFoundError: If weights file not found
        ValueError: If weights file is malformed or missing required fields

    Example:
        >>> weights = load_portfolio_weights("20240101_120000", "min_cvar")
        >>> print(weights)
        {'BTC': 0.6, 'cash': 0.4}
    """
    base_path = Path(base_dir)
    run_dir = base_path / run_id

    if not run_dir.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: Run directory '{run_id}' not found\n"
            f"  Expected: Valid run directory {run_dir}\n"
            f"  Fix: Check run_id or run 'btc-mc portfolio analyze' first"
        )

    # Load weights from portfolio/optimization subdirectory
    weights_file = run_dir / "portfolio" / "optimization" / f"optimal_weights_{strategy}.json"
    if not weights_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: Portfolio weights not found for run '{run_id}', strategy '{strategy}'\n"
            f"  Expected file: {weights_file}\n"
            f"  Fix: Run 'btc-mc portfolio analyze {run_id}' first to generate optimization artifacts"
        )

    try:
        with open(weights_file) as f:
            weights_data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"[ERROR] Artifact Loader: Weights file is malformed for run '{run_id}', strategy '{strategy}'\n"
            f"  Error: {e}\n"
            f"  Fix: Re-run 'btc-mc portfolio analyze {run_id}' to regenerate optimization artifacts"
        ) from e

    # Validate required fields
    if "weights" not in weights_data:
        raise ValueError(
            f"[ERROR] Artifact Loader: Weights file missing 'weights' field for run '{run_id}', strategy '{strategy}'\n"
            f"  Expected: JSON with 'weights' dictionary\n"
            f"  Fix: Re-run 'btc-mc portfolio analyze {run_id}' to regenerate optimization artifacts"
        )

    weights = weights_data["weights"]

    # Validate weights sum to 1.0
    total_weight = sum(weights.values())
    if not np.isclose(total_weight, 1.0, atol=1e-6):
        raise ValueError(
            f"[ERROR] Artifact Loader: Weights do not sum to 1.0 for run '{run_id}', strategy '{strategy}'\n"
            f"  Expected: Sum of weights = 1.0\n"
            f"  Actual: Sum of weights = {total_weight}\n"
            f"  Fix: Re-run 'btc-mc portfolio analyze {run_id}' to regenerate optimization artifacts"
        )

    return weights


def load_predicted_metrics(
    run_id: str,
    strategy: str = "min_cvar",
    base_dir: str = "artifacts/runs",
) -> dict:
    """Load predicted risk metrics from optimization artifacts.

    Args:
        run_id: Portfolio run identifier (e.g., "20240101_120000")
        strategy: Strategy name ("min_cvar", "target_return", or "max_return")
        base_dir: Base artifacts directory path (default: "artifacts/runs")

    Returns:
        Dictionary containing predicted portfolio metrics including:
        - expected_return: Predicted annualized return
        - volatility: Predicted volatility
        - sharpe_ratio: Predicted Sharpe ratio
        - var_XX: Predicted VaR at confidence level XX (e.g., var_95)
        - cvar_XX: Predicted CVaR at confidence level XX (e.g., cvar_95)

    Raises:
        FileNotFoundError: If risk metrics file not found
        ValueError: If risk metrics file is malformed or missing required fields

    Example:
        >>> metrics = load_predicted_metrics("20240101_120000", "min_cvar")
        >>> print(metrics["expected_return"], metrics["var_95"])
        0.0234 -0.0823
    """
    base_path = Path(base_dir)
    run_dir = base_path / run_id

    if not run_dir.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: Run directory '{run_id}' not found\n"
            f"  Expected: Valid run directory {run_dir}\n"
            f"  Fix: Check run_id or run 'btc-mc portfolio analyze' first"
        )

    # Load risk metrics from portfolio/optimization subdirectory
    metrics_file = run_dir / "portfolio" / "optimization" / f"risk_metrics_{strategy}.json"
    if not metrics_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: Risk metrics not found for run '{run_id}', strategy '{strategy}'\n"
            f"  Expected file: {metrics_file}\n"
            f"  Fix: Run 'btc-mc portfolio analyze {run_id}' first to generate optimization artifacts"
        )

    try:
        with open(metrics_file) as f:
            metrics_data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"[ERROR] Artifact Loader: Risk metrics file is malformed for run '{run_id}', strategy '{strategy}'\n"
            f"  Error: {e}\n"
            f"  Fix: Re-run 'btc-mc portfolio analyze {run_id}' to regenerate optimization artifacts"
        ) from e

    # Validate required fields in optimal_portfolio section
    if "optimal_portfolio" not in metrics_data:
        raise ValueError(
            f"[ERROR] Artifact Loader: Risk metrics file missing 'optimal_portfolio' section\n"
            f"  Expected: JSON with 'optimal_portfolio' dictionary\n"
            f"  Fix: Re-run 'btc-mc portfolio analyze {run_id}' to regenerate optimization artifacts"
        )

    optimal_portfolio = metrics_data["optimal_portfolio"]

    # Validate presence of at least basic risk metrics
    required_keys = ["expected_return", "volatility"]
    for key in required_keys:
        if key not in optimal_portfolio:
            raise ValueError(
                f"[ERROR] Artifact Loader: Risk metrics missing required key '{key}'\n"
                f"  Expected: Keys {required_keys} in optimal_portfolio\n"
                f"  Fix: Re-run 'btc-mc portfolio analyze {run_id}' to regenerate optimization artifacts"
            )

    return optimal_portfolio


def load_backtest_prices(
    run_id: str,
    asset_symbols: list[str],
    base_dir: str = "artifacts/runs",
) -> Dict[str, pd.Series]:
    """Load price data for backtesting from validation configuration.

    Uses the validation date range from config to fetch price data for backtesting.
    Reuses validation price loading logic to ensure consistency.

    Args:
        run_id: Portfolio run identifier (e.g., "20240101_120000")
        asset_symbols: List of asset symbols to load prices for (e.g., ["BTC", "ETH"])
        base_dir: Base artifacts directory path (default: "artifacts/runs")

    Returns:
        Dictionary mapping asset symbols to price Series (e.g., {"BTC": pd.Series, "ETH": pd.Series})

    Raises:
        FileNotFoundError: If run directory or meta.json not found
        ValueError: If configuration is missing validation settings

    Example:
        >>> prices = load_backtest_prices("20240101_120000", ["BTC"])
        >>> print(prices["BTC"].head())
        2024-01-01    50000.0
        2024-01-02    50100.0
        ...
    """
    base_path = Path(base_dir)
    run_dir = base_path / run_id

    if not run_dir.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: Run directory '{run_id}' not found\n"
            f"  Expected: Valid run directory {run_dir}\n"
            f"  Fix: Check run_id"
        )

    # Load meta.json to get validation configuration
    meta_file = run_dir / "meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(
            f"[ERROR] Artifact Loader: meta.json not found for run '{run_id}'\n"
            f"  Expected file: {meta_file}\n"
            f"  Fix: Run directory may be corrupted"
        )

    with open(meta_file) as f:
        meta = json.load(f)

    # Extract validation config
    if "config" not in meta or "validation" not in meta["config"]:
        raise ValueError(
            f"[ERROR] Artifact Loader: meta.json missing validation configuration\n"
            f"  Expected: meta.config.validation section\n"
            f"  Fix: Ensure config.yaml has validation section"
        )

    validation_config = meta["config"]["validation"]
    date_range = validation_config.get("date_range", {})

    if "start_date" not in date_range or "end_date" not in date_range:
        raise ValueError(
            f"[ERROR] Artifact Loader: Validation config missing date_range\n"
            f"  Expected: validation.date_range.start_date and end_date\n"
            f"  Fix: Ensure config.yaml has proper validation date_range"
        )

    start_date = date_range["start_date"]
    end_date = date_range["end_date"]

    # Import price loading function from forward_validator
    from btc_mc.portfolio.forward_validator import load_validation_prices

    # For now, we only support single-asset (BTC) portfolios
    # In the future, this will fetch multiple asset prices
    if len(asset_symbols) > 1:
        raise NotImplementedError(
            f"[ERROR] Multi-asset backtesting not yet implemented\n"
            f"  Requested assets: {asset_symbols}\n"
            f"  Current support: Single asset (BTC) only"
        )

    # Load prices for the single asset (currently BTC)
    asset_name = asset_symbols[0]
    prices_df = load_validation_prices(validation_config, start_date, end_date)

    # Extract price series for the asset
    # load_validation_prices returns DataFrame with 'timestamp' and price columns
    price_field = validation_config.get("price_field", "close")

    if price_field not in prices_df.columns:
        raise ValueError(
            f"[ERROR] Price field '{price_field}' not found in price data\n"
            f"  Available columns: {list(prices_df.columns)}\n"
            f"  Fix: Check validation.price_field in config.yaml"
        )

    # Set timestamp as index for the price series
    prices_df = prices_df.set_index("timestamp")

    # Return dict mapping asset name to price series (with datetime index)
    return {asset_name: prices_df[price_field]}
