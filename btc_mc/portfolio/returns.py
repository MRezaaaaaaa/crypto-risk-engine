"""Convert Monte Carlo price paths to scenario returns.

This module provides functionality to derive scenario returns from
price paths, supporting multiple return calculation methods (horizon,
daily, final) and both log and simple return types.
"""

from dataclasses import dataclass
from typing import List, Literal

import numpy as np
import pandas as pd


@dataclass
class ScenarioReturns:
    """Return scenarios for portfolio assets.

    Attributes:
        asset_names: List of asset identifiers (e.g., ["BTC", "CASH"])
        scenarios: Array of return scenarios (num_scenarios x num_assets)
        probabilities: Scenario probabilities (num_scenarios,)
    """

    asset_names: List[str]
    scenarios: np.ndarray
    probabilities: np.ndarray


def derive_returns(
    price_paths: pd.DataFrame,
    method: Literal["horizon", "daily", "final"] = "horizon",
    return_type: Literal["log", "simple"] = "log",
) -> np.ndarray:
    """Derive scenario returns from price paths.

    Args:
        price_paths: DataFrame of price paths (num_paths x forecast_days)
                    Rows = simulation paths, Columns = forecast dates
        method: Return calculation method
                - "horizon": Single return from first to last price
                - "daily": Returns for each day (not yet implemented)
                - "final": Final day return only (not yet implemented)
        return_type: Log or simple returns

    Returns:
        Array of returns (num_paths,) for horizon method

    Raises:
        ValueError: If price_paths is empty or contains invalid values
        NotImplementedError: For daily/final methods (future implementation)
    """
    if price_paths.empty:
        raise ValueError(
            "[ERROR] Return Derivation: price_paths DataFrame is empty\n"
            "  Expected: Non-empty DataFrame with shape (num_paths, forecast_days)\n"
            "  Fix: Ensure MC simulation generated valid price paths"
        )

    if method == "horizon":
        # Extract initial and final prices from each path
        # price_paths shape: (num_paths, forecast_days)
        # Columns are dates, so .iloc[:, 0] = first day, .iloc[:, -1] = last day
        initial_prices = price_paths.iloc[:, 0].values
        final_prices = price_paths.iloc[:, -1].values

        # Validate prices are positive
        if np.any(initial_prices <= 0) or np.any(final_prices <= 0):
            raise ValueError(
                "[ERROR] Return Derivation: Found non-positive prices in MC paths\n"
                "  Expected: All prices > 0 for return calculation\n"
                "  Fix: Check MC simulation for negative or zero prices"
            )

        # Calculate returns
        if return_type == "log":
            returns = np.log(final_prices / initial_prices)
        elif return_type == "simple":
            returns = (final_prices - initial_prices) / initial_prices
        else:
            raise ValueError(f"Invalid return_type: {return_type}")

        # Validate returns are finite
        if not np.all(np.isfinite(returns)):
            raise ValueError(
                "[ERROR] Return Derivation: Calculated returns contain NaN or Inf\n"
                "  Expected: All returns finite\n"
                "  Fix: Check for division by zero or log of negative numbers"
            )

        return returns

    elif method in ["daily", "final"]:
        raise NotImplementedError(
            f"[ERROR] Return Derivation: Method '{method}' not yet implemented\n"
            f"  Available: 'horizon' (full forecast period return)\n"
            f"  Future: 'daily', 'final' methods"
        )
    else:
        raise ValueError(
            f"[ERROR] Return Derivation: Invalid method '{method}'\n"
            f"  Valid options: 'horizon', 'daily', 'final'"
        )


def add_cash_asset(
    btc_returns: np.ndarray,
    risk_free_rate: float,
    forecast_days: int,
) -> tuple[np.ndarray, List[str]]:
    """Add synthetic cash asset to scenario returns.

    Creates a cash asset with constant return based on the risk-free rate
    and forecast horizon. Cash return is deterministic (same for all scenarios).

    Args:
        btc_returns: BTC return scenarios (num_paths,)
        risk_free_rate: Annual risk-free rate (e.g., 0.04 for 4%)
        forecast_days: Forecast horizon in days

    Returns:
        Tuple of (scenarios array (num_paths, 2), asset names ["BTC", "CASH"])

    Raises:
        ValueError: If inputs are invalid
    """
    if btc_returns.size == 0:
        raise ValueError(
            "[ERROR] Add Cash Asset: btc_returns array is empty\n"
            "  Expected: Non-empty array of BTC returns\n"
            "  Fix: Derive BTC returns first using derive_returns()"
        )

    if risk_free_rate < 0:
        raise ValueError(
            f"[ERROR] Add Cash Asset: risk_free_rate must be non-negative\n"
            f"  Got: {risk_free_rate}\n"
            f"  Fix: Set risk_free_rate >= 0 in portfolio config"
        )

    if forecast_days <= 0:
        raise ValueError(
            f"[ERROR] Add Cash Asset: forecast_days must be positive\n"
            f"  Got: {forecast_days}\n"
            f"  Fix: Check forecast_days in MC configuration"
        )

    # Calculate cash return for the forecast horizon
    # Assumes simple interest: cash_return = risk_free_rate * (days / 365)
    cash_return = risk_free_rate * forecast_days / 365.0

    # Create cash scenarios (constant across all paths)
    num_paths = btc_returns.shape[0]
    cash_scenarios = np.full((num_paths,), cash_return)

    # Stack BTC and CASH returns column-wise
    # Shape: (num_paths, 2) where column 0 = BTC, column 1 = CASH
    scenarios = np.column_stack([btc_returns, cash_scenarios])

    asset_names = ["BTC", "CASH"]

    return scenarios, asset_names


def create_scenario_returns(
    scenarios: np.ndarray,
    asset_names: List[str],
) -> ScenarioReturns:
    """Create ScenarioReturns object with uniform probabilities.

    Args:
        scenarios: Return scenarios array (num_scenarios x num_assets)
        asset_names: List of asset names

    Returns:
        ScenarioReturns with uniform scenario probabilities

    Raises:
        ValueError: If inputs are invalid or inconsistent
    """
    if scenarios.size == 0:
        raise ValueError(
            "[ERROR] Create Scenario Returns: scenarios array is empty\n"
            "  Expected: Non-empty array (num_scenarios x num_assets)\n"
            "  Fix: Ensure returns were derived successfully"
        )

    if scenarios.ndim != 2:
        raise ValueError(
            f"[ERROR] Create Scenario Returns: scenarios must be 2D array\n"
            f"  Expected shape: (num_scenarios, num_assets)\n"
            f"  Got shape: {scenarios.shape}\n"
            f"  Fix: Use add_cash_asset() to create multi-asset scenarios"
        )

    num_scenarios, num_assets = scenarios.shape

    if len(asset_names) != num_assets:
        raise ValueError(
            f"[ERROR] Create Scenario Returns: asset_names length mismatch\n"
            f"  Expected: {num_assets} asset names (matching scenarios columns)\n"
            f"  Got: {len(asset_names)} names\n"
            f"  Fix: Ensure asset_names matches number of scenario columns"
        )

    # Create uniform probabilities (equal-weighted scenarios)
    probabilities = np.ones(num_scenarios) / num_scenarios

    return ScenarioReturns(
        asset_names=asset_names,
        scenarios=scenarios,
        probabilities=probabilities,
    )
