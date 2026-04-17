"""Utility functions for BTC Monte Carlo simulator."""

import logging
import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


def setup_logging(verbose: bool = False):
    """
    Configure logging for the application.

    Args:
        verbose: If True, set to DEBUG level, else INFO
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )


def parse_date(date_str: str, tz_str: str = "UTC") -> datetime:
    """
    Parse ISO date string.

    Args:
        date_str: ISO format date string (YYYY-MM-DD)
        tz_str: Timezone string (default: UTC)

    Returns:
        Datetime object

    Raises:
        ValueError: If date format is invalid
    """
    try:
        return datetime.fromisoformat(date_str)
    except ValueError as e:
        raise ValueError(
            f"[ERROR] Utils: Invalid date format '{date_str}'\n"
            f"  Expected: ISO format (YYYY-MM-DD)\n"
            f"  Fix: Use format like '2023-01-01'"
        ) from e


def parse_interval_to_hours(interval: str) -> float:
    """
    Parse interval string to hours.

    Args:
        interval: Interval string (e.g., '1m', '5m', '1h', '4h', '1d', '1w')

    Returns:
        Number of hours in the interval

    Raises:
        ValueError: If interval format is invalid

    Examples:
        >>> parse_interval_to_hours('1m')
        0.016666666666666666
        >>> parse_interval_to_hours('1h')
        1.0
        >>> parse_interval_to_hours('1d')
        24.0
    """
    import re

    match = re.match(r"^(\d+)([mhdw])$", interval.lower())
    if not match:
        raise ValueError(
            f"[ERROR] Invalid interval format: '{interval}'\n"
            f"  Expected: Number + unit (m/h/d/w)\n"
            f"  Examples: '1m', '5m', '1h', '4h', '1d', '1w'"
        )

    value = int(match.group(1))
    unit = match.group(2)

    # Convert to hours
    conversions = {
        "m": value / 60.0,  # minutes to hours
        "h": float(value),  # hours
        "d": value * 24.0,  # days to hours
        "w": value * 24.0 * 7,  # weeks to hours
    }

    return conversions[unit]


def compute_interval_scaling_factor(from_interval: str, to_interval: str) -> float:
    """
    Compute time scaling factor between two intervals.

    For GARCH volatility scaling, use sqrt(time) rule:
    σ_new = σ_old * sqrt(Δt_new / Δt_old)

    Args:
        from_interval: Source interval (e.g., '1h' - training interval)
        to_interval: Target interval (e.g., '1d' - simulation interval)

    Returns:
        Scaling factor (sqrt ratio)

    Examples:
        >>> compute_interval_scaling_factor('1h', '1d')
        4.898979485566356  # sqrt(24)
        >>> compute_interval_scaling_factor('1d', '1h')
        0.20412414523193154  # 1/sqrt(24)
    """
    from_hours = parse_interval_to_hours(from_interval)
    to_hours = parse_interval_to_hours(to_interval)

    # sqrt(time) scaling for volatility
    import math

    scaling_factor = math.sqrt(to_hours / from_hours)

    return scaling_factor


def clean_numerical_noise(
    data: Any,
    threshold: float = 1e-6,
    convert_nan_inf: bool = True,
) -> Any:
    """
    Recursively clean numerical noise from ALL floats in data structures.

    Converts ALL floating-point values with |value| < threshold to 0.0.
    Converts NaN/Inf to None for JSON compatibility.

    This function should be applied before JSON serialization and display output
    to ensure artifacts and console show clean, human-readable values. It does NOT
    affect internal calculations - apply only at output boundaries.

    Args:
        data: Data to clean (dict, list, DataFrame, scalar, etc.)
        threshold: Values with |value| < threshold become 0.0 (default: 1e-6 = 6 decimals)
        convert_nan_inf: If True, convert NaN/Inf to None (for JSON null, default: True)

    Returns:
        Cleaned data with same structure as input

    Note:
        - Applies to ALL floats, no selective filtering
        - NaN/Inf always converted to None when convert_nan_inf=True
        - Use before JSON save AND display output for consistency

    Examples:
        >>> clean_numerical_noise(1e-16)
        0.0
        >>> clean_numerical_noise(1e-5)
        1e-05
        >>> clean_numerical_noise({"vol": 1.46e-16, "ret": 0.05})
        {'vol': 0.0, 'ret': 0.05}
        >>> clean_numerical_noise(float('nan'))
        None
    """
    # Handle booleans first (before int check, since bool is subclass of int)
    if isinstance(data, bool):
        return data

    # Handle NaN and Inf
    if isinstance(data, (float, np.floating)):
        if convert_nan_inf and (math.isnan(data) or math.isinf(data)):
            return None
        # Apply threshold to clean noise
        if abs(data) < threshold:
            return 0.0
        return float(data)  # Ensure Python float, not numpy.float64

    # Handle integers (pass through)
    if isinstance(data, (int, np.integer)):
        return int(data)

    # Handle dictionaries recursively
    if isinstance(data, dict):
        return {k: clean_numerical_noise(v, threshold, convert_nan_inf) for k, v in data.items()}

    # Handle lists recursively
    if isinstance(data, (list, tuple)):
        cleaned_list = [clean_numerical_noise(item, threshold, convert_nan_inf) for item in data]
        return cleaned_list if isinstance(data, list) else tuple(cleaned_list)

    # Handle DataFrames
    if isinstance(data, pd.DataFrame):
        # Apply cleaning to each value in DataFrame
        return data.map(lambda x: clean_numerical_noise(x, threshold, convert_nan_inf))

    # Handle Series
    if isinstance(data, pd.Series):
        return data.map(lambda x: clean_numerical_noise(x, threshold, convert_nan_inf))

    # Pass through other types (str, bool, None, etc.)
    return data
