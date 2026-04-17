"""Compute portfolio risk metrics (VaR, CVaR).

This module provides functionality to compute Value-at-Risk (VaR) and
Conditional Value-at-Risk (CVaR) from scenario returns at multiple
confidence levels, using returns convention (negative values = losses).
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class RiskMetrics:
    """Portfolio risk metrics at various confidence levels.

    Attributes:
        var: VaR values keyed by confidence level (e.g., {0.95: -0.05})
        cvar: CVaR values keyed by confidence level
        expected_return: Mean return
        volatility: Standard deviation of returns
    """

    var: Dict[float, float]
    cvar: Dict[float, float]
    expected_return: float
    volatility: float


def compute_var(returns: np.ndarray, alpha: float) -> float:
    """Compute Value-at-Risk at confidence level alpha.

    VaR is the α-quantile of the return distribution. A negative VaR
    indicates potential loss at the given confidence level.

    Args:
        returns: Array of returns (negative = loss)
        alpha: Confidence level (e.g., 0.95 for 95% confidence)

    Returns:
        VaR value (negative indicates loss)

    Raises:
        ValueError: If inputs are invalid

    Example:
        >>> returns = np.array([0.05, 0.02, -0.01, -0.03, -0.05])
        >>> var_95 = compute_var(returns, 0.95)
        >>> # var_95 ≈ -0.05 (95% confidence: loss won't exceed 5%)
    """
    if returns.size == 0:
        raise ValueError(
            "[ERROR] VaR Computation: returns array is empty\n"
            "  Expected: Non-empty array of returns\n"
            "  Fix: Derive returns from price paths first"
        )

    if not 0 < alpha < 1:
        raise ValueError(
            f"[ERROR] VaR Computation: alpha must be in range (0, 1)\n"
            f"  Got: {alpha}\n"
            f"  Fix: Use confidence level between 0 and 1 (e.g., 0.95 for 95%)"
        )

    # VaR at confidence alpha is the (1-alpha) quantile
    # For alpha=0.95, we want the 5th percentile (worst 5% threshold)
    var = float(np.quantile(returns, 1 - alpha))

    return var


def compute_cvar(returns: np.ndarray, alpha: float) -> float:
    """Compute Conditional Value-at-Risk at confidence level alpha.

    CVaR is the expected return in the worst (1-alpha)% scenarios.
    Also known as Expected Shortfall (ES). CVaR <= VaR always.

    Args:
        returns: Array of returns (negative = loss)
        alpha: Confidence level (e.g., 0.95 for 95% confidence)

    Returns:
        CVaR value (negative indicates expected loss in tail)

    Raises:
        ValueError: If inputs are invalid

    Example:
        >>> returns = np.array([0.05, 0.02, -0.01, -0.03, -0.05])
        >>> cvar_95 = compute_cvar(returns, 0.95)
        >>> # cvar_95 ≈ -0.04 (expected loss in worst 5% scenarios)
    """
    if returns.size == 0:
        raise ValueError(
            "[ERROR] CVaR Computation: returns array is empty\n"
            "  Expected: Non-empty array of returns\n"
            "  Fix: Derive returns from price paths first"
        )

    if not 0 < alpha < 1:
        raise ValueError(
            f"[ERROR] CVaR Computation: alpha must be in range (0, 1)\n"
            f"  Got: {alpha}\n"
            f"  Fix: Use confidence level between 0 and 1 (e.g., 0.95 for 95%)"
        )

    # Compute VaR first
    var = compute_var(returns, alpha)

    # CVaR is the mean of returns <= VaR (tail expectation)
    tail_returns = returns[returns <= var]

    if tail_returns.size == 0:
        # Edge case: all returns > VaR (shouldn't happen with continuous distribution)
        cvar = var
    else:
        cvar = float(tail_returns.mean())

    return cvar


def compute_metrics(
    returns: np.ndarray,
    confidence_levels: List[float],
) -> RiskMetrics:
    """Compute comprehensive risk metrics.

    Calculates VaR and CVaR at multiple confidence levels, plus
    expected return and volatility.

    Args:
        returns: Array of returns
        confidence_levels: List of confidence levels for VaR/CVaR

    Returns:
        RiskMetrics containing VaR, CVaR, and summary statistics

    Raises:
        ValueError: If inputs are invalid
    """
    if returns.size == 0:
        raise ValueError(
            "[ERROR] Risk Metrics: returns array is empty\n"
            "  Expected: Non-empty array of returns\n"
            "  Fix: Derive returns from price paths first"
        )

    if not confidence_levels:
        raise ValueError(
            "[ERROR] Risk Metrics: confidence_levels list is empty\n"
            "  Expected: List of confidence levels (e.g., [0.90, 0.95, 0.99])\n"
            "  Fix: Set confidence_levels in portfolio config"
        )

    # Compute VaR and CVaR at each confidence level
    var_dict = {}
    cvar_dict = {}

    for alpha in confidence_levels:
        var_dict[alpha] = compute_var(returns, alpha)
        cvar_dict[alpha] = compute_cvar(returns, alpha)

    # Compute summary statistics
    expected_return = float(returns.mean())
    volatility = float(returns.std())

    return RiskMetrics(
        var=var_dict,
        cvar=cvar_dict,
        expected_return=expected_return,
        volatility=volatility,
    )
