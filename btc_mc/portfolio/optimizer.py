"""CVaR-based portfolio optimization using CVXPY.

This module implements three portfolio optimization strategies using
Conditional Value-at-Risk (CVaR) via CVXPY and Rockafellar-Uryasev
formulation: Min-CVaR, Target-Return, and Max-Return.

Sign Convention
---------------
This module uses two sign conventions for risk metrics with enforced invariants:

**INVARIANT 1**: `cvar_loss >= 0` (always non-negative)
**INVARIANT 2**: `cvar_return = -cvar_loss` (exact relationship)

1. **Loss Convention (L)**: Standard CVaR / Expected Shortfall
   - Always non-negative: `cvar_loss >= 0`
   - Measures downside risk only
   - Zero for safe portfolios (no losses even in tail)
   - Positive for risky portfolios (expected loss in tail)
   - Example: `cvar_loss = 0.0` means no losses in worst scenarios
   - Example: `cvar_loss = 0.15` means 15% expected loss in worst scenarios

2. **Return Convention (R)**: Negative of loss convention
   - Always non-positive: `cvar_return <= 0`
   - Zero for safe portfolios
   - Negative for risky portfolios (magnitude = expected loss)
   - Example: `cvar_return = -0.0` means no risk
   - Example: `cvar_return = -0.15` means 15% downside risk

**Relationship**: `cvar_return = -cvar_loss` (always)

All outputs include BOTH conventions for clarity:
- `cvar_loss`: Standard CVaR (>= 0)
- `cvar_return`: Negative of CVaR (<= 0)
"""

from dataclasses import dataclass
from typing import Dict

import cvxpy as cp
import numpy as np


@dataclass
class OptimizationResult:
    """Portfolio optimization result.

    Attributes:
        weights: Optimal portfolio weights (num_assets,)
        cvar_loss: Standard CVaR (Expected Shortfall), always >= 0
        cvar_return: Negative of CVaR, always <= 0
        expected_return: Expected return of optimal portfolio
        status: Solver status (optimal, infeasible, etc.)
        objective_value: Optimization objective value

    Invariants:
        - cvar_loss >= 0 (always non-negative)
        - cvar_return = -cvar_loss (exact relationship)
        - cvar_return <= 0 (always non-positive)

    Note:
        For backward compatibility, accessing .cvar returns cvar_return
    """

    weights: np.ndarray
    cvar_loss: float
    cvar_return: float
    expected_return: float
    status: str
    objective_value: float

    @property
    def cvar(self) -> float:
        """Backward compatibility: return CVaR in return convention."""
        return self.cvar_return


def optimize_min_cvar(
    scenarios: np.ndarray,
    probabilities: np.ndarray,
    alpha: float,
    bounds: Dict[str, float],
) -> OptimizationResult:
    """Minimize CVaR (risk-minimizing portfolio).

    Uses Rockafellar-Uryasev formulation for CVaR optimization.

    Formulation:
        minimize: α + (1/(1-β)) * Σ(p_s * u_s)
        subject to:
            u_s >= -R_s^T w - α  ∀s
            u_s >= 0              ∀s
            Σw = 1
            w_min <= w <= w_max

    Args:
        scenarios: Return scenarios (num_scenarios x num_assets)
        probabilities: Scenario probabilities (num_scenarios,)
        alpha: CVaR confidence level (e.g., 0.95)
        bounds: Weight bounds dict with 'min' and 'max' keys

    Returns:
        OptimizationResult with optimal weights and metrics

    Raises:
        ValueError: If optimization fails or inputs are invalid
    """
    if scenarios.size == 0:
        raise ValueError("[ERROR] Optimizer: scenarios array is empty")

    if not 0 < alpha < 1:
        raise ValueError(f"[ERROR] Optimizer: alpha must be in (0, 1), got {alpha}")

    num_scenarios, num_assets = scenarios.shape

    # Variables
    w = cp.Variable(num_assets, name="weights")
    alpha_var = cp.Variable(name="alpha_var")  # VaR estimate
    u = cp.Variable(num_scenarios, name="exceedances")  # Tail exceedances

    # Objective: CVaR = α + (1/(1-β)) * E[u]
    cvar = alpha_var + (1 / (1 - alpha)) * (probabilities @ u)
    objective = cp.Minimize(cvar)

    # Constraints
    constraints = [
        # Rockafellar-Uryasev: u_s >= -R_s^T w - α
        u >= -scenarios @ w - alpha_var,
        # Non-negative exceedances
        u >= 0,
        # Fully invested
        cp.sum(w) == 1,
        # Weight bounds
        w >= bounds["min"],
        w <= bounds["max"],
    ]

    # Solve
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False)
    except Exception as e:
        raise ValueError(f"[ERROR] Min-CVaR Optimization failed: {e}") from e

    # Check solver status
    if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        raise ValueError(
            f"[ERROR] Min-CVaR Optimization: Solver status '{problem.status}'\n"
            f"  Possible causes: Infeasible constraints, numerical issues\n"
            f"  Fix: Check bounds constraints or data quality"
        )

    # Extract results
    weights_opt = w.value
    # R-U formulation can give negative values for very safe portfolios
    # Standard CVaR (Expected Shortfall) is always non-negative
    cvar_ru = float(cvar.value)
    cvar_loss = max(0.0, cvar_ru)  # Enforce cvar_loss >= 0
    cvar_return = -cvar_loss  # Ensure exact relationship: cvar_return = -cvar_loss
    expected_return_opt = float(probabilities @ (scenarios @ weights_opt))

    return OptimizationResult(
        weights=weights_opt,
        cvar_loss=cvar_loss,
        cvar_return=cvar_return,
        expected_return=expected_return_opt,
        status=problem.status,
        objective_value=float(problem.value),
    )


def optimize_target_return(
    scenarios: np.ndarray,
    probabilities: np.ndarray,
    alpha: float,
    bounds: Dict[str, float],
    target_return: float,
) -> OptimizationResult:
    """Minimize CVaR subject to target return constraint.

    Formulation: Same as Min-CVaR plus additional constraint:
        E[R^T w] >= target_return

    Args:
        scenarios: Return scenarios (num_scenarios x num_assets)
        probabilities: Scenario probabilities (num_scenarios,)
        alpha: CVaR confidence level
        bounds: Weight bounds dict
        target_return: Minimum required expected return

    Returns:
        OptimizationResult with optimal weights and metrics

    Raises:
        ValueError: If optimization fails or infeasible
    """
    if scenarios.size == 0:
        raise ValueError("[ERROR] Optimizer: scenarios array is empty")

    if not 0 < alpha < 1:
        raise ValueError(f"[ERROR] Optimizer: alpha must be in (0, 1), got {alpha}")

    num_scenarios, num_assets = scenarios.shape

    # Variables
    w = cp.Variable(num_assets, name="weights")
    alpha_var = cp.Variable(name="alpha_var")
    u = cp.Variable(num_scenarios, name="exceedances")

    # Objective: Minimize CVaR
    cvar = alpha_var + (1 / (1 - alpha)) * (probabilities @ u)
    objective = cp.Minimize(cvar)

    # Expected return
    expected_return = probabilities @ (scenarios @ w)

    # Constraints (same as Min-CVaR + return constraint)
    constraints = [
        u >= -scenarios @ w - alpha_var,
        u >= 0,
        cp.sum(w) == 1,
        w >= bounds["min"],
        w <= bounds["max"],
        # Additional constraint: expected return >= target
        expected_return >= target_return,
    ]

    # Solve
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False)
    except Exception as e:
        raise ValueError(f"[ERROR] Target-Return Optimization failed: {e}") from e

    # Check solver status
    if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        if problem.status == cp.INFEASIBLE:
            raise ValueError(
                f"[ERROR] Target-Return Optimization: Problem is INFEASIBLE\n"
                f"  Target return {target_return:.4f} may be too high\n"
                f"  Fix: Lower target_return or relax constraints"
            )
        raise ValueError(
            f"[ERROR] Target-Return Optimization: Solver status '{problem.status}'\n"
            f"  Fix: Check constraints or data quality"
        )

    # Extract results
    weights_opt = w.value
    # R-U formulation can give negative values for very safe portfolios
    # Standard CVaR (Expected Shortfall) is always non-negative
    cvar_ru = float(cvar.value)
    cvar_loss = max(0.0, cvar_ru)  # Enforce cvar_loss >= 0
    cvar_return = -cvar_loss  # Ensure exact relationship: cvar_return = -cvar_loss
    expected_return_opt = float(probabilities @ (scenarios @ weights_opt))

    return OptimizationResult(
        weights=weights_opt,
        cvar_loss=cvar_loss,
        cvar_return=cvar_return,
        expected_return=expected_return_opt,
        status=problem.status,
        objective_value=float(problem.value),
    )


def optimize_max_return(
    scenarios: np.ndarray,
    probabilities: np.ndarray,
    alpha: float,
    bounds: Dict[str, float],
    cvar_limit: float,
) -> OptimizationResult:
    """Maximize expected return subject to CVaR limit.

    Formulation:
        maximize: E[R^T w]
        subject to:
            CVaR(w) <= cvar_limit
            (plus standard constraints)

    Args:
        scenarios: Return scenarios (num_scenarios x num_assets)
        probabilities: Scenario probabilities (num_scenarios,)
        alpha: CVaR confidence level
        bounds: Weight bounds dict
        cvar_limit: Maximum allowed CVaR (negative = loss limit)

    Returns:
        OptimizationResult with optimal weights and metrics

    Raises:
        ValueError: If optimization fails or infeasible
    """
    if scenarios.size == 0:
        raise ValueError("[ERROR] Optimizer: scenarios array is empty")

    if not 0 < alpha < 1:
        raise ValueError(f"[ERROR] Optimizer: alpha must be in (0, 1), got {alpha}")

    num_scenarios, num_assets = scenarios.shape

    # Variables
    w = cp.Variable(num_assets, name="weights")
    alpha_var = cp.Variable(name="alpha_var")
    u = cp.Variable(num_scenarios, name="exceedances")

    # Objective: Maximize expected return = Minimize negative expected return
    expected_return = probabilities @ (scenarios @ w)
    objective = cp.Minimize(-expected_return)

    # CVaR expression (computes CVaR as a loss: positive = bad)
    cvar_loss = alpha_var + (1 / (1 - alpha)) * (probabilities @ u)

    # Constraints (same as Min-CVaR + CVaR limit)
    # Note: cvar_limit is in returns convention (negative = loss)
    # so we convert to loss convention: -cvar_limit
    constraints = [
        u >= -scenarios @ w - alpha_var,
        u >= 0,
        cp.sum(w) == 1,
        w >= bounds["min"],
        w <= bounds["max"],
        # Additional constraint: CVaR (as loss) <= -cvar_limit
        cvar_loss <= -cvar_limit,
    ]

    # Solve
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL, verbose=False)
    except Exception as e:
        raise ValueError(f"[ERROR] Max-Return Optimization failed: {e}") from e

    # Check solver status
    if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        if problem.status == cp.INFEASIBLE:
            raise ValueError(
                f"[ERROR] Max-Return Optimization: Problem is INFEASIBLE\n"
                f"  CVaR limit {cvar_limit:.4f} may be too strict\n"
                f"  Fix: Relax cvar_limit or adjust constraints"
            )
        raise ValueError(
            f"[ERROR] Max-Return Optimization: Solver status '{problem.status}'\n"
            f"  Fix: Check constraints or data quality"
        )

    # Extract results
    weights_opt = w.value
    # R-U formulation can give negative values for very safe portfolios
    # Standard CVaR (Expected Shortfall) is always non-negative
    cvar_ru = float(cvar_loss.value)
    cvar_loss_val = max(0.0, cvar_ru)  # Enforce cvar_loss >= 0
    cvar_return_val = -cvar_loss_val  # Ensure exact relationship: cvar_return = -cvar_loss
    expected_return_opt = float(expected_return.value)

    return OptimizationResult(
        weights=weights_opt,
        cvar_loss=cvar_loss_val,
        cvar_return=cvar_return_val,
        expected_return=expected_return_opt,
        status=problem.status,
        objective_value=float(problem.value),
    )
