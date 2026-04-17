"""Generate efficient frontiers for portfolio selection.

This module provides functionality to generate efficient frontiers by
solving CVaR optimization across a grid of target returns, producing
Pareto-optimal portfolios showing risk-return trade-offs.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class FrontierPoint:
    """Single point on the efficient frontier.

    Attributes:
        expected_return: Portfolio expected return
        cvar_loss: Standard CVaR (Expected Shortfall), always >= 0
        cvar_return: Negative of CVaR, always <= 0
        weights: Portfolio weights (num_assets,)

    Invariants:
        - cvar_loss >= 0 (always non-negative)
        - cvar_return = -cvar_loss (exact relationship)

    Note:
        For backward compatibility, accessing .cvar returns cvar_return
    """

    expected_return: float
    cvar_loss: float
    cvar_return: float
    weights: np.ndarray

    @property
    def cvar(self) -> float:
        """Backward compatibility: return CVaR in return convention."""
        return self.cvar_return


def generate_frontier(
    scenarios: np.ndarray,
    probabilities: np.ndarray,
    alpha: float,
    bounds: Dict[str, float],
    num_points: int = 20,
) -> List[FrontierPoint]:
    """Generate efficient frontier via Target-Return optimization.

    Solves CVaR minimization across a grid of target return values,
    producing a set of Pareto-optimal portfolios.

    Args:
        scenarios: Return scenarios (num_scenarios x num_assets)
        probabilities: Scenario probabilities (num_scenarios,)
        alpha: CVaR confidence level
        bounds: Weight bounds dict
        num_points: Number of frontier points to generate

    Returns:
        List of FrontierPoint sorted by expected return

    Raises:
        ValueError: If inputs are invalid or frontier generation fails
    """
    from btc_mc.portfolio.optimizer import optimize_min_cvar, optimize_target_return

    if scenarios.size == 0:
        raise ValueError(
            "[ERROR] Frontier: scenarios array is empty\n"
            "  Expected: Non-empty array (num_scenarios x num_assets)\n"
            "  Fix: Ensure scenario returns were derived successfully"
        )

    if num_points < 2:
        raise ValueError(
            f"[ERROR] Frontier: num_points must be >= 2\n"
            f"  Got: {num_points}\n"
            f"  Fix: Set num_frontier_points >= 2 in portfolio config"
        )

    # Step 1: Find min-risk portfolio (minimum CVaR)
    min_result = optimize_min_cvar(scenarios, probabilities, alpha, bounds)
    min_return = min_result.expected_return

    # Step 2: Estimate maximum feasible return
    # Compute expected returns for each asset
    asset_returns = probabilities @ scenarios  # Shape: (num_assets,)

    # Maximum return is achieved by allocating 100% to highest-return asset (respecting bounds)
    # But we need to solve for it to respect all constraints
    # Approximate: weighted average of top assets
    max_return_estimate = float(np.max(asset_returns))

    # Try to find actual max return by solving target-return at high values
    # Start with an optimistic estimate and work down if infeasible
    max_return = max_return_estimate

    # Step 3: Generate grid of target returns
    target_returns = np.linspace(min_return, max_return, num_points)

    # Step 4: Solve for each target return
    frontier_points = []

    for i, target in enumerate(target_returns):
        try:
            result = optimize_target_return(
                scenarios,
                probabilities,
                alpha,
                bounds,
                target_return=target,
            )

            frontier_points.append(
                FrontierPoint(
                    expected_return=result.expected_return,
                    cvar_loss=result.cvar_loss,
                    cvar_return=result.cvar_return,
                    weights=result.weights.copy(),
                )
            )

        except ValueError as e:
            # Target return may be infeasible (too high)
            # Stop generating frontier points beyond this
            if "INFEASIBLE" in str(e):
                # Adjust max_return to last feasible point
                if len(frontier_points) > 0:
                    max_return = frontier_points[-1].expected_return
                break
            else:
                # Other error, re-raise
                raise

    if len(frontier_points) < 2:
        raise ValueError(
            f"[ERROR] Frontier: Generated only {len(frontier_points)} feasible points\n"
            f"  Expected: At least 2 points for a frontier\n"
            f"  Fix: Check constraints or increase feasible return range"
        )

    # Sort by expected return (should already be sorted, but ensure)
    frontier_points.sort(key=lambda p: p.expected_return)

    return frontier_points
