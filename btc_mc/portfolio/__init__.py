"""Portfolio risk analytics and CVaR optimization.

This subpackage provides portfolio-level risk analysis and optimization
functionality, consuming Monte Carlo simulation outputs and producing
optimal portfolio allocations.

Modules:
    artifact_loader: Load MC simulation outputs from artifacts
    returns: Convert price paths to scenario returns
    risk_metrics: Compute VaR/CVaR from scenario returns
    optimizer: CVaR-based portfolio optimization using CVXPY
    frontier: Generate efficient frontiers
    report: Generate PDF reports with charts and tables
    forward_validator: Forward validation of risk forecasts
"""

from btc_mc.portfolio import (
    artifact_loader,
    forward_validator,
    frontier,
    optimizer,
    report,
    returns,
    risk_metrics,
)

__all__ = [
    "artifact_loader",
    "returns",
    "risk_metrics",
    "optimizer",
    "frontier",
    "report",
    "forward_validator",
]
