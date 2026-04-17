"""Portfolio backtesting module.

This module implements portfolio backtesting functionality to validate optimized
portfolios against actual market data. It computes realized performance metrics,
risk metrics, and compares predicted vs realized values.

Key Design Principles:
- NO hardcoded asset names - works with arbitrary asset combinations
- Static weights (buy-and-hold strategy)
- Comprehensive metrics: Sharpe, Sortino, Calmar, Information, Treynor, win rate,
  profit factor, up/down capture ratios
- Generic implementation supporting future multi-asset portfolios
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from btc_mc.utils import clean_numerical_noise


@dataclass
class BacktestMetrics:
    """Container for backtest performance metrics.

    Attributes:
        total_return: Total return over backtest period
        annualized_return: Annualized return
        volatility: Daily volatility (std of returns)
        annualized_volatility: Annualized volatility
        sharpe_ratio: Risk-adjusted return (Sharpe)
        sortino_ratio: Downside risk-adjusted return
        calmar_ratio: Return / max drawdown
        information_ratio: Excess return / tracking error (vs benchmark)
        treynor_ratio: Return / beta (systematic risk-adjusted)
        max_drawdown: Maximum peak-to-trough decline
        win_rate: Percentage of profitable days
        profit_factor: Total gains / total losses
        up_capture: Outperformance in rising markets
        down_capture: Protection in falling markets
        var: Value-at-Risk at multiple confidence levels
        cvar: Conditional Value-at-Risk at multiple confidence levels
    """

    total_return: float
    annualized_return: float
    volatility: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    information_ratio: Optional[float]
    treynor_ratio: Optional[float]
    max_drawdown: float
    win_rate: float
    profit_factor: float
    up_capture: Optional[float]
    down_capture: Optional[float]
    var: Dict[float, float]  # {confidence_level: var_value}
    cvar: Dict[float, float]  # {confidence_level: cvar_value}


class PortfolioBacktester:
    """Portfolio backtester with static (buy-and-hold) weights.

    This class computes portfolio performance on actual market data using
    fixed weights from optimization. Supports arbitrary asset combinations
    without hardcoding.

    Design: Generic implementation using Dict[str, float] for weights and
    Dict[str, pd.Series] for prices. No assumptions about asset names.
    """

    def __init__(
        self,
        weights: Dict[str, float],
        prices: Dict[str, pd.Series],
        initial_value: float,
        risk_free_rate: float,
        confidence_levels: list[float] = None,
    ):
        """Initialize portfolio backtester.

        Args:
            weights: Portfolio weights by asset name (e.g., {"BTC": 0.6, "cash": 0.4})
            prices: Price series by asset name (e.g., {"BTC": price_series})
                   Note: "cash" is not included in prices; cash return = risk_free_rate
            initial_value: Initial portfolio value in dollars
            risk_free_rate: Annual risk-free rate for cash and Sharpe calculation
            confidence_levels: List of confidence levels for VaR/CVaR (default: [0.90, 0.95, 0.99])
        """
        self.weights = weights
        self.prices = prices
        self.initial_value = initial_value
        self.risk_free_rate = risk_free_rate
        self.confidence_levels = confidence_levels or [0.90, 0.95, 0.99]

        # Validate inputs
        if not weights:
            raise ValueError("weights dictionary cannot be empty")

        total_weight = sum(weights.values())
        if not np.isclose(total_weight, 1.0, atol=1e-6):
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")

        # Separate cash weight from risky assets
        self.cash_weight = weights.get("cash", weights.get("CASH", 0.0))
        self.risky_assets = {k: v for k, v in weights.items() if k.lower() != "cash"}

        # Validate that all risky assets have price data
        for asset in self.risky_assets:
            if asset not in prices:
                raise ValueError(f"Missing price data for asset: {asset}")

        # Portfolio state (computed on demand)
        self._portfolio_value = None
        self._daily_returns = None
        self._drawdown = None

    def calculate_portfolio_value(self) -> pd.Series:
        """Calculate portfolio value timeseries.

        Returns:
            Series with datetime index and portfolio values

        Note: Uses buy-and-hold (static weights). Shares are determined
        at t=0 and held constant throughout the backtest period.
        """
        if self._portfolio_value is not None:
            return self._portfolio_value

        # Get aligned price data for all risky assets
        if not self.risky_assets:
            # 100% cash portfolio
            dates = pd.date_range(
                start=pd.Timestamp.today() - pd.Timedelta(days=30),
                end=pd.Timestamp.today(),
                freq="D",
            )
            portfolio_value = pd.Series(self.initial_value, index=dates)
            daily_cash_return = self.risk_free_rate / 365.0
            for i in range(1, len(dates)):
                portfolio_value.iloc[i] = portfolio_value.iloc[i - 1] * (1 + daily_cash_return)

            self._portfolio_value = portfolio_value
            return portfolio_value

        # Align all price series to common dates
        price_df = pd.DataFrame(self.prices)
        price_df = price_df.dropna()  # Only use dates with all prices available

        if len(price_df) == 0:
            raise ValueError("No common dates found across all asset price series")

        # Calculate initial shares for each risky asset
        # shares[asset] = (weight * initial_value) / initial_price[asset]
        initial_prices = price_df.iloc[0]
        shares = {}
        for asset, weight in self.risky_assets.items():
            shares[asset] = (weight * self.initial_value) / initial_prices[asset]

        # Calculate cash holdings (constant in buy-and-hold)
        cash_value_initial = self.cash_weight * self.initial_value

        # Calculate portfolio value at each timestep
        portfolio_value = pd.Series(index=price_df.index, dtype=float)

        daily_cash_return = self.risk_free_rate / 365.0

        for i, date in enumerate(price_df.index):
            # Risky asset value = sum(shares * prices)
            risky_value = sum(
                shares[asset] * price_df.loc[date, asset] for asset in self.risky_assets
            )

            # Cash value grows at risk-free rate
            cash_value = cash_value_initial * ((1 + daily_cash_return) ** i)

            portfolio_value.loc[date] = risky_value + cash_value

        self._portfolio_value = portfolio_value
        return portfolio_value

    def calculate_returns(self) -> Tuple[pd.Series, float]:
        """Calculate daily and cumulative returns.

        Returns:
            Tuple of (daily_returns, cumulative_return)
            - daily_returns: Series of daily percentage returns
            - cumulative_return: Total return over period (decimal)
        """
        portfolio_value = self.calculate_portfolio_value()

        # Daily returns
        daily_returns = portfolio_value.pct_change().dropna()
        self._daily_returns = daily_returns

        # Cumulative return
        final_value = portfolio_value.iloc[-1]
        cumulative_return = (final_value - self.initial_value) / self.initial_value

        return daily_returns, cumulative_return

    def calculate_drawdown(self) -> Tuple[pd.Series, float]:
        """Calculate drawdown series and maximum drawdown.

        Returns:
            Tuple of (drawdown_series, max_drawdown)
            - drawdown_series: Series of drawdown percentages (non-positive)
            - max_drawdown: Maximum drawdown (most negative value)
        """
        if self._drawdown is not None:
            return self._drawdown, self._drawdown.min()

        portfolio_value = self.calculate_portfolio_value()

        # Cumulative maximum
        cumulative_max = portfolio_value.expanding().max()

        # Drawdown at each point
        drawdown = (portfolio_value - cumulative_max) / cumulative_max

        self._drawdown = drawdown
        max_drawdown = drawdown.min()

        return drawdown, max_drawdown

    def calculate_risk_metrics(self) -> Dict[str, Dict[float, float]]:
        """Calculate VaR and CVaR at multiple confidence levels.

        Returns:
            Dict with 'var' and 'cvar' keys, each mapping confidence level to value
            Example: {'var': {0.95: -0.082}, 'cvar': {0.95: -0.104}}
        """
        daily_returns, _ = self.calculate_returns()

        var_dict = {}
        cvar_dict = {}

        for alpha in self.confidence_levels:
            # VaR: (1-alpha) quantile of return distribution
            var_value = daily_returns.quantile(1 - alpha)
            var_dict[alpha] = float(var_value)

            # CVaR: Expected value of returns <= VaR
            tail_returns = daily_returns[daily_returns <= var_value]
            cvar_value = tail_returns.mean() if len(tail_returns) > 0 else var_value
            cvar_dict[alpha] = float(cvar_value)

        return {"var": var_dict, "cvar": cvar_dict}

    def calculate_performance_metrics(
        self, benchmark_returns: Optional[pd.Series] = None
    ) -> BacktestMetrics:
        """Calculate comprehensive performance metrics.

        Args:
            benchmark_returns: Optional benchmark return series for Information/Treynor ratios

        Returns:
            BacktestMetrics object with all calculated metrics
        """
        daily_returns, cumulative_return = self.calculate_returns()
        _, max_drawdown = self.calculate_drawdown()
        risk_metrics = self.calculate_risk_metrics()

        # Basic returns
        num_days = len(daily_returns)
        annualized_return = (1 + cumulative_return) ** (365 / num_days) - 1 if num_days > 0 else 0

        # Volatility
        volatility = daily_returns.std()
        annualized_volatility = volatility * np.sqrt(252)

        # Sharpe ratio
        daily_risk_free = self.risk_free_rate / 365.0
        excess_returns = daily_returns - daily_risk_free
        sharpe_ratio = (
            (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
            if excess_returns.std() > 0
            else 0
        )

        # Sortino ratio (downside deviation)
        downside_returns = daily_returns[daily_returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 1 else volatility
        sortino_ratio = (
            (excess_returns.mean() / downside_std) * np.sqrt(252) if downside_std > 0 else 0
        )

        # Calmar ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown < 0 else np.nan

        # Win rate
        winning_days = (daily_returns > 0).sum()
        win_rate = winning_days / len(daily_returns) if len(daily_returns) > 0 else 0

        # Profit factor
        total_gains = daily_returns[daily_returns > 0].sum()
        total_losses = abs(daily_returns[daily_returns < 0].sum())
        profit_factor = total_gains / total_losses if total_losses > 0 else np.nan

        # Benchmark-dependent metrics
        information_ratio = None
        treynor_ratio = None
        up_capture = None
        down_capture = None

        if benchmark_returns is not None:
            # Align returns
            aligned_data = pd.DataFrame(
                {"portfolio": daily_returns, "benchmark": benchmark_returns}
            ).dropna()

            if len(aligned_data) > 1:
                portfolio_aligned = aligned_data["portfolio"]
                benchmark_aligned = aligned_data["benchmark"]

                # Information ratio
                excess = portfolio_aligned - benchmark_aligned
                tracking_error = excess.std()
                information_ratio = (
                    (excess.mean() / tracking_error) * np.sqrt(252) if tracking_error > 0 else 0
                )

                # Treynor ratio (beta-adjusted)
                covariance = np.cov(portfolio_aligned, benchmark_aligned)[0, 1]
                benchmark_variance = benchmark_aligned.var()
                beta = covariance / benchmark_variance if benchmark_variance > 0 else np.nan
                treynor_ratio = (
                    (portfolio_aligned.mean() - daily_risk_free) / beta * 252
                    if beta != 0
                    else np.nan
                )

                # Up/down capture
                up_periods = benchmark_aligned > 0
                down_periods = benchmark_aligned < 0

                if up_periods.sum() > 0:
                    up_capture = (
                        portfolio_aligned[up_periods].mean() / benchmark_aligned[up_periods].mean()
                    )

                if down_periods.sum() > 0:
                    down_capture = (
                        portfolio_aligned[down_periods].mean()
                        / benchmark_aligned[down_periods].mean()
                    )

        return BacktestMetrics(
            total_return=cumulative_return,
            annualized_return=annualized_return,
            volatility=volatility,
            annualized_volatility=annualized_volatility,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            information_ratio=information_ratio,
            treynor_ratio=treynor_ratio,
            max_drawdown=max_drawdown,
            win_rate=win_rate,
            profit_factor=profit_factor,
            up_capture=up_capture,
            down_capture=down_capture,
            var=risk_metrics["var"],
            cvar=risk_metrics["cvar"],
        )

    def get_portfolio_timeseries(self) -> Dict[str, pd.Series]:
        """Get all portfolio timeseries data.

        Returns:
            Dict with keys: 'value', 'returns', 'drawdown'
        """
        portfolio_value = self.calculate_portfolio_value()
        daily_returns, _ = self.calculate_returns()
        drawdown, _ = self.calculate_drawdown()

        return {
            "value": portfolio_value,
            "returns": daily_returns,
            "drawdown": drawdown,
        }


def create_equal_weight_benchmark(
    prices: Dict[str, pd.Series],
    initial_value: float,
    risk_free_rate: float,
    confidence_levels: list[float] = None,
) -> PortfolioBacktester:
    """Create equal-weight benchmark portfolio.

    Equally distributes capital across all risky assets plus cash.

    Args:
        prices: Price series by asset name
        initial_value: Initial portfolio value
        risk_free_rate: Annual risk-free rate
        confidence_levels: VaR/CVaR confidence levels

    Returns:
        PortfolioBacktester instance for equal-weight portfolio

    Example:
        For prices = {"BTC": series, "ETH": series}, creates weights = {"BTC": 0.33, "ETH": 0.33, "cash": 0.34}
    """
    num_assets = len(prices) + 1  # risky assets + cash
    equal_weight = 1.0 / num_assets

    weights = {asset: equal_weight for asset in prices}
    weights["cash"] = equal_weight

    return PortfolioBacktester(
        weights=weights,
        prices=prices,
        initial_value=initial_value,
        risk_free_rate=risk_free_rate,
        confidence_levels=confidence_levels,
    )


def create_buy_and_hold_benchmark(
    asset_name: str,
    prices: Dict[str, pd.Series],
    initial_value: float,
    risk_free_rate: float,
    confidence_levels: list[float] = None,
) -> PortfolioBacktester:
    """Create 100% buy-and-hold benchmark for a single asset.

    Args:
        asset_name: Name of asset to hold (e.g., "BTC")
        prices: Price series by asset name (must include asset_name)
        initial_value: Initial portfolio value
        risk_free_rate: Annual risk-free rate
        confidence_levels: VaR/CVaR confidence levels

    Returns:
        PortfolioBacktester instance for 100% buy-and-hold

    Raises:
        ValueError: If asset_name not in prices
    """
    if asset_name not in prices:
        raise ValueError(
            f"Asset {asset_name} not found in prices. Available: {list(prices.keys())}"
        )

    weights = {asset_name: 1.0}

    return PortfolioBacktester(
        weights=weights,
        prices=prices,
        initial_value=initial_value,
        risk_free_rate=risk_free_rate,
        confidence_levels=confidence_levels,
    )


def create_risk_free_benchmark(
    initial_value: float,
    risk_free_rate: float,
    confidence_levels: list[float] = None,
) -> PortfolioBacktester:
    """Create 100% cash (risk-free) benchmark portfolio.

    Args:
        initial_value: Initial portfolio value
        risk_free_rate: Annual risk-free rate
        confidence_levels: VaR/CVaR confidence levels

    Returns:
        PortfolioBacktester instance for 100% cash
    """
    weights = {"cash": 1.0}
    prices = {}  # No risky assets

    return PortfolioBacktester(
        weights=weights,
        prices=prices,
        initial_value=initial_value,
        risk_free_rate=risk_free_rate,
        confidence_levels=confidence_levels,
    )


def compare_portfolios(
    portfolios: Dict[str, PortfolioBacktester],
    benchmark_returns: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Compare performance metrics across multiple portfolios.

    Args:
        portfolios: Dict mapping portfolio names to PortfolioBacktester instances
                   Example: {"Optimized": backtester1, "Equal Weight": backtester2}
        benchmark_returns: Optional benchmark for Information/Treynor ratios

    Returns:
        DataFrame with portfolios as rows and metrics as columns

    Example:
        >>> comparison = compare_portfolios({
        ...     "Optimized": optimized_portfolio,
        ...     "Equal Weight": equal_weight_portfolio,
        ...     "100% BTC": buy_hold_portfolio,
        ... })
        >>> print(comparison)
                      Total Return  Sharpe Ratio  Max Drawdown  ...
        Optimized          0.1234        1.45         -0.12
        Equal Weight       0.0987        1.12         -0.18
        100% BTC           0.1567        1.01         -0.25
    """
    results = []

    for name, portfolio in portfolios.items():
        metrics = portfolio.calculate_performance_metrics(benchmark_returns=benchmark_returns)

        # Extract key metrics into a flat dict
        row = {
            "Portfolio": name,
            "Total Return": metrics.total_return,
            "Annualized Return": metrics.annualized_return,
            "Volatility": metrics.volatility,
            "Annualized Volatility": metrics.annualized_volatility,
            "Sharpe Ratio": metrics.sharpe_ratio,
            "Sortino Ratio": metrics.sortino_ratio,
            "Calmar Ratio": metrics.calmar_ratio,
            "Information Ratio": metrics.information_ratio,
            "Treynor Ratio": metrics.treynor_ratio,
            "Max Drawdown": metrics.max_drawdown,
            "Win Rate": metrics.win_rate,
            "Profit Factor": metrics.profit_factor,
            "Up Capture": metrics.up_capture,
            "Down Capture": metrics.down_capture,
        }

        # Add VaR/CVaR at each confidence level
        for alpha, var_value in metrics.var.items():
            row[f"VaR {alpha:.0%}"] = var_value

        for alpha, cvar_value in metrics.cvar.items():
            row[f"CVaR {alpha:.0%}"] = cvar_value

        results.append(row)

    # Convert to DataFrame
    df = pd.DataFrame(results)
    df = df.set_index("Portfolio")

    return df


def kupiec_test(
    returns: pd.Series,
    var_value: float,
    confidence_level: float,
) -> Tuple[float, float, bool]:
    """Perform Kupiec test for VaR coverage accuracy.

    The Kupiec test checks if the observed frequency of VaR violations matches
    the expected frequency based on the confidence level.

    Args:
        returns: Series of realized returns
        var_value: Predicted VaR value (typically negative)
        confidence_level: Confidence level (e.g., 0.95 for 95% VaR)

    Returns:
        Tuple of (test_statistic, p_value, passes_test)
        - test_statistic: Kupiec LR test statistic
        - p_value: p-value of the test
        - passes_test: True if p_value > 0.05 (VaR coverage is acceptable)

    Example:
        >>> stat, p_val, passes = kupiec_test(returns, -0.05, 0.95)
        >>> print(f"Kupiec test: p-value={p_val:.3f}, passes={passes}")
    """
    # Count violations (returns worse than predicted VaR)
    violations = (returns < var_value).sum()
    n_observations = len(returns)

    # Expected violation rate
    expected_rate = 1 - confidence_level

    # Observed violation rate
    observed_rate = violations / n_observations

    # Kupiec likelihood ratio test statistic
    # LR = -2 * ln((p^n1 * (1-p)^n0) / (p_hat^n1 * (1-p_hat)^n0))
    # where p = expected rate, p_hat = observed rate, n1 = violations, n0 = non-violations

    if violations == 0 or violations == n_observations:
        # Edge cases: no violations or all violations
        # Test automatically fails if observed rate is very different from expected
        if abs(observed_rate - expected_rate) > 0.1:
            return np.inf, 0.0, False
        else:
            return 0.0, 1.0, True

    # Likelihood ratio statistic
    lr_stat = -2 * (
        violations * np.log(expected_rate / observed_rate)
        + (n_observations - violations) * np.log((1 - expected_rate) / (1 - observed_rate))
    )

    # p-value from chi-squared distribution with 1 degree of freedom
    p_value = 1 - stats.chi2.cdf(lr_stat, df=1)

    # Test passes if p-value > 0.05 (fail to reject null hypothesis)
    passes_test = p_value > 0.05

    return float(lr_stat), float(p_value), passes_test


def compute_var_coverage(
    returns: pd.Series,
    predicted_var: Dict[float, float],
) -> Dict[float, dict]:
    """Compute VaR coverage statistics for multiple confidence levels.

    Args:
        returns: Series of realized returns
        predicted_var: Dict mapping confidence levels to predicted VaR values
                      Example: {0.95: -0.05, 0.99: -0.08}

    Returns:
        Dict mapping confidence levels to coverage statistics:
        {
            0.95: {
                "predicted_var": -0.05,
                "realized_var": -0.048,
                "violations": 3,
                "violation_rate": 0.06,
                "expected_rate": 0.05,
                "kupiec_pvalue": 0.72,
                "passes_kupiec": True,
                "coverage_acceptable": True
            },
            ...
        }

    Example:
        >>> coverage = compute_var_coverage(returns, {0.95: -0.05, 0.99: -0.08})
        >>> print(coverage[0.95]["passes_kupiec"])
        True
    """
    coverage_stats = {}

    for alpha, predicted in predicted_var.items():
        # Compute realized VaR at same confidence level
        realized = returns.quantile(1 - alpha)

        # Count violations
        violations = (returns < predicted).sum()
        violation_rate = violations / len(returns)
        expected_rate = 1 - alpha

        # Run Kupiec test
        lr_stat, p_value, passes_kupiec = kupiec_test(returns, predicted, alpha)

        # Coverage is acceptable if:
        # 1. Kupiec test passes (p > 0.05)
        # 2. Violation rate is within reasonable bounds (e.g., ±30% of expected)
        coverage_acceptable = passes_kupiec and (
            0.7 * expected_rate <= violation_rate <= 1.3 * expected_rate
        )

        coverage_stats[alpha] = {
            "predicted_var": float(predicted),
            "realized_var": float(realized),
            "violations": int(violations),
            "violation_rate": float(violation_rate),
            "expected_rate": float(expected_rate),
            "kupiec_statistic": float(lr_stat),
            "kupiec_pvalue": float(p_value),
            "passes_kupiec": bool(passes_kupiec),
            "coverage_acceptable": bool(coverage_acceptable),
        }

    return coverage_stats


def compare_risk_metrics(
    realized_metrics: BacktestMetrics,
    predicted_metrics: dict,
) -> dict:
    """Compare predicted vs realized risk metrics.

    Args:
        realized_metrics: BacktestMetrics from backtesting
        predicted_metrics: Dict of predicted metrics from optimization
                          (e.g., from load_predicted_metrics())

    Returns:
        Dict with comparison results:
        {
            "returns": {
                "predicted": 0.12,
                "realized": 0.10,
                "error": -0.02,
                "error_pct": -16.7
            },
            "volatility": {...},
            "sharpe_ratio": {...},
            "var": {...},  # Per confidence level
            "cvar": {...},  # Per confidence level
            "var_coverage": {...}  # Kupiec test results
        }

    Example:
        >>> comparison = compare_risk_metrics(realized_metrics, predicted_metrics)
        >>> print(comparison["returns"]["error_pct"])
        -16.7  # Realized return was 16.7% lower than predicted
    """
    comparison = {}

    # Helper function to compute error metrics
    def compute_error(predicted, realized):
        error = realized - predicted
        error_pct = (error / abs(predicted) * 100) if predicted != 0 else np.nan
        return {
            "predicted": float(predicted),
            "realized": float(realized),
            "error": float(error),
            "error_pct": float(error_pct),
        }

    # Compare basic metrics
    if "expected_return" in predicted_metrics:
        comparison["returns"] = compute_error(
            predicted_metrics["expected_return"],
            realized_metrics.annualized_return,
        )

    if "volatility" in predicted_metrics:
        comparison["volatility"] = compute_error(
            predicted_metrics["volatility"],
            realized_metrics.annualized_volatility,
        )

    if "sharpe_ratio" in predicted_metrics:
        comparison["sharpe_ratio"] = compute_error(
            predicted_metrics["sharpe_ratio"],
            realized_metrics.sharpe_ratio,
        )

    # Compare VaR/CVaR per confidence level
    var_comparison = {}
    cvar_comparison = {}

    for alpha, realized_var in realized_metrics.var.items():
        # Find matching predicted VaR (var_95, var_99, etc.)
        var_key = f"var_{int(alpha * 100)}"
        if var_key in predicted_metrics:
            predicted_var = predicted_metrics[var_key]
            var_comparison[alpha] = compute_error(predicted_var, realized_var)

    for alpha, realized_cvar in realized_metrics.cvar.items():
        # Find matching predicted CVaR (cvar_95, cvar_99, etc.)
        cvar_key = f"cvar_{int(alpha * 100)}"
        if cvar_key in predicted_metrics:
            predicted_cvar = predicted_metrics[cvar_key]
            cvar_comparison[alpha] = compute_error(predicted_cvar, realized_cvar)

    comparison["var"] = var_comparison
    comparison["cvar"] = cvar_comparison

    return comparison


def save_backtest_artifacts(
    run_id: str,
    strategy: str,
    backtest_metrics: BacktestMetrics,
    portfolio_timeseries: Dict[str, pd.Series],
    benchmark_comparison: Optional[pd.DataFrame] = None,
    predicted_comparison: Optional[dict] = None,
    var_coverage: Optional[Dict[float, dict]] = None,
    base_dir: str = "artifacts/runs",
) -> Path:
    """Save backtest results to artifacts directory.

    Args:
        run_id: Portfolio run identifier
        strategy: Strategy name (e.g., "min_cvar")
        backtest_metrics: Realized metrics from backtesting
        portfolio_timeseries: Dict with 'value', 'returns', 'drawdown' series
        benchmark_comparison: Optional DataFrame with benchmark comparisons
        predicted_comparison: Optional dict from compare_risk_metrics()
        var_coverage: Optional dict from compute_var_coverage()
        base_dir: Base artifacts directory

    Returns:
        Path to backtest directory

    Saves three JSON files:
    - metrics.json: Realized metrics + predicted comparison + VaR coverage
    - timeseries.json: Portfolio value, returns, drawdown timeseries
    - benchmarks.json: Benchmark comparison table

    Example:
        >>> backtest_dir = save_backtest_artifacts(
        ...     run_id="20240101_120000",
        ...     strategy="min_cvar",
        ...     backtest_metrics=metrics,
        ...     portfolio_timeseries=timeseries,
        ... )
        >>> print(f"Saved to {backtest_dir}")
    """
    base_path = Path(base_dir)
    run_dir = base_path / run_id
    backtest_dir = run_dir / "backtest" / strategy
    backtest_dir.mkdir(parents=True, exist_ok=True)

    # Helper to convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Series):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif pd.isna(obj):
            return None
        return obj

    # 1. Save metrics.json (realized + predicted comparison + VaR coverage)
    metrics_data = {
        "metadata": {
            "run_id": run_id,
            "strategy": strategy,
            "created_at": datetime.utcnow().isoformat() + "Z",
        },
        "realized_metrics": {
            "total_return": convert_to_serializable(backtest_metrics.total_return),
            "annualized_return": convert_to_serializable(backtest_metrics.annualized_return),
            "volatility": convert_to_serializable(backtest_metrics.volatility),
            "annualized_volatility": convert_to_serializable(
                backtest_metrics.annualized_volatility
            ),
            "sharpe_ratio": convert_to_serializable(backtest_metrics.sharpe_ratio),
            "sortino_ratio": convert_to_serializable(backtest_metrics.sortino_ratio),
            "calmar_ratio": convert_to_serializable(backtest_metrics.calmar_ratio),
            "information_ratio": convert_to_serializable(backtest_metrics.information_ratio),
            "treynor_ratio": convert_to_serializable(backtest_metrics.treynor_ratio),
            "max_drawdown": convert_to_serializable(backtest_metrics.max_drawdown),
            "win_rate": convert_to_serializable(backtest_metrics.win_rate),
            "profit_factor": convert_to_serializable(backtest_metrics.profit_factor),
            "up_capture": convert_to_serializable(backtest_metrics.up_capture),
            "down_capture": convert_to_serializable(backtest_metrics.down_capture),
            "var": {
                f"{int(alpha*100)}": convert_to_serializable(val)
                for alpha, val in backtest_metrics.var.items()
            },
            "cvar": {
                f"{int(alpha*100)}": convert_to_serializable(val)
                for alpha, val in backtest_metrics.cvar.items()
            },
        },
    }

    # Add predicted comparison if provided
    if predicted_comparison:
        metrics_data["predicted_comparison"] = {
            k: (
                {kk: convert_to_serializable(vv) for kk, vv in v.items()}
                if isinstance(v, dict)
                else v
            )
            for k, v in predicted_comparison.items()
        }

    # Add VaR coverage if provided
    if var_coverage:
        metrics_data["var_coverage"] = {
            f"{int(alpha*100)}": {kk: convert_to_serializable(vv) for kk, vv in stats.items()}
            for alpha, stats in var_coverage.items()
        }

    metrics_file = backtest_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(clean_numerical_noise(metrics_data), f, indent=2)

    # 2. Save timeseries.json (portfolio value, returns, drawdown)
    timeseries_data = {}
    for key, series in portfolio_timeseries.items():
        # Convert series to list of {date: value} dicts
        timeseries_data[key] = {
            "index": [ts.isoformat() for ts in series.index],
            "values": [convert_to_serializable(v) for v in series.values],
        }

    timeseries_file = backtest_dir / "timeseries.json"
    with open(timeseries_file, "w") as f:
        json.dump(clean_numerical_noise(timeseries_data), f, indent=2)

    # 3. Save benchmarks.json (comparison table)
    if benchmark_comparison is not None:
        # Convert DataFrame to dict of dicts
        benchmarks_data = {
            "portfolios": benchmark_comparison.index.tolist(),
            "metrics": {
                col: {
                    portfolio: convert_to_serializable(benchmark_comparison.loc[portfolio, col])
                    for portfolio in benchmark_comparison.index
                }
                for col in benchmark_comparison.columns
            },
        }

        benchmarks_file = backtest_dir / "benchmarks.json"
        with open(benchmarks_file, "w") as f:
            json.dump(clean_numerical_noise(benchmarks_data), f, indent=2)

    return backtest_dir
