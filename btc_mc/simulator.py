"""Stochastic simulation engine for price forecasting.

This module provides simulators for different stochastic models (GBM, GARCH)
using configurable simulation methods (Monte Carlo, etc.).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from arch import arch_model

from btc_mc.simulation_methods import SimulationMethod, get_simulation_method


def load_garch_params(
    run_id: str,
    base_dir: str = "artifacts/runs",
    training_interval: Optional[str] = None,
    simulation_interval: Optional[str] = None,
) -> Dict:
    """
    Load fitted GARCH parameters from artifacts with optional interval scaling.

    Args:
        run_id: Run ID containing GARCH parameters
        base_dir: Base artifacts directory path
        training_interval: Interval used for GARCH training (e.g., '1h')
        simulation_interval: Interval for MC simulation (e.g., '1d')

    Returns:
        Dictionary with fitted GARCH parameters (scaled if intervals differ)

    Raises:
        FileNotFoundError: If params.json not found
        ValueError: If params.json is malformed or invalid

    Note:
        When training_interval != simulation_interval, omega is scaled:
        ω_new = ω_old * (Δt_sim / Δt_train)
        This ensures volatility scales correctly with sqrt(time).
    """
    params_path = Path(base_dir) / run_id / "garch" / "params.json"

    if not params_path.exists():
        raise FileNotFoundError(
            f"[ERROR] GARCH parameters not found for run '{run_id}'\n"
            f"  Expected: {params_path}\n"
            f"  Fix: Run 'btc-mc garch fit --run-id {run_id}' first\n"
            f"       OR use --garch-run-id to specify a different run with GARCH params"
        )

    try:
        with open(params_path) as f:
            params_data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"[ERROR] GARCH params.json is malformed in run '{run_id}'\n"
            f"  File: {params_path}\n"
            f"  Error: {e}\n"
            f"  Fix: Re-run 'btc-mc garch fit --run-id {run_id}'"
        ) from e

    # Validate required fields
    required_fields = ["fitted_params", "model_type", "distribution"]
    missing = [f for f in required_fields if f not in params_data]
    if missing:
        raise ValueError(
            f"[ERROR] GARCH params.json missing required fields: {missing}\n"
            f"  File: {params_path}\n"
            f"  Fix: Re-run 'btc-mc garch fit --run-id {run_id}'"
        )

    fitted_params = params_data["fitted_params"]
    required_params = ["omega", "alpha[1]", "beta[1]"]
    missing_params = [p for p in required_params if p not in fitted_params]
    if missing_params:
        raise ValueError(
            f"[ERROR] GARCH fitted_params missing: {missing_params}\n"
            f"  File: {params_path}\n"
            f"  Fix: Re-run 'btc-mc garch fit --run-id {run_id}'"
        )

    # Validate parameter values
    omega = fitted_params["omega"]
    alpha = fitted_params["alpha[1]"]
    beta = fitted_params["beta[1]"]

    if omega <= 0:
        raise ValueError(
            f"[ERROR] Invalid GARCH params: omega must be > 0, got {omega}\n"
            f"  File: {params_path}\n"
            f"  Fix: Re-run 'btc-mc garch fit --run-id {run_id}'"
        )

    if not (0 <= alpha < 1) or not (0 <= beta < 1):
        raise ValueError(
            f"[ERROR] Invalid GARCH params: alpha and beta must be in [0,1)\n"
            f"  Got: alpha={alpha}, beta={beta}\n"
            f"  File: {params_path}\n"
            f"  Fix: Re-run 'btc-mc garch fit --run-id {run_id}'"
        )

    # Apply interval scaling if needed
    if training_interval and simulation_interval and training_interval != simulation_interval:
        from btc_mc.utils import parse_interval_to_hours

        train_hours = parse_interval_to_hours(training_interval)
        sim_hours = parse_interval_to_hours(simulation_interval)
        time_ratio = sim_hours / train_hours

        # Scale omega (unconditional variance component scales linearly with time)
        original_omega = omega
        omega_scaled = omega * time_ratio

        # Update params_data with scaled values
        params_data["fitted_params"]["omega"] = omega_scaled

        # Add scaling metadata
        params_data["interval_scaling"] = {
            "training_interval": training_interval,
            "simulation_interval": simulation_interval,
            "time_ratio": time_ratio,
            "original_omega": original_omega,
            "scaled_omega": omega_scaled,
        }

    return params_data


class GBMSimulator:
    """Stochastic price simulator using Geometric Brownian Motion.

    This simulator models price evolution using GBM with configurable simulation method.
    The simulation method determines HOW we sample random paths (Monte Carlo, etc.),
    while GBM defines WHAT stochastic process we're simulating.
    """

    def __init__(
        self,
        historical_prices: pd.Series,
        forecast_days: int,
        num_paths: int,
        use_log_returns: bool = True,
        random_seed: Optional[int] = None,
        simulation_method: Optional[SimulationMethod] = None,
    ):
        """
        Initialize GBM simulator.

        Args:
            historical_prices: Series of historical prices with datetime index
            forecast_days: Number of days to forecast
            num_paths: Number of simulation paths
            use_log_returns: If True, use log returns (GBM), else simple returns
            random_seed: Random seed for reproducibility (None for random)
            simulation_method: Simulation method to use (defaults to Monte Carlo)
        """
        self.prices = historical_prices
        self.forecast_days = forecast_days
        self.num_paths = num_paths
        self.use_log_returns = use_log_returns
        self.random_seed = random_seed
        self.simulation_method = simulation_method or get_simulation_method("monte_carlo")

        if len(self.prices) < 2:
            raise ValueError(
                f"[ERROR] Simulator: Insufficient data for simulation\n"
                f"  Got: {len(self.prices)} price points\n"
                f"  Need: At least 2 price points to calculate returns\n"
                f"  Fix: Increase date range in config"
            )

    @property
    def model_name(self) -> str:
        """Return model name for metadata."""
        return "gbm"

    def model_parameters(self) -> Dict:
        """Return model parameters for metadata."""
        mu, sigma = self.calculate_parameters()
        return {
            "stochastic_model": "gbm",
            "simulation_method": self.simulation_method.name,
            "use_log_returns": self.use_log_returns,
            "drift": float(mu),
            "volatility": float(sigma),
        }

    def calculate_parameters(self) -> tuple[float, float]:
        """
        Calculate drift (mu) and volatility (sigma) from historical data.

        Returns:
            Tuple of (mu, sigma)
        """
        if self.use_log_returns:
            # Log returns: ln(P_t / P_{t-1})
            log_returns = np.log(self.prices / self.prices.shift(1)).dropna()
            mu = log_returns.mean()
            sigma = log_returns.std()
        else:
            # Simple percentage returns
            pct_returns = self.prices.pct_change().dropna()
            mu = pct_returns.mean()
            sigma = pct_returns.std()

        return mu, sigma

    def simulate(self) -> pd.DataFrame:
        """
        Run GBM simulation using the configured simulation method.

        Returns:
            DataFrame with shape (forecast_days, num_paths)
            Each column represents one simulation path
            Index is datetime starting from last historical price date + 1 day
        """
        mu, sigma = self.calculate_parameters()
        last_price = self.prices.iloc[-1]

        # Initialize paths matrix
        paths = np.zeros((self.forecast_days + 1, self.num_paths))
        paths[0] = last_price

        dt = 1  # Daily timestep

        # Generate random samples using the configured simulation method
        random_samples = self.simulation_method.generate_random_samples(
            num_steps=self.forecast_days, num_paths=self.num_paths, random_seed=self.random_seed
        )

        # Run simulation using generated random samples
        for t in range(1, self.forecast_days + 1):
            z = random_samples[t - 1]  # Get random samples for this time step

            if self.use_log_returns:
                # GBM with log returns
                # S[t+1] = S[t] * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*z)
                drift = (mu - 0.5 * sigma**2) * dt
                diffusion = sigma * np.sqrt(dt) * z
                paths[t] = paths[t - 1] * np.exp(drift + diffusion)
            else:
                # Simple returns (can produce negative prices)
                paths[t] = paths[t - 1] * (1 + mu * dt + sigma * np.sqrt(dt) * z)

        # Create DataFrame with forecast portion only (exclude initial price)
        forecast_start = self.prices.index[-1] + pd.Timedelta(days=1)
        forecast_index = pd.date_range(start=forecast_start, periods=self.forecast_days, freq="D")

        df = pd.DataFrame(paths[1:], index=forecast_index)
        df.index.name = "timestamp"

        return df

    def get_statistics(self, paths: pd.DataFrame, percentiles: List[float] = None) -> Dict:
        """
        Calculate summary statistics from simulation paths.

        Args:
            paths: DataFrame of simulation paths
            percentiles: List of percentiles to compute (0-1 range).
                        Defaults to [0.05, 0.25, 0.5, 0.75, 0.95]

        Returns:
            Dictionary with mean, median, percentile paths, and final price statistics
        """
        if percentiles is None:
            percentiles = [0.05, 0.25, 0.5, 0.75, 0.95]

        stats = {
            "mean_path": paths.mean(axis=1).tolist(),
            "median_path": paths.median(axis=1).tolist(),
            "final_price_mean": float(paths.iloc[-1].mean()),
            "final_price_median": float(paths.iloc[-1].median()),
            "final_price_std": float(paths.iloc[-1].std()),
        }

        # Compute percentiles dynamically
        for p in percentiles:
            percentile_key = f"percentile_{int(p * 100)}"
            stats[percentile_key] = paths.quantile(p, axis=1).tolist()

        return stats


class GARCHSimulator:
    """Stochastic price simulator using GARCH(1,1) for volatility modeling.

    This simulator models price evolution using GARCH volatility with configurable
    simulation method. The simulation method determines HOW we sample random paths
    (Monte Carlo, etc.), while GARCH defines WHAT stochastic process we're simulating.
    """

    def __init__(
        self,
        historical_prices: pd.Series,
        forecast_days: int,
        num_paths: int,
        dist: str = "normal",
        random_seed: Optional[int] = None,
        garch_params: Optional[Dict] = None,
        simulation_method: Optional[SimulationMethod] = None,
    ):
        """
        Initialize GARCH simulator.

        Args:
            historical_prices: Series of historical prices with datetime index
            forecast_days: Number of days to forecast
            num_paths: Number of simulation paths
            dist: Distribution for error terms ('normal')
            random_seed: Random seed for reproducibility (None for random)
            garch_params: Optional pre-fitted GARCH parameters (from load_garch_params)
                         If provided, skips GARCH fitting
            simulation_method: Simulation method to use (defaults to Monte Carlo)
        """
        self.prices = historical_prices
        self.forecast_days = forecast_days
        self.num_paths = num_paths
        self.dist = dist
        self.fitted_model = None
        self.garch_params = garch_params
        self.random_seed = random_seed
        self.simulation_method = simulation_method or get_simulation_method("monte_carlo")

        if garch_params is not None:
            # Using pre-fitted params - validate and store
            fitted_params = garch_params["fitted_params"]
            self.omega = fitted_params["omega"]
            self.alpha = fitted_params["alpha[1]"]
            self.beta = fitted_params["beta[1]"]
            self.dist = garch_params["distribution"]

            # Warn if non-stationary
            persistence = self.alpha + self.beta
            if persistence >= 1.0:
                import warnings

                warnings.warn(
                    f"Non-stationary GARCH model loaded (α+β = {persistence:.6f} >= 1.0). "
                    "Volatility forecasts may be unreliable.",
                    UserWarning,
                )
        else:
            # Need to fit GARCH - require sufficient data
            if len(self.prices) < 60:
                raise ValueError(
                    f"[ERROR] GARCH Model: Insufficient historical data for GARCH estimation\n"
                    f"  Got: {len(self.prices)} days\n"
                    f"  Need: At least 60 days (100+ recommended for stable estimates)\n"
                    f"  Fix: Increase date range in config OR switch to GBM model (mc.model: gbm)"
                )

            # Fit GARCH model to historical data
            self._fit_garch()

            # Extract params from fitted model
            params = self.fitted_model.params
            self.omega = float(params["omega"])
            self.alpha = float(params["alpha[1]"])
            self.beta = float(params["beta[1]"])

    @property
    def model_name(self) -> str:
        """Return model name for metadata."""
        return "garch"

    def model_parameters(self) -> Dict:
        """Return model parameters for metadata."""
        return {
            "stochastic_model": "garch",
            "simulation_method": self.simulation_method.name,
            "p": 1,
            "q": 1,
            "dist": self.dist,
            "fitted_params": {
                "omega": float(self.omega),
                "alpha[1]": float(self.alpha),
                "beta[1]": float(self.beta),
            },
            "params_source": "loaded" if self.garch_params is not None else "fitted",
        }

    def _fit_garch(self):
        """Fit GARCH(1,1) model to historical log returns."""
        try:
            # Calculate log returns
            log_returns = np.log(self.prices / self.prices.shift(1)).dropna()

            # Convert to percentage for better numerical stability
            returns_pct = log_returns * 100

            # Fit GARCH(1,1) model with Zero mean
            model = arch_model(returns_pct, vol="GARCH", p=1, q=1, dist=self.dist)
            self.fitted_model = model.fit(disp="off")

        except Exception as e:
            raise RuntimeError(
                f"[ERROR] GARCH Model: Parameter estimation failed\n"
                f"  Reason: {e}\n"
                f"  Fix: Check data quality (no NaNs, sufficient variance)\n"
                f"       OR switch to GBM model (mc.model: gbm)"
            ) from e

    def simulate(self) -> pd.DataFrame:
        """
        Run GARCH simulation using the configured simulation method.

        Returns:
            DataFrame with shape (forecast_days, num_paths)
            Each column represents one simulation path
            Index is datetime starting from last historical price date + 1 day
        """
        last_price = self.prices.iloc[-1]

        # Initialize paths matrix
        paths = np.zeros((self.forecast_days + 1, self.num_paths))
        paths[0] = last_price

        if self.garch_params is not None or self.fitted_model is None:
            # Use direct GARCH simulation with loaded params and configured method
            # Initial volatility estimate (use long-run variance if stationary)
            persistence = self.alpha + self.beta
            if persistence < 1.0:
                # Stationary: use long-run volatility
                sigma_0 = np.sqrt(self.omega / (1 - persistence))
            else:
                # Non-stationary: use historical volatility as fallback
                log_returns = np.log(self.prices / self.prices.shift(1)).dropna()
                sigma_0 = log_returns.std() * 100  # Convert to percentage

            # Generate random samples using the configured simulation method
            random_samples = self.simulation_method.generate_random_samples(
                num_steps=self.forecast_days, num_paths=self.num_paths, random_seed=self.random_seed
            )

            # Simulate each path (GARCH has path dependency, so we iterate over paths)
            for path_idx in range(self.num_paths):
                sigma_t = sigma_0  # Initial volatility

                for t in range(1, self.forecast_days + 1):
                    # Get standardized innovation from generated samples
                    z_t = random_samples[t - 1, path_idx]

                    # Generate return (in percentage)
                    return_pct = sigma_t * z_t

                    # Update volatility for next period (GARCH recursion)
                    # σ²_{t+1} = ω + α*ε²_t + β*σ²_t
                    sigma_t_squared = (
                        self.omega + self.alpha * (return_pct**2) + self.beta * (sigma_t**2)
                    )
                    sigma_t = np.sqrt(sigma_t_squared)

                    # Convert return to price (from percentage)
                    return_decimal = return_pct / 100
                    paths[t, path_idx] = paths[t - 1, path_idx] * np.exp(return_decimal)

        else:
            # Use fitted model's forecast method (backwards compatibility)
            for path_idx in range(self.num_paths):
                sim = self.fitted_model.forecast(horizon=self.forecast_days, method="simulation")
                simulated_returns = sim.simulations.values[0, :, 0] / 100  # Convert from percentage

                for t in range(1, self.forecast_days + 1):
                    paths[t, path_idx] = paths[t - 1, path_idx] * np.exp(simulated_returns[t - 1])

        # Create DataFrame with forecast portion only (exclude initial price)
        forecast_start = self.prices.index[-1] + pd.Timedelta(days=1)
        forecast_index = pd.date_range(start=forecast_start, periods=self.forecast_days, freq="D")

        df = pd.DataFrame(paths[1:], index=forecast_index)
        df.index.name = "timestamp"

        return df

    def get_statistics(self, paths: pd.DataFrame, percentiles: List[float] = None) -> Dict:
        """
        Calculate summary statistics from simulation paths.

        Args:
            paths: DataFrame of simulation paths
            percentiles: List of percentiles to compute (0-1 range).
                        Defaults to [0.05, 0.25, 0.5, 0.75, 0.95]

        Returns:
            Dictionary with mean, median, percentile paths, and final price statistics
        """
        if percentiles is None:
            percentiles = [0.05, 0.25, 0.5, 0.75, 0.95]

        stats = {
            "mean_path": paths.mean(axis=1).tolist(),
            "median_path": paths.median(axis=1).tolist(),
            "final_price_mean": float(paths.iloc[-1].mean()),
            "final_price_median": float(paths.iloc[-1].median()),
            "final_price_std": float(paths.iloc[-1].std()),
        }

        # Compute percentiles dynamically
        for p in percentiles:
            percentile_key = f"percentile_{int(p * 100)}"
            stats[percentile_key] = paths.quantile(p, axis=1).tolist()

        return stats


def create_simulator(
    model: str,
    historical_prices: pd.Series,
    forecast_days: int,
    num_paths: int,
    random_seed: Optional[int],
    simulation_method: Optional[str] = None,
    **model_params,
) -> Union[GBMSimulator, GARCHSimulator]:
    """
    Factory function to create appropriate simulator based on model type.

    Args:
        model: Model type ("gbm" or "garch")
        historical_prices: Series of historical prices
        forecast_days: Number of days to forecast
        num_paths: Number of simulation paths
        random_seed: Random seed for reproducibility
        simulation_method: Simulation method name (e.g., "monte_carlo")
                          If None, defaults to Monte Carlo
        **model_params: Model-specific parameters:
                       - For GBM: use_log_returns
                       - For GARCH: dist, garch_params (optional pre-fitted params)

    Returns:
        Simulator instance (GBMSimulator or GARCHSimulator)

    Raises:
        ValueError: If unknown model type is specified
    """
    # Get simulation method instance
    method = get_simulation_method(simulation_method or "monte_carlo")

    if model == "gbm":
        use_log_returns = model_params.get("use_log_returns", True)
        return GBMSimulator(
            historical_prices=historical_prices,
            forecast_days=forecast_days,
            num_paths=num_paths,
            use_log_returns=use_log_returns,
            random_seed=random_seed,
            simulation_method=method,
        )
    elif model == "garch":
        dist = model_params.get("dist", "normal")
        garch_params = model_params.get("garch_params", None)
        return GARCHSimulator(
            historical_prices=historical_prices,
            forecast_days=forecast_days,
            num_paths=num_paths,
            dist=dist,
            random_seed=random_seed,
            garch_params=garch_params,
            simulation_method=method,
        )
    else:
        raise ValueError(
            f"[ERROR] Unknown model type: '{model}'\n"
            f"  Supported models: 'gbm', 'garch'\n"
            f"  Fix: Set mc.model to either 'gbm' or 'garch' in config.yaml"
        )
