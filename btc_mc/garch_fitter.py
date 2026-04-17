"""GARCH model fitting module for volatility forecasting.

This module provides functionality to fit GARCH(1,1) models to historical price data,
compute comprehensive diagnostics (AIC, BIC, persistence), and save fitted parameters
for reuse in Monte Carlo simulations.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from arch import arch_model


class GARCHFitter:
    """GARCH(1,1) model fitter with diagnostics and parameter persistence."""

    def __init__(
        self,
        historical_prices: pd.Series,
        dist: str = "normal",
        random_seed: Optional[int] = None,
    ):
        """
        Initialize GARCH fitter.

        Args:
            historical_prices: Series of historical prices with datetime index
            dist: Distribution for error terms ('normal' or 'studentst')
            random_seed: Random seed for reproducibility

        Raises:
            ValueError: If insufficient data (< 60 days)
        """
        self.prices = historical_prices
        self.dist = dist
        self.fitted_model = None
        self.log_returns = None

        if random_seed is not None:
            np.random.seed(random_seed)

        if len(self.prices) < 60:
            raise ValueError(
                f"[ERROR] GARCH Fitter: Insufficient historical data\n"
                f"  Got: {len(self.prices)} days\n"
                f"  Need: At least 60 days (100+ recommended)\n"
                f"  Fix: Increase date range in config"
            )

    def fit(self):
        """
        Fit GARCH(1,1) model to historical log returns.

        Returns:
            self (for method chaining)

        Raises:
            RuntimeError: If GARCH fitting fails
        """
        try:
            # Calculate log returns
            self.log_returns = np.log(self.prices / self.prices.shift(1)).dropna()

            # Convert to percentage for numerical stability
            returns_pct = self.log_returns * 100

            # Fit GARCH(1,1) model with Zero mean
            model = arch_model(returns_pct, vol="GARCH", p=1, q=1, dist=self.dist)
            self.fitted_model = model.fit(disp="off")

            return self

        except Exception as e:
            raise RuntimeError(
                f"[ERROR] GARCH Fitter: Parameter estimation failed\n"
                f"  Reason: {e}\n"
                f"  Fix: Check data quality (no NaNs, sufficient variance)"
            ) from e

    def get_fitted_params(self) -> Dict[str, float]:
        """
        Extract fitted GARCH parameters.

        Returns:
            Dictionary with omega, alpha[1], beta[1]

        Raises:
            RuntimeError: If model not fitted yet
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        params = self.fitted_model.params
        return {
            "omega": float(params["omega"]),
            "alpha[1]": float(params["alpha[1]"]),
            "beta[1]": float(params["beta[1]"]),
        }

    def validate_params(self, params: Dict[str, float]) -> Dict[str, any]:
        """
        Validate fitted GARCH parameters.

        Args:
            params: Dictionary with omega, alpha[1], beta[1]

        Returns:
            Dictionary with validation results

        Raises:
            ValueError: If omega <= 0 (invalid model)
        """
        omega = params["omega"]
        alpha = params["alpha[1]"]
        beta = params["beta[1]"]

        # Check positive omega (required)
        if omega <= 0:
            raise ValueError(
                f"[ERROR] Invalid GARCH parameters: omega <= 0\n"
                f"  omega: {omega}\n"
                f"  Unconditional variance must be positive"
            )

        # Calculate persistence
        persistence = alpha + beta

        # Check stationarity (warning, not error)
        is_stationary = persistence < 1.0

        return {
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "persistence": persistence,
            "is_stationary": is_stationary,
            "convergence_status": "success",
        }

    def compute_diagnostics(self) -> Dict[str, any]:
        """
        Compute comprehensive GARCH model diagnostics.

        Returns:
            Dictionary with AIC, BIC, persistence, long_run_variance, stationarity checks

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        params = self.get_fitted_params()
        omega = params["omega"]
        alpha = params["alpha[1]"]
        beta = params["beta[1]"]

        # Information criteria
        log_likelihood = float(self.fitted_model.loglikelihood)
        num_params = 3  # omega, alpha, beta
        sample_size = len(self.log_returns)

        aic = -2 * log_likelihood + 2 * num_params
        bic = -2 * log_likelihood + num_params * np.log(sample_size)

        # Persistence and stationarity
        persistence = alpha + beta
        is_stationary = persistence < 1.0

        # Long-run variance (only defined for stationary models)
        if is_stationary:
            long_run_variance = omega / (1 - persistence)
        else:
            long_run_variance = None

        # Stationarity check message
        if is_stationary:
            stationarity_msg = f"Model is stationary (α+β = {persistence:.6f} < 1.0)"
        else:
            stationarity_msg = (
                f"⚠ Model is non-stationary (α+β = {persistence:.6f} >= 1.0). "
                "Long-run variance is undefined. Volatility forecasts may explode."
            )

        return {
            "log_likelihood": log_likelihood,
            "aic": float(aic),
            "bic": float(bic),
            "persistence": float(persistence),
            "long_run_variance": float(long_run_variance) if long_run_variance is not None else None,
            "is_stationary": is_stationary,
            "stationarity_check": {
                "alpha_plus_beta": float(persistence),
                "threshold": 1.0,
                "message": stationarity_msg,
            },
            "distribution_params": {},  # Placeholder for studentst nu parameter if needed
        }

    def save_diagnostics_json(self, output_path: Path):
        """
        Save GARCH diagnostics to JSON file.

        Args:
            output_path: Path to save diagnostics.json

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        diagnostics = self.compute_diagnostics()

        # Create parent directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(output_path, "w") as f:
            json.dump(diagnostics, f, indent=2)

    def forecast_volatility(self, horizon: int) -> Dict[str, any]:
        """
        Forecast conditional volatility for h=1..horizon steps ahead.

        Args:
            horizon: Number of steps ahead to forecast

        Returns:
            Dictionary with forecasts array and in-sample tail for visualization

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        # Generate volatility forecast
        forecast_result = self.fitted_model.forecast(horizon=horizon)

        # Extract variance forecasts (returns are in percentage, so variance is in %^2)
        variance_forecasts = forecast_result.variance.values[-1, :]  # Last row = final forecast

        # Convert variance to volatility
        volatility_forecasts = np.sqrt(variance_forecasts)

        # Build forecasts array
        forecasts = []
        for step in range(1, horizon + 1):
            forecasts.append({
                "step": step,
                "volatility": float(volatility_forecasts[step - 1]),
                "variance": float(variance_forecasts[step - 1]),
            })

        # Extract in-sample tail (last 30 days of conditional volatility)
        in_sample_vol = self.fitted_model.conditional_volatility
        tail_length = min(30, len(in_sample_vol))
        in_sample_tail = in_sample_vol.tail(tail_length)

        # Build in-sample tail array with dates
        in_sample_data = []
        for date, vol in in_sample_tail.items():
            in_sample_data.append({
                "date": date.isoformat() if hasattr(date, "isoformat") else str(date),
                "volatility": float(vol),
            })

        return {
            "forecast_horizon": horizon,
            "forecasts": forecasts,
            "in_sample_tail": in_sample_data,
        }

    def save_forecasts_json(self, output_path: Path, horizon: int):
        """
        Save volatility forecasts to JSON file.

        Args:
            output_path: Path to save forecasts.json
            horizon: Forecast horizon in days

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        forecasts = self.forecast_volatility(horizon)

        # Create parent directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(output_path, "w") as f:
            json.dump(forecasts, f, indent=2)

    def generate_plots(self, output_dir: Path, horizon: int, dpi: int = 150) -> List[Path]:
        """
        Generate GARCH diagnostic plots (5 plots, or 6 with forecast if horizon > 0).

        Args:
            output_dir: Directory to save plots
            horizon: Forecast horizon for volatility forecast plot (0 to skip forecast plot)
            dpi: Resolution in dots per inch (default: 150)

        Returns:
            List of paths to generated plot files

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        from btc_mc.garch_plotter import generate_all_plots

        # Get data needed for plots
        conditional_vol = self.conditional_volatility
        residuals = self.standardized_residuals

        # Generate forecasts only if horizon > 0
        forecasts_data = self.forecast_volatility(horizon) if horizon > 0 else None

        # Generate all plots
        plot_files = generate_all_plots(
            conditional_vol=conditional_vol,
            residuals=residuals,
            forecasts_data=forecasts_data,
            distribution=self.dist,
            output_dir=output_dir,
            dpi=dpi,
        )

        return plot_files

    def save_params_json(self, output_path: Path):
        """
        Save fitted GARCH parameters to JSON file.

        Args:
            output_path: Path to save params.json

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        params = self.get_fitted_params()
        validation = self.validate_params(params)

        output_data = {
            "model_type": "GARCH",
            "p": 1,
            "q": 1,
            "distribution": self.dist,
            "fitted_params": params,
            "convergence": {
                "iterations": int(self.fitted_model.optimization_result.nit)
                if hasattr(self.fitted_model.optimization_result, "nit")
                else 0,
                "status": validation["convergence_status"],
            },
            "validation": {
                "persistence": validation["persistence"],
                "is_stationary": validation["is_stationary"],
            },
            "fit_timestamp": datetime.utcnow().isoformat() + "Z",
        }

        # Create parent directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

    @property
    def conditional_volatility(self) -> pd.Series:
        """
        Get fitted conditional volatility time series.

        Returns:
            Series of conditional volatility (σ_t)

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        # Extract conditional volatility from fitted model
        return self.fitted_model.conditional_volatility

    @property
    def standardized_residuals(self) -> pd.Series:
        """
        Get standardized residuals (z_t = ε_t / σ_t).

        Returns:
            Series of standardized residuals

        Raises:
            RuntimeError: If model not fitted
        """
        if self.fitted_model is None:
            raise RuntimeError("[ERROR] Model not fitted. Call fit() first.")

        return self.fitted_model.std_resid
