"""Configuration loading and validation using Pydantic."""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class DateRangeConfig(BaseModel):
    """Date range configuration - use either lookback_days OR (start_date + end_date)."""

    lookback_days: Optional[int] = Field(None, gt=0)
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_date_format(cls, v: Optional[str]) -> Optional[str]:
        """Validate ISO date format."""
        if v:
            try:
                datetime.fromisoformat(v)
            except ValueError as e:
                raise ValueError(f"Invalid date format '{v}'. Use ISO format (YYYY-MM-DD).") from e
        return v

    @model_validator(mode="after")
    def validate_date_range(self):
        """Ensure either lookback_days OR (start_date AND end_date) is set."""
        has_lookback = self.lookback_days is not None
        has_explicit = self.start_date is not None and self.end_date is not None

        if has_lookback and has_explicit:
            raise ValueError(
                "Cannot set both lookback_days and (start_date + end_date). "
                "Use lookback_days for relative date range OR (start_date + end_date) for explicit range."
            )

        if not has_lookback and not has_explicit:
            raise ValueError(
                "Must specify date range using either lookback_days OR (start_date + end_date)."
            )

        return self


class IOConfig(BaseModel):
    """Input/output configuration."""

    input_mode: Literal["api", "file"] = "api"
    input_format: Literal["csv", "json"] = "json"
    output_format: Literal["csv", "json"] = "json"


class GARCHConfig(BaseModel):
    """GARCH(1,1) model configuration."""

    p: int = Field(default=1, description="GARCH lag order")
    q: int = Field(default=1, description="ARCH lag order")
    dist: Literal["normal", "studentst"] = "normal"
    min_data_points: int = Field(default=60, description="Minimum required data points")
    forecast_horizon: Optional[int] = Field(
        default=None,
        description="Volatility forecast horizon in days (None or 0 to skip forecasts)",
    )

    @field_validator("p", "q", "min_data_points")
    @classmethod
    def validate_positive(cls, v: int, info) -> int:
        """Validate positive values."""
        if v < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {v}")
        return v

    @field_validator("forecast_horizon")
    @classmethod
    def validate_forecast_horizon(cls, v: Optional[int]) -> Optional[int]:
        """Validate forecast_horizon (allow None or >= 0)."""
        if v is not None and v < 0:
            raise ValueError(f"forecast_horizon must be >= 0 or None, got {v}")
        return v


class MCConfig(BaseModel):
    """Monte Carlo simulation configuration."""

    model: Literal["gbm", "garch"] = "gbm"
    simulation_method: Literal["monte_carlo"] = Field(
        default="monte_carlo",
        description="Simulation method to use. Currently only 'monte_carlo' is supported.",
    )
    forecast_days: int = Field(gt=0)
    num_paths: int = Field(gt=0, le=1_000_000)
    random_seed: Optional[int] = None
    use_log_returns: bool = True
    percentiles: List[float] = Field(default=[0.05, 0.25, 0.5, 0.75, 0.95])
    simulation_interval: Optional[str] = Field(
        default=None,
        description="MC simulation step interval (e.g., '1d', '1h'). If None, uses global interval.",
    )

    @model_validator(mode="after")
    def validate_percentiles(self):
        """Validate percentile values are in range (0, 1)."""
        for p in self.percentiles:
            if not 0 < p < 1:
                raise ValueError(
                    f"Percentile {p} must be between 0 and 1 exclusive. " f"Valid range: (0, 1)"
                )
        return self


class PortfolioBoundsConfig(BaseModel):
    """Portfolio weight bounds configuration."""

    min: float = Field(default=0.0, ge=-1.0, le=1.0)
    max: float = Field(default=1.0, ge=-1.0, le=1.0)
    per_asset: Dict[str, Dict[str, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bounds(self):
        """Ensure min <= max."""
        if self.min > self.max:
            raise ValueError(
                f"[ERROR] Portfolio Config: bounds.min ({self.min}) must be <= bounds.max ({self.max})\n"
                f"  Fix: Set bounds.min <= bounds.max in portfolio config"
            )
        return self


class PortfolioConfig(BaseModel):
    """Portfolio risk analytics and optimization configuration."""

    # Run selection
    run_id: Optional[str] = Field(default=None, description="Run ID to analyze (None = latest)")

    # Return derivation
    return_method: Literal["horizon", "daily", "final"] = Field(
        default="horizon", description="Return calculation method"
    )
    return_type: Literal["log", "simple"] = Field(
        default="log", description="Log or simple returns"
    )

    # Risk metrics
    confidence_levels: List[float] = Field(
        default=[0.90, 0.95, 0.99], description="Confidence levels for VaR/CVaR"
    )

    # Optimization
    optimization_alpha: float = Field(
        default=0.95, gt=0, lt=1, description="CVaR confidence level for optimization"
    )

    # Strategy parameters
    target_return: float = Field(
        default=0.10, description="Target return for target-return strategy"
    )
    cvar_limit: float = Field(
        default=-0.15, description="CVaR limit for max-return strategy (negative = loss limit)"
    )

    # Constraints
    bounds: PortfolioBoundsConfig = Field(
        default_factory=PortfolioBoundsConfig, description="Portfolio weight bounds"
    )

    # Multi-asset
    add_cash: bool = Field(default=True, description="Add synthetic cash asset")
    risk_free_rate: float = Field(default=0.04, ge=0.0, description="Annual risk-free rate")

    # Output
    output_format: Literal["json", "csv"] = Field(
        default="json", description="Output format for weights/metrics"
    )
    num_frontier_points: int = Field(
        default=20, gt=1, le=100, description="Number of efficient frontier points"
    )

    @model_validator(mode="after")
    def validate_confidence_levels(self):
        """Validate confidence levels are in range (0, 1)."""
        for alpha in self.confidence_levels:
            if not 0 < alpha < 1:
                raise ValueError(
                    f"[ERROR] Portfolio Config: confidence_level {alpha} must be in range (0, 1)\n"
                    f"  Valid range: (0, 1) exclusive\n"
                    f"  Fix: Set confidence_levels to values between 0 and 1 in portfolio config"
                )
        return self


class ValidationDateRangeConfig(BaseModel):
    """Date range for validation period (explicit dates only)."""

    start_date: str
    end_date: str

    @field_validator("start_date", "end_date")
    @classmethod
    def validate_date_format(cls, v: str) -> str:
        """Validate ISO date format (YYYY-MM-DD)."""
        try:
            datetime.fromisoformat(v)
        except ValueError as e:
            raise ValueError(f"Invalid date format '{v}'. Use ISO format (YYYY-MM-DD).") from e
        return v


class ValidationConfig(BaseModel):
    """Configuration for forward risk validation."""

    data_source: Literal["binance", "csv"] = Field(
        default="binance",
        description="Data source for validation prices: 'binance' API or 'csv' file",
    )
    date_range: ValidationDateRangeConfig = Field(
        description="Validation period start and end dates"
    )
    csv_path: Optional[str] = Field(
        default=None, description="Path to CSV file (required if data_source='csv')"
    )
    time_anchor: Literal["open", "close"] = Field(
        default="close",
        description="Timestamp anchor: 'open' (candle open time) or 'close' (candle close time)",
    )
    price_field: Literal["open", "high", "low", "close"] = Field(
        default="close",
        description="Price field to use for returns calculation",
    )
    interval: str = Field(
        default="1d",
        description="Candle interval (e.g., '1d', '4h', '1h') - must match data source",
    )

    @model_validator(mode="after")
    def validate_csv_path(self):
        """Ensure csv_path is provided when data_source is 'csv'."""
        if self.data_source == "csv" and not self.csv_path:
            raise ValueError(
                "[ERROR] Validation Config: csv_path is required when data_source='csv'\n"
                "  Fix: Add 'csv_path: \"path/to/prices.csv\"' to validation config\n"
                "  Example:\n"
                "    validation:\n"
                "      data_source: csv\n"
                "      csv_path: data/validation_prices.csv"
            )
        return self


class AppConfig(BaseModel):
    """Root application configuration."""

    data_source: str = "binance"
    symbol: str
    interval: str
    timezone: str = "UTC"
    price_field: Literal["open", "high", "low", "close"] = "close"
    date_range: DateRangeConfig
    io: IOConfig
    mc: MCConfig
    garch: Optional[GARCHConfig] = None
    portfolio: Optional[PortfolioConfig] = None
    validation: Optional[ValidationConfig] = None

    @model_validator(mode="after")
    def validate_garch_config(self):
        """Auto-populate garch config with defaults when GARCH model is selected."""
        if self.mc.model == "garch" and self.garch is None:
            # Backwards compatibility: auto-populate garch section with defaults
            import warnings

            warnings.warn(
                "[INFO] Config: GARCH model selected without explicit garch configuration.\n"
                "  Auto-populating garch section with defaults (dist=normal, forecast_horizon=30).\n"
                "  For explicit control, add a 'garch:' section to config.yaml.",
                UserWarning,
            )
            self.garch = GARCHConfig()  # Use defaults
        return self


def load_config(path: str = "configs/config.yaml") -> AppConfig:
    """
    Load and validate configuration from YAML file.

    Args:
        path: Path to YAML config file

    Returns:
        Validated AppConfig instance

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML syntax is invalid
        pydantic.ValidationError: If config validation fails
    """
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"[ERROR] Config: Configuration file not found at '{path}'\n"
            f"  Expected: Valid config.yaml file\n"
            f"  Fix: Create config file or provide correct path with --config"
        )

    try:
        with open(config_path) as f:
            raw_config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(
            f"[ERROR] Config: Invalid YAML syntax in '{path}'\n"
            f"  Error: {e}\n"
            f"  Fix: Check YAML indentation, quotes, and colons"
        ) from e

    try:
        return AppConfig.model_validate(raw_config)
    except Exception as e:
        raise ValueError(
            f"[ERROR] Config: Configuration validation failed\n"
            f"  Error: {e}\n"
            f"  Fix: Check required fields and value constraints in config.yaml"
        ) from e
