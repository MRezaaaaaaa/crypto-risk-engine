"""Artifact management and persistence."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from btc_mc.utils import clean_numerical_noise


class ArtifactSaver:
    """Save simulation artifacts with run ID tracking."""

    def __init__(self, base_dir: str = "artifacts/runs", run_id: Optional[str] = None):
        """
        Initialize artifact saver.

        Args:
            base_dir: Base directory for saving artifacts
            run_id: Optional custom run ID (defaults to timestamp)
        """
        self.base_dir = Path(base_dir)
        self.run_id = run_id if run_id else datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.base_dir / self.run_id
        self.plots_dir = self.run_dir / "plots"

    def create_run_directory(self) -> Path:
        """
        Create directory for this run.

        Returns:
            Path to run directory

        Raises:
            OSError: If directory creation fails
        """
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            return self.run_dir
        except OSError as e:
            raise OSError(
                f"[ERROR] IO: Cannot create run directory\n"
                f"  Path: {self.run_dir}\n"
                f"  Error: {e}\n"
                f"  Fix: Check directory permissions or disk space"
            ) from e

    def create_plots_directory(self) -> Path:
        """
        Create plots subdirectory within run directory.

        Returns:
            Path to plots directory

        Raises:
            OSError: If directory creation fails
        """
        try:
            self.plots_dir.mkdir(parents=True, exist_ok=True)
            return self.plots_dir
        except OSError as e:
            raise OSError(
                f"[ERROR] IO: Cannot create plots directory\n"
                f"  Path: {self.plots_dir}\n"
                f"  Error: {e}\n"
                f"  Fix: Check directory permissions or disk space"
            ) from e

    def save_prices(self, df: pd.DataFrame, format: str) -> Path:
        """
        Save processed OHLC price data.

        Args:
            df: DataFrame with OHLC data
            format: Output format ('csv' or 'json')

        Returns:
            Path to saved file

        Raises:
            ValueError: If format is unsupported
            OSError: If file write fails
        """
        filepath = self.run_dir / f"prices.{format}"

        try:
            if format == "csv":
                df.to_csv(filepath, index=True)
            elif format == "json":
                df.to_json(filepath, orient="index", date_format="iso")
            else:
                raise ValueError(
                    f"[ERROR] IO: Unsupported output format '{format}'\n"
                    f"  Supported: csv, json\n"
                    f"  Fix: Set io.output_format to 'csv' or 'json' in config"
                )
            return filepath
        except OSError as e:
            raise OSError(
                f"[ERROR] IO: Cannot write to file\n"
                f"  Path: {filepath}\n"
                f"  Error: {e}\n"
                f"  Fix: Check directory permissions or disk space"
            ) from e

    def save_mc_paths(self, paths: pd.DataFrame, format: str) -> Path:
        """
        Save Monte Carlo simulation paths.

        Args:
            paths: DataFrame with simulation paths
            format: Output format ('csv' or 'json')

        Returns:
            Path to saved file

        Raises:
            ValueError: If format is unsupported
            OSError: If file write fails
        """
        filepath = self.run_dir / f"mc_paths.{format}"

        try:
            if format == "csv":
                paths.to_csv(filepath, index=True)
            elif format == "json":
                # Clean numerical noise before saving to JSON
                cleaned_paths = clean_numerical_noise(paths)
                cleaned_paths.to_json(filepath, orient="index", date_format="iso")
            else:
                raise ValueError(
                    f"[ERROR] IO: Unsupported output format '{format}'\n"
                    f"  Supported: csv, json\n"
                    f"  Fix: Set io.output_format to 'csv' or 'json' in config"
                )
            return filepath
        except OSError as e:
            raise OSError(
                f"[ERROR] IO: Cannot write to file\n"
                f"  Path: {filepath}\n"
                f"  Error: {e}\n"
                f"  Fix: Check directory permissions or disk space"
            ) from e

    def save_metadata(
        self,
        config: Dict,
        stats: Dict,
        fetch_timestamp: str,
        simulation_timestamp: str,
        model_info: Optional[Dict] = None,
        garch_run_id: Optional[str] = None,
    ) -> Path:
        """
        Save run metadata including exact config and timestamps.

        Args:
            config: Configuration dictionary used for this run
            stats: Summary statistics from simulation
            fetch_timestamp: When data was fetched (ISO format)
            simulation_timestamp: When simulation ran (ISO format)
            model_info: Optional model information (name and parameters)
            garch_run_id: Optional run ID from which GARCH params were loaded

        Returns:
            Path to metadata file

        Raises:
            OSError: If file write fails
        """
        filepath = self.run_dir / "meta.json"

        metadata = {
            "run_id": self.run_id,
            "config": config,
            "statistics": stats,
            "timestamps": {
                "fetch": fetch_timestamp,
                "simulation": simulation_timestamp,
                "saved": datetime.now().isoformat(),
            },
        }

        if model_info is not None:
            metadata["model"] = model_info

        if garch_run_id is not None:
            metadata["garch_run_id"] = garch_run_id

        # Clean numerical noise before saving
        cleaned_metadata = clean_numerical_noise(metadata)

        try:
            with open(filepath, "w") as f:
                json.dump(cleaned_metadata, f, indent=2)
            return filepath
        except OSError as e:
            raise OSError(
                f"[ERROR] IO: Cannot write metadata file\n"
                f"  Path: {filepath}\n"
                f"  Error: {e}\n"
                f"  Fix: Check directory permissions or disk space"
            ) from e
