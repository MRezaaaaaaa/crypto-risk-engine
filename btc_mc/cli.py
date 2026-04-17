"""Command-line interface for BTC Monte Carlo simulator."""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import click
import pandas as pd

from .config import load_config
from .fetcher import ExchangeFactory
from .io_handler import ArtifactSaver
from .plotter import compute_stats_from_paths, plot_all
from .simulator import create_simulator, load_garch_params
from .utils import clean_numerical_noise


def setup_logging(verbose: bool = False):
    """Configure logging for the application."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",  # Simple format for CLI
    )


@click.group()
def cli():
    """BTC Monte Carlo Simulator - Config-driven price forecasting."""
    pass


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="configs/config.yaml",
    help="Path to config YAML file",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.option("--plot", "-p", is_flag=True, help="Generate visualization plots")
def run(config: str, verbose: bool, plot: bool):
    """Run the full BTC fetch + Monte Carlo pipeline.

    [DEPRECATED] This command is maintained for backwards compatibility.

    For GARCH models, consider using the new two-step workflow:
      1. btc-mc garch fit --run-id <id>
      2. btc-mc mc simulate --run-id <id> [--garch-run-id <garch-id>]

    This allows reusing GARCH parameters across multiple MC simulations.
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    try:
        # 1. Load and validate config
        logger.info("Loading configuration...")
        cfg = load_config(config)

        # Show deprecation warning for GARCH model
        if cfg.mc.model == "garch":
            click.echo(
                "\n⚠ Deprecation Notice: Using legacy 'run' command with GARCH model\n"
                "  Consider migrating to the new two-step workflow:\n"
                "    1. btc-mc garch fit --run-id <id>        (fit once)\n"
                "    2. btc-mc mc simulate --run-id <id>      (simulate many times)\n"
                "  This allows reusing GARCH parameters across multiple MC runs.\n",
                err=True,
            )

        if verbose:
            logger.debug(f"  Symbol: {cfg.symbol}")
            logger.debug(f"  Interval: {cfg.interval}")
            logger.debug(f"  MC paths: {cfg.mc.num_paths}")

        # 2. Fetch BTC data
        logger.info(f"Fetching {cfg.symbol} data from {cfg.data_source}...")
        fetcher_class = ExchangeFactory.create(cfg.data_source, cfg.symbol, cfg.interval)

        # Calculate date range
        if cfg.date_range.lookback_days:
            end_time = datetime.now()
            start_time = end_time - timedelta(days=cfg.date_range.lookback_days)
        else:
            start_time = datetime.fromisoformat(cfg.date_range.start_date)
            end_time = datetime.fromisoformat(cfg.date_range.end_date)

        fetch_timestamp = datetime.now().isoformat()
        df = fetcher_class.fetch_ohlc(
            int(start_time.timestamp() * 1000), int(end_time.timestamp() * 1000)
        )

        if verbose:
            logger.debug(f"  Fetched {len(df)} candles")

        fetcher_class.validate_data(df)
        prices = df[cfg.price_field]

        if verbose:
            logger.debug(f"  Using {cfg.price_field} prices")
            logger.debug(f"  Price range: {prices.min():.2f} - {prices.max():.2f}")

        # 3. Run Monte Carlo simulation
        model_name = cfg.mc.model

        # Generate run ID for artifact tracking
        saver = ArtifactSaver()
        run_id = saver.run_id
        run_dir = saver.create_run_directory()

        # For GARCH model: fit GARCH first and save artifacts
        garch_run_id = None
        if model_name == "garch":
            logger.info("Fitting GARCH(1,1) model...")
            from btc_mc.garch_fitter import GARCHFitter

            fitter = GARCHFitter(
                historical_prices=prices,
                dist=cfg.garch.dist,
                random_seed=cfg.mc.random_seed,
            )
            fitter.fit()
            logger.info("✓ GARCH fitting complete")

            # Save GARCH artifacts to garch/ subdirectory
            garch_dir = run_dir / "garch"
            garch_dir.mkdir(parents=True, exist_ok=True)

            fitter.save_params_json(garch_dir / "params.json")
            fitter.save_diagnostics_json(garch_dir / "diagnostics.json")
            fitter.save_forecasts_json(
                garch_dir / "forecasts.json", horizon=cfg.garch.forecast_horizon
            )

            # Generate GARCH plots if --plot flag is used
            if plot:
                logger.info("Generating GARCH diagnostic plots...")
                plots_dir = garch_dir / "plots"
                fitter.generate_plots(
                    output_dir=plots_dir,
                    horizon=cfg.garch.forecast_horizon,
                    dpi=150,
                )

            # Load the fitted params for MC simulation
            simulation_interval = (
                cfg.mc.simulation_interval if cfg.mc.simulation_interval else cfg.interval
            )
            garch_params = load_garch_params(
                run_id,
                training_interval=cfg.interval,
                simulation_interval=simulation_interval,
            )
            garch_run_id = run_id  # Track that GARCH came from same run

        logger.info(
            f"Running Monte Carlo with {model_name.upper()} model ({cfg.mc.num_paths} paths, {cfg.mc.forecast_days} days)..."
        )

        # Prepare model-specific parameters
        model_params = {}
        if model_name == "gbm":
            model_params["use_log_returns"] = cfg.mc.use_log_returns
        elif model_name == "garch":
            model_params["dist"] = cfg.garch.dist
            model_params["garch_params"] = garch_params  # Use fitted params

        simulator = create_simulator(
            model=model_name,
            historical_prices=prices,
            forecast_days=cfg.mc.forecast_days,
            num_paths=cfg.mc.num_paths,
            random_seed=cfg.mc.random_seed,
            simulation_method=cfg.mc.simulation_method,
            **model_params,
        )

        simulation_timestamp = datetime.now().isoformat()
        mc_paths = simulator.simulate()
        stats = simulator.get_statistics(mc_paths, percentiles=cfg.mc.percentiles)

        if verbose:
            logger.debug(f"  Mean final price: {stats['final_price_mean']:.2f}")
            logger.debug(f"  Median final price: {stats['final_price_median']:.2f}")

        # 4. Save MC artifacts
        logger.info("Saving artifacts...")
        saver.save_prices(df, cfg.io.output_format)
        saver.save_mc_paths(mc_paths, cfg.io.output_format)

        # Prepare model information for metadata
        model_info = {
            "name": simulator.model_name,
            "parameters": simulator.model_parameters(),
        }

        saver.save_metadata(
            config=cfg.model_dump(),
            stats=stats,
            fetch_timestamp=fetch_timestamp,
            simulation_timestamp=simulation_timestamp,
            model_info=model_info,
            garch_run_id=garch_run_id,  # Track GARCH source if applicable
        )

        # 5. Generate MC plots (if requested)
        plot_files = []
        if plot and model_name != "garch":  # GARCH plots already generated
            logger.info("Generating visualization plots...")
            saver.create_plots_directory()
            plot_files = plot_all(
                historical_prices=prices,
                mc_paths=mc_paths,
                stats=stats,
                config=cfg.model_dump(),
                plots_dir=saver.plots_dir,
            )
            if verbose:
                logger.debug(f"  Created {len(plot_files)} plots")
        elif plot and model_name == "garch":
            # For GARCH, still generate MC plots
            logger.info("Generating MC visualization plots...")
            saver.create_plots_directory()
            plot_files = plot_all(
                historical_prices=prices,
                mc_paths=mc_paths,
                stats=stats,
                config=cfg.model_dump(),
                plots_dir=saver.plots_dir,
            )
            if verbose:
                logger.debug(f"  Created {len(plot_files)} MC plots")

        # 6. Success message
        click.echo(f"\n✓ Success! Results saved to: {run_dir}")
        if model_name == "garch":
            click.echo("  GARCH artifacts:")
            click.echo("    - garch/params.json")
            click.echo("    - garch/diagnostics.json")
            click.echo("    - garch/forecasts.json")
            if plot:
                click.echo("    - garch/plots/ (6 PNG files)")
            click.echo("  MC artifacts:")
            click.echo(f"    - prices.{cfg.io.output_format}")
            click.echo(f"    - mc_paths.{cfg.io.output_format}")
            click.echo("    - meta.json")
            if plot_files:
                click.echo(f"    - plots/ ({len(plot_files)} PNG files)")
        else:
            click.echo(f"  - prices.{cfg.io.output_format}")
            click.echo(f"  - mc_paths.{cfg.io.output_format}")
            click.echo("  - meta.json")
            if plot_files:
                click.echo(f"  - plots/ ({len(plot_files)} PNG files)")

    except Exception as e:
        click.echo(f"\n✗ Error: {e}", err=True)
        if verbose:
            import traceback

            traceback.print_exc()
        raise click.Abort()


@cli.command()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="configs/config.yaml",
    help="Path to config YAML file",
)
def validate(config: str):
    """Validate configuration file without running simulation."""
    try:
        cfg = load_config(config)
        click.echo("✓ Configuration is valid!")
        click.echo(f"  Symbol: {cfg.symbol}")
        click.echo(f"  Interval: {cfg.interval}")
        click.echo(f"  Forecast: {cfg.mc.forecast_days} days")
        click.echo(f"  Paths: {cfg.mc.num_paths}")
        click.echo(f"  Seed: {cfg.mc.random_seed if cfg.mc.random_seed else 'random'}")
    except Exception as e:
        click.echo(f"✗ Invalid configuration: {e}", err=True)
        raise click.Abort()


@cli.group()
def garch():
    """GARCH model fitting and diagnostics commands."""
    pass


@garch.command(name="fit")
@click.option(
    "--run-id",
    required=True,
    help="Run ID for organizing GARCH artifacts",
)
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="configs/config.yaml",
    help="Path to config YAML file",
)
@click.option(
    "--no-plots",
    is_flag=True,
    help="Skip diagnostic plot generation (faster fitting)",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def garch_fit(run_id: str, config: str, no_plots: bool, verbose: bool):
    """Fit GARCH(1,1) model to historical data and save parameters.

    This command fits a GARCH volatility model to historical BTC prices,
    validates the fitted parameters, and saves them as reusable artifacts
    for Monte Carlo simulation.

    \b
    Artifacts Created:
      - garch/params.json       Fitted GARCH parameters (ω, α, β)
      - garch/diagnostics.json  Model diagnostics (AIC, BIC, persistence)
      - garch/forecasts.json    Volatility forecasts (optional, if forecast_horizon set)
      - garch/plots/*.png       5-6 diagnostic plots (unless --no-plots)

    \b
    Examples:
        # Fit GARCH with all diagnostics
        btc-mc garch fit --run-id 20250101_120000

        # Skip plots for faster execution
        btc-mc garch fit --run-id 20250101_120000 --no-plots

        # Parameters only (no forecasts) - set forecast_horizon: null in config
        btc-mc garch fit --run-id params_only --config configs/garch_params_only.yaml
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    try:
        # 1. Load and validate config
        logger.info("Loading configuration...")
        cfg = load_config(config)

        if cfg.garch is None:
            click.echo(
                "✗ GARCH configuration required\n"
                "  Add 'garch:' section to config.yaml\n"
                "  Example:\n"
                "    garch:\n"
                "      dist: normal\n"
                "      forecast_horizon: 30",
                err=True,
            )
            raise click.Abort()

        if verbose:
            logger.debug(f"  Symbol: {cfg.symbol}")
            logger.debug(f"  Distribution: {cfg.garch.dist}")
            logger.debug(f"  Forecast horizon: {cfg.garch.forecast_horizon} days")

        # 2. Fetch historical data
        logger.info(f"Fetching {cfg.symbol} data from {cfg.data_source}...")
        fetcher_class = ExchangeFactory.create(cfg.data_source, cfg.symbol, cfg.interval)

        # Calculate date range
        if cfg.date_range.lookback_days:
            end_time = datetime.now()
            start_time = end_time - timedelta(days=cfg.date_range.lookback_days)
        else:
            start_time = datetime.fromisoformat(cfg.date_range.start_date)
            end_time = datetime.fromisoformat(cfg.date_range.end_date)

        df = fetcher_class.fetch_ohlc(
            int(start_time.timestamp() * 1000), int(end_time.timestamp() * 1000)
        )

        if verbose:
            logger.debug(f"  Fetched {len(df)} candles")

        fetcher_class.validate_data(df)
        prices = df[cfg.price_field]

        if verbose:
            logger.debug(f"  Using {cfg.price_field} prices")
            logger.debug(f"  Price range: {prices.min():.2f} - {prices.max():.2f}")

        # 3. Fit GARCH model
        logger.info("Fitting GARCH(1,1) model...")
        from btc_mc.garch_fitter import GARCHFitter

        fitter = GARCHFitter(
            historical_prices=prices,
            dist=cfg.garch.dist,
            random_seed=cfg.mc.random_seed,
        )

        fitter.fit()
        logger.info("✓ GARCH fitting complete")

        # Get fitted parameters
        params = fitter.get_fitted_params()
        validation = fitter.validate_params(params)

        if verbose:
            logger.debug(f"  omega: {params['omega']:.6f}")
            logger.debug(f"  alpha[1]: {params['alpha[1]']:.6f}")
            logger.debug(f"  beta[1]: {params['beta[1]']:.6f}")
            logger.debug(f"  Persistence (α+β): {validation['persistence']:.6f}")
            logger.debug(f"  Stationary: {validation['is_stationary']}")

        # Warn if non-stationary
        if not validation["is_stationary"]:
            click.echo(
                f"\n⚠ Warning: Non-stationary GARCH model detected\n"
                f"  Persistence (α+β) = {validation['persistence']:.6f} >= 1.0\n"
                f"  This may lead to explosive volatility forecasts.\n"
                f"  Consider: Increasing historical data range or checking data quality",
                err=True,
            )

        # 4. Create output directory
        output_dir = Path("artifacts/runs") / run_id / "garch"
        output_dir.mkdir(parents=True, exist_ok=True)

        # 5. Save parameters
        logger.info("Saving GARCH parameters...")
        params_file = output_dir / "params.json"
        fitter.save_params_json(params_file)

        if verbose:
            logger.debug(f"  Saved to: {params_file}")

        # 6. Compute and save diagnostics
        logger.info("Computing diagnostics...")
        diagnostics_file = output_dir / "diagnostics.json"
        fitter.save_diagnostics_json(diagnostics_file)

        if verbose:
            diagnostics = fitter.compute_diagnostics()
            logger.debug(f"  AIC: {diagnostics['aic']:.2f}")
            logger.debug(f"  BIC: {diagnostics['bic']:.2f}")
            logger.debug(f"  Log-likelihood: {diagnostics['log_likelihood']:.2f}")
            if diagnostics["long_run_variance"] is not None:
                logger.debug(f"  Long-run variance: {diagnostics['long_run_variance']:.6f}")

        # 7. Generate and save volatility forecasts (optional)
        forecasts_file = None
        if cfg.garch.forecast_horizon and cfg.garch.forecast_horizon > 0:
            logger.info("Generating volatility forecasts...")
            forecasts_file = output_dir / "forecasts.json"
            fitter.save_forecasts_json(forecasts_file, horizon=cfg.garch.forecast_horizon)

            if verbose:
                logger.debug(f"  Forecast horizon: {cfg.garch.forecast_horizon} days")
                logger.debug(f"  Saved to: {forecasts_file}")
        else:
            logger.info("Skipping volatility forecasts (forecast_horizon not set)")

        # 8. Generate diagnostic plots (unless --no-plots)
        plot_files = []
        if not no_plots:
            logger.info("Generating diagnostic plots...")
            plots_dir = output_dir / "plots"
            # Use forecast_horizon if set, otherwise skip forecast plot
            horizon = cfg.garch.forecast_horizon if cfg.garch.forecast_horizon else 0
            plot_files = fitter.generate_plots(
                output_dir=plots_dir,
                horizon=horizon,
                dpi=150,
            )
            if verbose:
                logger.debug(f"  Generated {len(plot_files)} plots")
                for pf in plot_files:
                    logger.debug(f"    - {pf.name}")

        # 9. Success message
        click.echo(f"\n✓ GARCH fitting complete! Artifacts saved to: {output_dir}")
        click.echo("  - params.json")
        click.echo("  - diagnostics.json")

        if forecasts_file:
            click.echo("  - forecasts.json")

        if plot_files:
            click.echo(f"  - plots/ ({len(plot_files)} PNG files)")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
            if verbose:
                import traceback

                traceback.print_exc()
        raise click.Abort()


@cli.group()
def mc():
    """Monte Carlo simulation commands (decoupled from GARCH fitting)."""
    pass


@mc.command(name="simulate")
@click.option(
    "--run-id",
    required=True,
    help="Run ID for saving MC simulation results",
)
@click.option(
    "--garch-run-id",
    default=None,
    help="Run ID to load GARCH params from (defaults to same as --run-id)",
)
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="configs/config.yaml",
    help="Path to config YAML file",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.option("--plot", "-p", is_flag=True, help="Generate visualization plots")
def mc_simulate(run_id: str, garch_run_id: str, config: str, verbose: bool, plot: bool):
    """Run Monte Carlo simulation using pre-fitted GARCH parameters.

    This command loads pre-fitted GARCH parameters from a previous run and
    uses them to generate Monte Carlo price paths. This enables efficient
    workflow: fit GARCH once, run MC simulations multiple times with
    different configurations.

    \b
    Workflow:
      1. Fit GARCH model:       btc-mc garch fit --run-id garch_20250101
      2. Run MC simulation:     btc-mc mc simulate --run-id mc_20250101 --garch-run-id garch_20250101
      3. Run more MC sims:      btc-mc mc simulate --run-id mc_20250102 --garch-run-id garch_20250101

    \b
    Artifacts Created:
      - mc_paths.json           Monte Carlo simulation paths
      - meta.json               Metadata including garch_run_id reference
      - plots/*.png             Visualization plots (if --plot flag used)

    \b
    Examples:
        # Use GARCH params from same run
        btc-mc mc simulate --run-id 20250101_120000

        # Reuse GARCH params from different run
        btc-mc mc simulate --run-id mc_v2 --garch-run-id garch_baseline

        # Generate plots alongside simulation
        btc-mc mc simulate --run-id 20250101_120000 --plot
    """
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    try:
        # 1. Load and validate config
        logger.info("Loading configuration...")
        cfg = load_config(config)

        if verbose:
            logger.debug(f"  Symbol: {cfg.symbol}")
            logger.debug(f"  MC paths: {cfg.mc.num_paths}")
            logger.debug(f"  Forecast days: {cfg.mc.forecast_days}")

        # Determine which run to load GARCH params from
        garch_source_run = garch_run_id if garch_run_id else run_id

        # Determine simulation interval (use mc.simulation_interval if set, else global interval)
        simulation_interval = (
            cfg.mc.simulation_interval if cfg.mc.simulation_interval else cfg.interval
        )

        # 2. Load pre-fitted GARCH parameters with interval scaling
        logger.info(f"Loading GARCH parameters from run '{garch_source_run}'...")
        garch_params = load_garch_params(
            garch_source_run,
            training_interval=cfg.interval,
            simulation_interval=simulation_interval,
        )

        if verbose:
            fitted = garch_params["fitted_params"]
            logger.debug(f"  omega: {fitted['omega']:.6f}")
            logger.debug(f"  alpha[1]: {fitted['alpha[1]']:.6f}")
            logger.debug(f"  beta[1]: {fitted['beta[1]']:.6f}")
            persistence = fitted["alpha[1]"] + fitted["beta[1]"]
            logger.debug(f"  Persistence (α+β): {persistence:.6f}")

            # Show interval scaling info if applied
            if "interval_scaling" in garch_params:
                scaling = garch_params["interval_scaling"]
                logger.debug("  Interval scaling applied:")
                logger.debug(f"    Training: {scaling['training_interval']}")
                logger.debug(f"    Simulation: {scaling['simulation_interval']}")
                logger.debug(f"    Time ratio: {scaling['time_ratio']:.4f}")
                logger.debug(f"    Original omega: {scaling['original_omega']:.6f}")
                logger.debug(f"    Scaled omega: {scaling['scaled_omega']:.6f}")

        # 3. Fetch historical data (needed for initial price)
        logger.info(f"Fetching {cfg.symbol} data from {cfg.data_source}...")
        fetcher_class = ExchangeFactory.create(cfg.data_source, cfg.symbol, cfg.interval)

        # Calculate date range
        if cfg.date_range.lookback_days:
            end_time = datetime.now()
            start_time = end_time - timedelta(days=cfg.date_range.lookback_days)
        else:
            start_time = datetime.fromisoformat(cfg.date_range.start_date)
            end_time = datetime.fromisoformat(cfg.date_range.end_date)

        fetch_timestamp = datetime.now().isoformat()
        df = fetcher_class.fetch_ohlc(
            int(start_time.timestamp() * 1000), int(end_time.timestamp() * 1000)
        )

        if verbose:
            logger.debug(f"  Fetched {len(df)} candles")

        fetcher_class.validate_data(df)
        prices = df[cfg.price_field]

        if verbose:
            logger.debug(f"  Using {cfg.price_field} prices")
            logger.debug(f"  Price range: {prices.min():.2f} - {prices.max():.2f}")

        # 4. Run Monte Carlo simulation with pre-fitted GARCH params
        logger.info(
            f"Running Monte Carlo with pre-fitted GARCH ({cfg.mc.num_paths} paths, {cfg.mc.forecast_days} days)..."
        )

        simulator = create_simulator(
            model="garch",
            historical_prices=prices,
            forecast_days=cfg.mc.forecast_days,
            num_paths=cfg.mc.num_paths,
            random_seed=cfg.mc.random_seed,
            simulation_method=cfg.mc.simulation_method,
            dist=garch_params["distribution"],
            garch_params=garch_params,
        )

        simulation_timestamp = datetime.now().isoformat()
        mc_paths = simulator.simulate()
        stats = simulator.get_statistics(mc_paths, percentiles=cfg.mc.percentiles)

        if verbose:
            logger.debug(f"  Mean final price: {stats['final_price_mean']:.2f}")
            logger.debug(f"  Median final price: {stats['final_price_median']:.2f}")

        # 5. Save artifacts
        logger.info("Saving artifacts...")
        saver = ArtifactSaver(run_id=run_id)
        run_dir = saver.create_run_directory()

        saver.save_prices(df, cfg.io.output_format)
        saver.save_mc_paths(mc_paths, cfg.io.output_format)

        # Prepare model information for metadata
        model_info = {
            "name": simulator.model_name,
            "parameters": simulator.model_parameters(),
        }

        # Save metadata with garch_run_id tracking
        saver.save_metadata(
            config=cfg.model_dump(),
            stats=stats,
            fetch_timestamp=fetch_timestamp,
            simulation_timestamp=simulation_timestamp,
            model_info=model_info,
            garch_run_id=garch_source_run,  # Track which GARCH run was used
        )

        # 6. Generate plots (if requested)
        plot_files = []
        if plot:
            logger.info("Generating visualization plots...")
            saver.create_plots_directory()
            plot_files = plot_all(
                historical_prices=prices,
                mc_paths=mc_paths,
                stats=stats,
                config=cfg.model_dump(),
                plots_dir=saver.plots_dir,
            )
            if verbose:
                logger.debug(f"  Created {len(plot_files)} plots")

        # 7. Success message
        click.echo(f"\n✓ Success! MC simulation results saved to: {run_dir}")
        click.echo(f"  - prices.{cfg.io.output_format}")
        click.echo(f"  - mc_paths.{cfg.io.output_format}")
        click.echo("  - meta.json")
        click.echo(f"  - GARCH params loaded from: {garch_source_run}")
        if plot_files:
            click.echo(f"  - plots/ ({len(plot_files)} PNG files)")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
            if verbose:
                import traceback

                traceback.print_exc()
        raise click.Abort()


@cli.command()
@click.argument("run_id")
@click.option(
    "--base-dir",
    type=click.Path(),
    default="artifacts/runs",
    help="Base directory for run artifacts",
)
def plot(run_id: str, base_dir: str):
    """Generate visualization plots from existing run artifacts."""
    try:
        # 1. Locate run directory
        run_dir = Path(base_dir) / run_id
        if not run_dir.exists():
            click.echo(f"✗ Error: Run '{run_id}' not found", err=True)
            click.echo(f"  Checked: {run_dir}", err=True)
            click.echo(f"  Available runs in {base_dir}:", err=True)
            base_path = Path(base_dir)
            if base_path.exists():
                runs = sorted([d.name for d in base_path.iterdir() if d.is_dir()])
                for r in runs[:10]:  # Show max 10
                    click.echo(f"    - {r}", err=True)
                if len(runs) > 10:
                    click.echo(f"    ... and {len(runs) - 10} more", err=True)
            raise click.Abort()

        # 2. Check for required artifacts
        meta_file = run_dir / "meta.json"
        if not meta_file.exists():
            click.echo(f"✗ Error: Missing meta.json in run '{run_id}'", err=True)
            click.echo("  Required files: prices.*, mc_paths.*, meta.json", err=True)
            raise click.Abort()

        # 3. Load metadata to determine format
        with open(meta_file) as f:
            metadata = json.load(f)

        config = metadata["config"]
        stats = metadata["statistics"]
        output_format = config.get("io", {}).get("output_format", "json")

        # 4. Load artifacts
        click.echo(f"Loading artifacts from run '{run_id}'...")

        prices_file = run_dir / f"prices.{output_format}"
        mc_paths_file = run_dir / f"mc_paths.{output_format}"

        if not prices_file.exists() or not mc_paths_file.exists():
            click.echo(f"✗ Error: Missing artifact files in run '{run_id}'", err=True)
            click.echo("  Required files:", err=True)
            click.echo(f"    - prices.{output_format}", err=True)
            click.echo(f"    - mc_paths.{output_format}", err=True)
            click.echo("    - meta.json", err=True)
            raise click.Abort()

        # Load prices
        if output_format == "json":
            prices_df = pd.read_json(prices_file, orient="index")
            mc_paths_df = pd.read_json(mc_paths_file, orient="index")
        else:  # csv
            prices_df = pd.read_csv(prices_file, index_col=0, parse_dates=True)
            mc_paths_df = pd.read_csv(mc_paths_file, index_col=0, parse_dates=True)

        price_field = config.get("price_field", "close")
        historical_prices = prices_df[price_field]

        # 5. Check for missing statistics and compute if needed
        required_percentiles = ["percentile_25", "percentile_50", "percentile_75"]
        missing = [k for k in required_percentiles if k not in stats]

        if missing:
            click.echo(
                "ℹ Computing missing statistics from mc_paths.json for backward compatibility"
            )
            computed_stats = compute_stats_from_paths(mc_paths_df)
            # Merge only missing keys
            for key in missing:
                if key in computed_stats:
                    stats[key] = computed_stats[key]

        # 6. Generate plots
        click.echo("Generating visualization plots...")
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        plot_files = plot_all(
            historical_prices=historical_prices,
            mc_paths=mc_paths_df,
            stats=stats,
            config=config,
            plots_dir=plots_dir,
        )

        # 7. Success message
        click.echo(f"\n✓ Success! Generated {len(plot_files)} plots:")
        for pf in plot_files:
            click.echo(f"  - {pf.name}")
        click.echo(f"\nPlots saved to: {plots_dir}")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
        raise click.Abort()


@cli.group()
def portfolio():
    """Portfolio risk analytics and optimization commands."""
    pass


@portfolio.command(name="validate")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="configs/config.yaml",
    help="Path to config YAML file",
)
def portfolio_validate(config: str):
    """Validate portfolio configuration."""
    try:
        cfg = load_config(config)

        if cfg.portfolio is None:
            click.echo(
                "✗ Portfolio configuration not found in config.yaml\n"
                "  Add 'portfolio:' section to enable portfolio analytics\n"
                "  See documentation for portfolio configuration options",
                err=True,
            )
            raise click.Abort()

        click.echo("✓ Portfolio configuration is valid!")
        click.echo(f"  Add cash: {cfg.portfolio.add_cash}")
        click.echo(f"  Risk-free rate: {cfg.portfolio.risk_free_rate:.2%}")
        click.echo(f"  Optimization alpha: {cfg.portfolio.optimization_alpha}")
        click.echo(f"  Confidence levels: {cfg.portfolio.confidence_levels}")
        click.echo(f"  Bounds: [{cfg.portfolio.bounds.min}, {cfg.portfolio.bounds.max}]")
        click.echo(f"  Target return: {cfg.portfolio.target_return:.2%}")

    except Exception as e:
        click.echo(f"✗ Portfolio configuration error: {e}", err=True)
        raise click.Abort()


@portfolio.command(name="analyze")
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True),
    default="configs/config.yaml",
    help="Path to config YAML file",
)
@click.option(
    "--run-id",
    type=str,
    default=None,
    help="Run ID to analyze (default: latest run)",
)
def portfolio_analyze(config: str, run_id: str):
    """Run full portfolio analysis pipeline (metrics + optimization + frontier)."""
    from btc_mc.portfolio.artifact_loader import load_run
    from btc_mc.portfolio.frontier import generate_frontier
    from btc_mc.portfolio.optimizer import optimize_min_cvar, optimize_target_return
    from btc_mc.portfolio.returns import add_cash_asset, create_scenario_returns, derive_returns
    from btc_mc.portfolio.risk_metrics import compute_metrics

    try:
        # Load config
        cfg = load_config(config)
        if cfg.portfolio is None:
            click.echo(
                "✗ Portfolio configuration required. Add 'portfolio:' section to config.yaml",
                err=True,
            )
            raise click.Abort()

        port_cfg = cfg.portfolio

        # Load MC artifacts
        click.echo(f"Loading MC artifacts{f' (run: {run_id})' if run_id else ' (latest run)'}...")
        run_data = load_run(run_id=run_id)
        click.echo(f"✓ Loaded run: {run_data.run_id}")
        click.echo(
            f"  MC paths: {run_data.mc_paths.shape[0]} paths x {run_data.mc_paths.shape[1]} days"
        )

        # Derive returns
        click.echo("\nDeriving scenario returns...")
        btc_returns = derive_returns(
            run_data.mc_paths,
            method=port_cfg.return_method,
            return_type=port_cfg.return_type,
        )

        # Add cash if configured
        if port_cfg.add_cash:
            forecast_days = run_data.meta["config"]["mc"]["forecast_days"]
            scenarios, asset_names = add_cash_asset(
                btc_returns,
                risk_free_rate=port_cfg.risk_free_rate,
                forecast_days=forecast_days,
            )
            click.echo(f"✓ Created scenarios: {len(asset_names)} assets ({', '.join(asset_names)})")
        else:
            scenarios = btc_returns.reshape(-1, 1)
            asset_names = ["BTC"]
            click.echo("✓ Created scenarios: 1 asset (BTC only)")

        scenario_returns = create_scenario_returns(scenarios, asset_names)

        # Compute risk metrics for equal-weighted portfolio
        click.echo("\nComputing risk metrics...")
        equal_weights = scenario_returns.scenarios.mean(axis=0)
        equal_weights = equal_weights / equal_weights.sum()
        equal_portfolio_returns = scenario_returns.scenarios @ equal_weights
        metrics = compute_metrics(equal_portfolio_returns, port_cfg.confidence_levels)
        click.echo("✓ Equal-weighted portfolio:")
        click.echo(f"  Expected Return: {clean_numerical_noise(metrics.expected_return):.4f}")
        click.echo(f"  Volatility: {clean_numerical_noise(metrics.volatility):.4f}")
        for alpha in port_cfg.confidence_levels:
            click.echo(f"  VaR({alpha}): {clean_numerical_noise(metrics.var[alpha]):.4f}")
            click.echo(f"  CVaR({alpha}): {clean_numerical_noise(metrics.cvar[alpha]):.4f}")

        # Run optimizations with fault tolerance
        click.echo("\nRunning portfolio optimizations...")
        bounds_dict = {"min": port_cfg.bounds.min, "max": port_cfg.bounds.max}

        # Track strategy results and errors
        strategy_results = {}

        # Min-CVaR
        click.echo("  - Min-CVaR strategy...")
        result_min = None
        min_cvar_error = None
        try:
            result_min = optimize_min_cvar(
                scenario_returns.scenarios,
                scenario_returns.probabilities,
                alpha=port_cfg.optimization_alpha,
                bounds=bounds_dict,
            )
            click.echo(
                f"    Weights: {', '.join(f'{name}={clean_numerical_noise(w):.2%}' for name, w in zip(asset_names, result_min.weights))}"
            )
            click.echo(
                f"    Expected Return: {clean_numerical_noise(result_min.expected_return):.4f}"
            )
            click.echo(
                f"    CVaR (loss): {clean_numerical_noise(result_min.cvar_loss):.4f}, CVaR (return): {clean_numerical_noise(result_min.cvar_return):.4f}"
            )
            click.echo("    Status: ✓ SUCCESS")
            strategy_results["min_cvar"] = {"status": "success", "result": result_min}
        except ValueError as e:
            if "INFEASIBLE" in str(e):
                min_cvar_error = "Problem is INFEASIBLE (constraints too strict)"
                click.echo("    Status: ✗ FAILED (INFEASIBLE)")
                click.echo("    Fix: This typically means the data has extreme volatility")
            else:
                min_cvar_error = str(e)[:100]
                click.echo(f"    Status: ✗ FAILED - {min_cvar_error}")
            strategy_results["min_cvar"] = {"status": "failed", "error": min_cvar_error}
        except Exception as e:
            min_cvar_error = str(e)[:100]
            click.echo(f"    Status: ✗ FAILED - {min_cvar_error}")
            strategy_results["min_cvar"] = {"status": "failed", "error": min_cvar_error}

        # Target-Return
        click.echo("  - Target-Return strategy...")
        result_target = None
        target_return_error = None
        try:
            result_target = optimize_target_return(
                scenario_returns.scenarios,
                scenario_returns.probabilities,
                alpha=port_cfg.optimization_alpha,
                bounds=bounds_dict,
                target_return=port_cfg.target_return,
            )
            click.echo(
                f"    Weights: {', '.join(f'{name}={clean_numerical_noise(w):.2%}' for name, w in zip(asset_names, result_target.weights))}"
            )
            click.echo(
                f"    Expected Return: {clean_numerical_noise(result_target.expected_return):.4f}"
            )
            click.echo(
                f"    CVaR (loss): {clean_numerical_noise(result_target.cvar_loss):.4f}, CVaR (return): {clean_numerical_noise(result_target.cvar_return):.4f}"
            )
            click.echo("    Status: ✓ SUCCESS")
            strategy_results["target_return"] = {"status": "success", "result": result_target}
        except ValueError as e:
            if "INFEASIBLE" in str(e):
                target_return_error = (
                    f"Target return {port_cfg.target_return:.4f} is too high for this data"
                )
                click.echo("    Status: ✗ FAILED (INFEASIBLE)")
                click.echo(f"    Note: Target return {port_cfg.target_return:.4f} may be too high")
                click.echo("    Fix: Lower target_return in config or relax constraints")
            else:
                target_return_error = str(e)[:100]
                click.echo(f"    Status: ✗ FAILED - {target_return_error}")
            strategy_results["target_return"] = {"status": "failed", "error": target_return_error}
        except Exception as e:
            target_return_error = str(e)[:100]
            click.echo(f"    Status: ✗ FAILED - {target_return_error}")
            strategy_results["target_return"] = {"status": "failed", "error": target_return_error}

        # Max-Return (may be infeasible)
        click.echo("  - Max-Return strategy...")
        result_max = None
        max_return_error = None
        try:
            from btc_mc.portfolio.optimizer import optimize_max_return

            result_max = optimize_max_return(
                scenario_returns.scenarios,
                scenario_returns.probabilities,
                alpha=port_cfg.optimization_alpha,
                bounds=bounds_dict,
                cvar_limit=port_cfg.cvar_limit,
            )
            click.echo(
                f"    Weights: {', '.join(f'{name}={clean_numerical_noise(w):.2%}' for name, w in zip(asset_names, result_max.weights))}"
            )
            click.echo(
                f"    Expected Return: {clean_numerical_noise(result_max.expected_return):.4f}"
            )
            click.echo(
                f"    CVaR (loss): {clean_numerical_noise(result_max.cvar_loss):.4f}, CVaR (return): {clean_numerical_noise(result_max.cvar_return):.4f}"
            )
            click.echo("    Status: ✓ SUCCESS")
            strategy_results["max_return"] = {"status": "success", "result": result_max}
        except ValueError as e:
            if "INFEASIBLE" in str(e):
                max_return_error = f"CVaR limit {port_cfg.cvar_limit:.4f} is too strict"
                click.echo("    Status: ✗ FAILED (INFEASIBLE)")
                click.echo(
                    f"    Note: CVaR limit {port_cfg.cvar_limit:.4f} may be too strict for this data"
                )
                click.echo(
                    "    Fix: Relax cvar_limit (less negative) or use Target-Return strategy"
                )
            else:
                max_return_error = str(e)[:100]
                click.echo(f"    Status: ✗ FAILED - {max_return_error}")
            strategy_results["max_return"] = {"status": "failed", "error": max_return_error}
        except Exception as e:
            max_return_error = str(e)[:100]
            click.echo(f"    Status: ✗ FAILED - {max_return_error}")
            strategy_results["max_return"] = {"status": "failed", "error": max_return_error}

        # Generate efficient frontier
        click.echo(f"\nGenerating efficient frontier ({port_cfg.num_frontier_points} points)...")
        frontier = generate_frontier(
            scenario_returns.scenarios,
            scenario_returns.probabilities,
            alpha=port_cfg.optimization_alpha,
            bounds=bounds_dict,
            num_points=port_cfg.num_frontier_points,
        )
        click.echo(f"✓ Generated {len(frontier)} frontier points")
        click.echo(
            f"  Return range: [{frontier[0].expected_return:.4f}, {frontier[-1].expected_return:.4f}]"
        )
        click.echo(
            f"  CVaR (loss) range: [{frontier[0].cvar_loss:.4f}, {frontier[-1].cvar_loss:.4f}]"
        )
        click.echo(
            f"  CVaR (return) range: [{frontier[0].cvar_return:.4f}, {frontier[-1].cvar_return:.4f}]"
        )

        # Save results
        output_dir = run_data.run_dir / "portfolio"
        output_dir.mkdir(exist_ok=True)

        # Compute comprehensive metrics for each strategy
        def compute_strategy_metrics(weights):
            """Compute VaR/CVaR at all confidence levels plus volatility for given weights."""
            portfolio_returns = scenario_returns.scenarios @ weights
            strategy_metrics = compute_metrics(portfolio_returns, port_cfg.confidence_levels)
            return {
                "var_all_levels": {
                    float(alpha): float(v) for alpha, v in strategy_metrics.var.items()
                },
                "cvar_all_levels": {
                    float(alpha): float(c) for alpha, c in strategy_metrics.cvar.items()
                },
                "volatility": float(strategy_metrics.volatility),
            }

        # Save optimization results as JSON
        import json
        from datetime import datetime

        results = {
            "run_id": run_data.run_id,
            "configuration": {
                "confidence_levels": [float(cl) for cl in port_cfg.confidence_levels],
                "optimization_alpha": float(port_cfg.optimization_alpha),
                "return_method": port_cfg.return_method,
                "return_type": port_cfg.return_type,
                "risk_free_rate": float(port_cfg.risk_free_rate) if port_cfg.add_cash else None,
                "target_return": float(port_cfg.target_return),
                "bounds": {"min": float(port_cfg.bounds.min), "max": float(port_cfg.bounds.max)},
                "cvar_limit": float(port_cfg.cvar_limit),
                "num_frontier_points": port_cfg.num_frontier_points,
            },
            "asset_names": asset_names,
            "frontier": [
                {
                    "expected_return": float(p.expected_return),
                    "cvar_loss": float(p.cvar_loss),
                    "cvar_return": float(p.cvar_return),
                    "cvar": float(p.cvar),  # Backward compatibility
                    "weights": {name: float(w) for name, w in zip(asset_names, p.weights)},
                }
                for p in frontier
            ],
        }

        # Add strategies based on success/failure
        if result_min is not None:
            results["min_cvar_strategy"] = {
                "weights": {name: float(w) for name, w in zip(asset_names, result_min.weights)},
                "expected_return": float(result_min.expected_return),
                "cvar_loss": float(result_min.cvar_loss),
                "cvar_return": float(result_min.cvar_return),
                "cvar": float(result_min.cvar),  # Backward compatibility
                **compute_strategy_metrics(result_min.weights),
            }
        else:
            results["min_cvar_strategy"] = {
                "status": "failed",
                "error": min_cvar_error,
            }

        if result_target is not None:
            results["target_return_strategy"] = {
                "weights": {name: float(w) for name, w in zip(asset_names, result_target.weights)},
                "expected_return": float(result_target.expected_return),
                "cvar_loss": float(result_target.cvar_loss),
                "cvar_return": float(result_target.cvar_return),
                "cvar": float(result_target.cvar),  # Backward compatibility
                "target": float(port_cfg.target_return),
                **compute_strategy_metrics(result_target.weights),
            }
        else:
            results["target_return_strategy"] = {
                "status": "failed",
                "error": target_return_error,
                "target": float(port_cfg.target_return),
            }

        # Add max-return strategy if successful
        if result_max is not None:
            results["max_return_strategy"] = {
                "weights": {name: float(w) for name, w in zip(asset_names, result_max.weights)},
                "expected_return": float(result_max.expected_return),
                "cvar_loss": float(result_max.cvar_loss),
                "cvar_return": float(result_max.cvar_return),
                "cvar": float(result_max.cvar),  # Backward compatibility
                "cvar_limit": float(port_cfg.cvar_limit),
                **compute_strategy_metrics(result_max.weights),
            }
        else:
            results["max_return_strategy"] = {
                "status": "failed",
                "error": max_return_error,
                "cvar_limit": float(port_cfg.cvar_limit),
            }

        results_file = output_dir / "analysis_results.json"
        with open(results_file, "w") as f:
            json.dump(clean_numerical_noise(results), f, indent=2)

        # Generate consolidated metadata file
        successful_strategies = [k for k, v in strategy_results.items() if v["status"] == "success"]
        failed_strategies = [k for k, v in strategy_results.items() if v["status"] == "failed"]

        meta_data = {
            "run_id": run_data.run_id,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "configuration": {
                "mc_run_id": run_data.run_id,
                "num_paths": run_data.mc_paths.shape[0],
                "forecast_days": run_data.meta["config"]["mc"]["forecast_days"],
                "optimization_alpha": float(port_cfg.optimization_alpha),
                "confidence_levels": [float(cl) for cl in port_cfg.confidence_levels],
                "return_method": port_cfg.return_method,
                "return_type": port_cfg.return_type,
                "target_return": float(port_cfg.target_return),
                "cvar_limit": float(port_cfg.cvar_limit),
            },
            "assets": {
                "asset_names": asset_names,
                "num_assets": len(asset_names),
                "includes_cash": "cash" in [n.lower() for n in asset_names],
            },
            "strategy_status": {
                "successful": successful_strategies,
                "failed": failed_strategies,
                "total": 3,
                "success_count": len(successful_strategies),
            },
            "strategies": {},
        }

        # Add metrics for each successful strategy
        for strategy_name, strategy_data in strategy_results.items():
            if strategy_data["status"] == "success":
                result = strategy_data["result"]
                meta_data["strategies"][strategy_name] = {
                    "status": "success",
                    "expected_return": float(result.expected_return),
                    "cvar_loss": float(result.cvar_loss),
                    "cvar_return": float(result.cvar_return),
                    "weights": {name: float(w) for name, w in zip(asset_names, result.weights)},
                }
            else:
                meta_data["strategies"][strategy_name] = {
                    "status": "failed",
                    "error": strategy_data["error"],
                }

        # Add summary statistics if at least one strategy succeeded
        if successful_strategies:
            returns = [
                float(strategy_results[s]["result"].expected_return) for s in successful_strategies
            ]
            cvars = [float(strategy_results[s]["result"].cvar_loss) for s in successful_strategies]
            meta_data["summary"] = {
                "expected_return_range": [min(returns), max(returns)],
                "cvar_loss_range": [min(cvars), max(cvars)],
                "frontier_points": len(frontier),
            }

        meta_file = output_dir / "meta.json"
        with open(meta_file, "w") as f:
            json.dump(clean_numerical_noise(meta_data), f, indent=2)

        # Save standardized optimization artifacts for backtesting
        # Create optimization subdirectory
        optimization_dir = output_dir / "optimization"
        optimization_dir.mkdir(exist_ok=True)

        # Helper function to save strategy weights and metrics
        def save_strategy_artifacts(strategy_name, result, target_value=None):
            """Save optimal_weights.json and risk_metrics.json for a strategy."""
            from datetime import datetime

            # Extract asset symbols (exclude 'cash' for price fetching)
            asset_symbols = [name for name in asset_names if name.lower() != "cash"]

            # Prepare weights dict
            weights_dict = {name: float(w) for name, w in zip(asset_names, result.weights)}

            # Prepare optimal_weights.json
            weights_data = {
                "metadata": {
                    "strategy": strategy_name,
                    "created_at": datetime.utcnow().isoformat() + "Z",
                    "mc_run_id": run_data.run_id,
                    "optimization_alpha": float(port_cfg.optimization_alpha),
                    "num_assets": len(asset_names),
                },
                "weights": weights_dict,
                "asset_symbols": asset_symbols,
                "includes_cash": "cash" in [n.lower() for n in asset_names],
            }

            if target_value is not None:
                weights_data["metadata"]["target_value"] = float(target_value)

            # Save weights (clean numerical noise before saving)
            weights_file = optimization_dir / f"optimal_weights_{strategy_name}.json"
            with open(weights_file, "w") as f:
                json.dump(clean_numerical_noise(weights_data), f, indent=2)

            # Compute full metrics for this strategy
            strategy_portfolio_returns = scenario_returns.scenarios @ result.weights
            strategy_full_metrics = compute_metrics(
                strategy_portfolio_returns, port_cfg.confidence_levels
            )

            # Prepare risk_metrics.json (predicted metrics for comparison)
            metrics_data = {
                "metadata": {
                    "strategy": strategy_name,
                    "created_at": datetime.utcnow().isoformat() + "Z",
                    "confidence_levels": [float(cl) for cl in port_cfg.confidence_levels],
                },
                "optimal_portfolio": {
                    "expected_return": float(result.expected_return),
                    "volatility": float(strategy_full_metrics.volatility),
                    "sharpe_ratio": float(
                        (result.expected_return - port_cfg.risk_free_rate)
                        / strategy_full_metrics.volatility
                        if strategy_full_metrics.volatility > 0
                        else 0
                    ),
                },
            }

            # Add VaR/CVaR at all confidence levels
            for alpha in port_cfg.confidence_levels:
                metrics_data["optimal_portfolio"][f"var_{int(alpha * 100)}"] = float(
                    strategy_full_metrics.var[alpha]
                )
                metrics_data["optimal_portfolio"][f"cvar_{int(alpha * 100)}"] = float(
                    strategy_full_metrics.cvar[alpha]
                )

            # Save metrics (clean numerical noise before saving)
            metrics_file = optimization_dir / f"risk_metrics_{strategy_name}.json"
            with open(metrics_file, "w") as f:
                json.dump(clean_numerical_noise(metrics_data), f, indent=2)

        # Save artifacts for each successful strategy
        if result_min is not None:
            save_strategy_artifacts("min_cvar", result_min)

        if result_target is not None:
            save_strategy_artifacts("target_return", result_target, port_cfg.target_return)

        if result_max is not None:
            save_strategy_artifacts("max_return", result_max, port_cfg.cvar_limit)

        # Summary
        click.echo("\n✓ Portfolio analysis complete!")
        click.echo(f"  Results saved to: {results_file}")
        click.echo(f"  Metadata saved to: {meta_file}")
        click.echo(f"  Optimization artifacts: {optimization_dir}")
        click.echo("\n  Strategies:")
        click.echo(f"    Successful: {len(successful_strategies)}/3")
        if successful_strategies:
            click.echo(f"    ✓ {', '.join(successful_strategies)}")
        if failed_strategies:
            click.echo(f"    ✗ {', '.join(failed_strategies)}")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
        raise click.Abort()


@portfolio.command(name="validate-forward")
@click.argument("run_id", type=str)
@click.option(
    "--config",
    type=click.Path(exists=True),
    help="Path to validation config YAML file (optional, auto-calculates if not provided)",
)
def validate_forward(run_id: str, config: str):
    """Validate portfolio risk forecasts using future realized price data.

    This command performs out-of-sample forward validation by comparing
    predicted risk metrics (CVaR, VaR, expected return) against actual
    realized returns from future price data.

    \b
    Examples:
        # Auto-calculate validation period from forecast_days
        btc-mc portfolio validate-forward 20240101_120000

        # Use explicit validation config with date range
        btc-mc portfolio validate-forward 20240101_120000 --config configs/validation_config.yaml
    """
    from pathlib import Path

    try:
        click.echo("\n=== Forward Risk Validation ===")
        click.echo(f"Run ID: {run_id}")

        # Load validation config if provided
        validation_config = None
        if config:
            import yaml

            from btc_mc.config import ValidationConfig

            click.echo(f"Loading validation config from: {config}")
            with open(config) as f:
                config_data = yaml.safe_load(f)

            if "validation" not in config_data:
                raise ValueError(
                    "[ERROR] Config file missing 'validation' section\n"
                    f"  File: {config}\n"
                    "  Fix: Add 'validation' section with date_range and data_source"
                )

            # Validate config
            val_cfg = ValidationConfig(**config_data["validation"])
            validation_config = config_data["validation"]
            click.echo(f"  Data source: {val_cfg.data_source}")
            click.echo(
                f"  Validation period: {val_cfg.date_range.start_date} to {val_cfg.date_range.end_date}"
            )
        else:
            click.echo("Using auto-calculated validation period from meta.json")

        # Run validation
        click.echo("\nRunning forward validation...")
        from btc_mc.portfolio.forward_validator import validate_portfolio_forward

        results = validate_portfolio_forward(run_id, validation_config)

        # Display summary
        click.echo("\n✓ Validation complete!")
        click.echo(
            f"\n  Validation Period: {results['validation_period']['start_date']} to {results['validation_period']['end_date']}"
        )
        click.echo(f"  Horizon: {results['validation_period']['horizon_days']} days")
        click.echo(
            f"  Settings: {results['validation_settings']['time_anchor']} time, "
            f"{results['validation_settings']['price_field']} price, "
            f"{results['validation_settings']['interval']} interval"
        )
        click.echo(
            f"  Return Type: {results['return_definitions']['return_type']}, "
            f"Method: {results['return_definitions']['return_method']}"
        )

        click.echo("\n  Strategy Results:")
        for strategy_key, strategy_results in results["strategies"].items():
            strategy_name = strategy_key.replace("_", " ").title()
            click.echo(f"\n  {strategy_name}:")

            # Get optimization alpha for accessing nested results
            opt_alpha = results["validation_settings"]["optimization_alpha"]

            # CVaR Coverage
            cvar_cov = strategy_results["validation"]["cvar_coverage"][opt_alpha]
            coverage_status = "✓ PASS" if cvar_cov["coverage"] else "✗ FAIL"
            click.echo(
                f"    CVaR Coverage ({opt_alpha:.0%}): {coverage_status} "
                f"(actual {cvar_cov['realized_cvar_loss']:.4f} vs predicted {cvar_cov['predicted_cvar_loss']:.4f})"
            )

            # VaR Violations
            var_viol = strategy_results["realized"]["var_violations"][opt_alpha]
            violations = var_viol["count"]
            violation_rate = var_viol["rate"]
            expected_rate = var_viol["expected_rate"]
            viol_status = "✓ PASS" if var_viol["coverage"] else "✗ FAIL"
            click.echo(
                f"    VaR Violations ({opt_alpha:.0%}): {viol_status} "
                f"({violations} violations, {violation_rate:.1%} rate vs {expected_rate:.1%} expected)"
            )

            # Return Error
            ret_forecast = strategy_results["validation"]["return_forecast"]
            click.echo(
                f"    Return Forecast Error: {ret_forecast['error']:+.4f} ({ret_forecast['error_pct']:+.1f}%)"
            )
            click.echo(
                f"      Predicted: {ret_forecast['predicted_return']:.4f}, "
                f"Realized: {ret_forecast['realized_return']:.4f}"
            )

            # Volatility
            pred_vol = strategy_results["predicted"]["volatility"]
            real_vol = strategy_results["realized"]["realized_volatility"]
            click.echo(
                f"    Volatility: Predicted {pred_vol:.4f}, Realized {real_vol:.4f} "
                f"(error: {(real_vol - pred_vol):+.4f})"
            )

        # Save results
        output_dir = Path("artifacts/runs") / run_id / "portfolio"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "validation_results.json"

        import json

        # Extract and save OOS prices to separate file
        oos_prices = results.pop("oos_prices", None)
        if oos_prices:
            prices_file = output_dir / "validation_prices.json"
            with open(prices_file, "w") as f:
                json.dump(oos_prices, f, indent=2)
            click.echo(f"\n  OOS prices saved to: {prices_file}")

        # Save validation results (without embedded prices)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        click.echo(f"  Validation results saved to: {output_file}")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
        raise click.Abort()


@portfolio.command(name="plot-validation")
@click.argument("run_id", type=str)
@click.option(
    "--dpi",
    type=int,
    default=150,
    help="Resolution for output PNG images (default: 150)",
)
def plot_validation(run_id: str, dpi: int):
    """Generate visualization plots for portfolio forward validation results.

    Creates 9 comprehensive visualization plots from validation_results.json
    to present risk model performance to stakeholders and managers.

    \b
    Plots Generated:
      01. Portfolio Allocations - Pie charts for each strategy
      02. Return Comparison - Predicted vs realized returns
      03. VaR/CVaR Comparison - Risk metrics at all confidence levels
      04. CVaR Coverage - Pass/fail coverage indicators
      05. Forecast Errors - Return forecast error analysis
      06. VaR/CVaR Histogram - Return distribution with thresholds
      07. Rolling Losses vs VaR - Time-series with breach events
      08. Exceedance Table - Breach counts and severity metrics
      09. Validation Summary - Text panel with key statistics

    \b
    Prerequisites:
      Run 'btc-mc portfolio validate-forward <run_id>' first to generate
      validation_results.json before plotting.

    \b
    Example:
        btc-mc portfolio plot-validation 20240101_120000
        btc-mc portfolio plot-validation 20240101_120000 --dpi 300
    """
    import json
    from pathlib import Path

    try:
        click.echo("\n=== Validation Visualization ===")
        click.echo(f"Run ID: {run_id}")

        # Validate run exists
        run_dir = Path("artifacts/runs") / run_id
        if not run_dir.exists():
            raise FileNotFoundError(
                f"[ERROR] Run '{run_id}' not found\n"
                f"  Directory: {run_dir}\n"
                "  Ensure the run ID is correct and the run was completed successfully."
            )

        # Check validation_results.json exists
        validation_file = run_dir / "portfolio" / "validation_results.json"
        if not validation_file.exists():
            raise FileNotFoundError(
                f"[ERROR] No validation results found for run '{run_id}'\n"
                f"  Expected file: {validation_file}\n"
                f"  Run: btc-mc portfolio validate-forward {run_id}"
            )

        click.echo(f"Loading validation results from: {validation_file}")

        # Load validation results
        with open(validation_file) as f:
            validation_data = json.load(f)

        # Generate plots
        output_dir = run_dir / "portfolio" / "validation_plots"
        click.echo(f"\nGenerating plots to: {output_dir}")
        click.echo(f"Resolution: {dpi} DPI")

        from btc_mc.portfolio.validation_plotter import generate_validation_plots

        generate_validation_plots(validation_data, output_dir, run_id, dpi)

        # Success message
        click.echo("\n✓ Validation plots generated successfully!")
        click.echo(f"\n  Output directory: {output_dir}")
        click.echo("  Files created:")
        click.echo("    01_portfolio_allocations.png")
        click.echo("    02_return_comparison.png")
        click.echo("    03_var_cvar_comparison.png")
        click.echo("    04_cvar_coverage.png")
        click.echo("    05_forecast_errors.png")
        click.echo("    06_var_cvar_histogram.png")
        click.echo("    07_rolling_losses_vs_var.png")
        click.echo("    08_exceedance_table.png")
        click.echo("    09_validation_summary.png")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
        raise click.Abort()


@portfolio.command(name="backtest")
@click.argument("run_id", type=str)
@click.option(
    "--strategy",
    type=click.Choice(["min_cvar", "target_return", "max_return"]),
    default="min_cvar",
    help="Portfolio strategy to backtest (default: min_cvar)",
)
@click.option(
    "--initial-value",
    type=float,
    default=10000.0,
    help="Initial portfolio value in dollars (default: 10000)",
)
def backtest_portfolio(run_id: str, strategy: str, initial_value: float):
    """Backtest optimized portfolio on validation period prices.

    This command loads portfolio weights from optimization, fetches validation
    period prices, computes realized performance metrics, compares against
    predicted metrics, and generates comprehensive backtest artifacts.

    \b
    Prerequisites:
      1. Run 'btc-mc run' to generate MC simulation
      2. Run 'btc-mc portfolio analyze <run_id>' to generate optimized weights
      3. Ensure config.yaml has validation section with date_range

    \b
    Outputs (saved to artifacts/runs/<run_id>/backtest/<strategy>/):
      - metrics.json: Realized metrics + predicted comparison + VaR coverage
      - timeseries.json: Portfolio value, returns, drawdown timeseries
      - benchmarks.json: Comparison with equal-weight, buy-hold, risk-free

    \b
    Examples:
        # Backtest min_cvar strategy with default $10k initial value
        btc-mc portfolio backtest 20240101_120000

        # Backtest target_return strategy with $50k initial value
        btc-mc portfolio backtest 20240101_120000 --strategy target_return --initial-value 50000
    """

    try:
        click.echo("\n=== Portfolio Backtesting ===")
        click.echo(f"Run ID: {run_id}")
        click.echo(f"Strategy: {strategy}")
        click.echo(f"Initial Value: ${initial_value:,.2f}")

        # Import backtest modules
        from btc_mc.portfolio.artifact_loader import (
            load_backtest_prices,
            load_portfolio_weights,
            load_predicted_metrics,
        )
        from btc_mc.portfolio.backtest import (
            PortfolioBacktester,
            compare_portfolios,
            compare_risk_metrics,
            compute_var_coverage,
            create_buy_and_hold_benchmark,
            create_equal_weight_benchmark,
            create_risk_free_benchmark,
            save_backtest_artifacts,
        )
        from btc_mc.portfolio.backtest_plotter import generate_all_backtest_plots

        # Load portfolio weights
        click.echo("\n[1/5] Loading portfolio weights...")
        weights = load_portfolio_weights(run_id, strategy)
        asset_symbols = [k for k in weights.keys() if k.lower() != "cash"]
        click.echo(f"  Loaded weights: {weights}")

        # Load predicted metrics
        click.echo("\n[2/5] Loading predicted risk metrics...")
        predicted_metrics = load_predicted_metrics(run_id, strategy)
        click.echo(f"  Predicted return: {predicted_metrics.get('expected_return', 0):.2%}")
        click.echo(f"  Predicted volatility: {predicted_metrics.get('volatility', 0):.2%}")

        # Load validation prices
        click.echo("\n[3/5] Loading validation period prices...")
        prices = load_backtest_prices(run_id, asset_symbols)
        for asset, price_series in prices.items():
            click.echo(
                f"  {asset}: {len(price_series)} days "
                f"({price_series.index[0].date()} to {price_series.index[-1].date()})"
            )

        # Get risk-free rate from predicted metrics (fallback to 5%)
        risk_free_rate = predicted_metrics.get("risk_free_rate", 0.05)

        # Run backtest
        click.echo("\n[4/5] Running backtest...")
        backtester = PortfolioBacktester(
            weights=weights,
            prices=prices,
            initial_value=initial_value,
            risk_free_rate=risk_free_rate,
        )

        # Calculate metrics
        realized_metrics = backtester.calculate_performance_metrics()
        portfolio_timeseries = backtester.get_portfolio_timeseries()
        daily_returns = portfolio_timeseries["returns"]

        # Compute VaR coverage
        predicted_var = {
            alpha: predicted_metrics.get(f"var_{int(alpha*100)}", 0)
            for alpha in realized_metrics.var.keys()
            if f"var_{int(alpha*100)}" in predicted_metrics
        }
        var_coverage = compute_var_coverage(daily_returns, predicted_var) if predicted_var else None

        # Compare predicted vs realized
        predicted_comparison = compare_risk_metrics(realized_metrics, predicted_metrics)

        # Create benchmarks
        click.echo("  Computing benchmarks...")
        benchmarks = {
            "Optimized": backtester,
            "Equal Weight": create_equal_weight_benchmark(
                prices=prices,
                initial_value=initial_value,
                risk_free_rate=risk_free_rate,
            ),
        }

        # Add buy-and-hold if we have a risky asset
        if asset_symbols:
            benchmarks["100% " + asset_symbols[0]] = create_buy_and_hold_benchmark(
                asset_name=asset_symbols[0],
                prices=prices,
                initial_value=initial_value,
                risk_free_rate=risk_free_rate,
            )

        benchmarks["Risk-Free"] = create_risk_free_benchmark(
            initial_value=initial_value,
            risk_free_rate=risk_free_rate,
        )

        benchmark_comparison = compare_portfolios(benchmarks)

        # Save artifacts
        click.echo("\n[5/5] Saving backtest artifacts...")
        backtest_dir = save_backtest_artifacts(
            run_id=run_id,
            strategy=strategy,
            backtest_metrics=realized_metrics,
            portfolio_timeseries=portfolio_timeseries,
            benchmark_comparison=benchmark_comparison,
            predicted_comparison=predicted_comparison,
            var_coverage=var_coverage,
        )

        # Generate plots
        click.echo("\n  Generating visualization plots...")
        plots_dir = backtest_dir / "plots"

        # Prepare benchmark data for plotting
        benchmark_values_dict = {}
        benchmark_returns_dict = {}
        for name, benchmark_backtester in benchmarks.items():
            if name != "Optimized":  # Skip the main portfolio
                bench_ts = benchmark_backtester.get_portfolio_timeseries()
                benchmark_values_dict[name] = bench_ts["value"]
                benchmark_returns_dict[name] = bench_ts["returns"]

        # Prepare predicted metrics for plotting
        predicted_plot_metrics = {
            "expected_return": predicted_metrics.get("expected_return", 0),
            "volatility": predicted_metrics.get("volatility", 0),
        }

        # Prepare realized metrics for plotting
        realized_plot_metrics = {
            "total_return": realized_metrics.total_return,
            "volatility": realized_metrics.volatility,
        }

        # Extract VaR levels for plotting
        var_levels_dict = realized_metrics.var if hasattr(realized_metrics, "var") else None

        # Generate all plots
        generate_all_backtest_plots(
            portfolio_value=portfolio_timeseries["value"],
            portfolio_returns=portfolio_timeseries["returns"],
            benchmark_values=benchmark_values_dict,
            benchmark_returns=benchmark_returns_dict,
            var_levels=var_levels_dict,
            predicted_metrics=predicted_plot_metrics,
            realized_metrics=realized_plot_metrics,
            risk_free_rate=risk_free_rate,
            output_dir=plots_dir,
            show=False,
        )
        click.echo(f"  ✓ Generated 8 plots in: {plots_dir}")

        # Display summary
        click.echo("\n✓ Backtest complete!")
        click.echo(f"\n{'='*60}")
        click.echo("BACKTEST SUMMARY")
        click.echo(f"{'='*60}")
        click.echo(f"\nPortfolio: {strategy.replace('_', ' ').title()}")
        click.echo(
            f"Period: {portfolio_timeseries['value'].index[0].date()} to {portfolio_timeseries['value'].index[-1].date()}"
        )
        click.echo("\nPerformance Metrics:")
        # Clean metrics and handle None values for display
        total_return = clean_numerical_noise(realized_metrics.total_return)
        ann_return = clean_numerical_noise(realized_metrics.annualized_return)
        ann_vol = clean_numerical_noise(realized_metrics.annualized_volatility)
        sharpe = clean_numerical_noise(realized_metrics.sharpe_ratio)
        sortino = clean_numerical_noise(realized_metrics.sortino_ratio)
        calmar = clean_numerical_noise(realized_metrics.calmar_ratio)
        max_dd = clean_numerical_noise(realized_metrics.max_drawdown)
        win_rate = clean_numerical_noise(realized_metrics.win_rate)

        click.echo(f"  Total Return:       {total_return:>8.2%}")
        click.echo(f"  Annualized Return:  {ann_return:>8.2%}")
        click.echo(f"  Volatility:         {ann_vol:>8.2%}")
        click.echo(f"  Sharpe Ratio:       {sharpe if sharpe is not None else float('nan'):>8.2f}")
        click.echo(
            f"  Sortino Ratio:      {sortino if sortino is not None else float('nan'):>8.2f}"
        )
        click.echo(f"  Calmar Ratio:       {calmar if calmar is not None else float('nan'):>8.2f}")
        click.echo(f"  Max Drawdown:       {max_dd:>8.2%}")
        click.echo(f"  Win Rate:           {win_rate:>8.2%}")

        # Display VaR coverage if available
        if var_coverage:
            click.echo("\nVaR Coverage Results:")
            for alpha, stats in var_coverage.items():
                kupiec_status = "✓ PASS" if stats["passes_kupiec"] else "✗ FAIL"
                viol_rate = clean_numerical_noise(stats["violation_rate"])
                exp_rate = clean_numerical_noise(stats["expected_rate"])
                click.echo(
                    f"  VaR {int(alpha*100)}%: {viol_rate:.1%} violations "
                    f"(expected: {exp_rate:.1%}) - Kupiec: {kupiec_status}"
                )

        # Display benchmark comparison
        click.echo("\nBenchmark Comparison:")
        click.echo(f"  {'Portfolio':<20} {'Return':>10} {'Sharpe':>8} {'Max DD':>10}")
        click.echo(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*10}")
        for portfolio in benchmark_comparison.index:
            total_ret = clean_numerical_noise(benchmark_comparison.loc[portfolio, "Total Return"])
            sharpe_val = clean_numerical_noise(benchmark_comparison.loc[portfolio, "Sharpe Ratio"])
            max_dd_val = clean_numerical_noise(benchmark_comparison.loc[portfolio, "Max Drawdown"])
            click.echo(
                f"  {portfolio:<20} "
                f"{total_ret:>9.2%} "
                f"{sharpe_val if sharpe_val is not None else float('nan'):>8.2f} "
                f"{max_dd_val:>9.2%}"
            )

        click.echo(f"\nArtifacts saved to: {backtest_dir}")
        click.echo("  - metrics.json")
        click.echo("  - timeseries.json")
        click.echo("  - benchmarks.json")
        click.echo("  - plots/ (8 visualization plots)")

    except Exception as e:
        if not isinstance(e, click.Abort):
            click.echo(f"\n✗ Error: {e}", err=True)
        raise click.Abort()


if __name__ == "__main__":
    cli()
