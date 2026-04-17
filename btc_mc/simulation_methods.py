"""Simulation methods for generating price paths.

This module provides different simulation techniques for generating stochastic price paths
from a given stochastic model (GBM, GARCH, etc.). The simulation method determines HOW
we sample from the model, while the model itself determines WHAT stochastic process we're
simulating.

Currently supported methods:
- Monte Carlo: Standard random sampling with independent paths
"""

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SimulationMethod(Protocol):
    """Protocol for simulation methods.

    A simulation method defines HOW to generate sample paths from a stochastic model.
    Different methods may offer different trade-offs in terms of:
    - Convergence rate
    - Variance reduction
    - Computational cost
    - Path dependency handling
    """

    @property
    def name(self) -> str:
        """Return the name of this simulation method."""
        ...

    def generate_random_samples(
        self, num_steps: int, num_paths: int, random_seed: int | None = None
    ) -> np.ndarray:
        """Generate random samples for simulation.

        Args:
            num_steps: Number of time steps to simulate
            num_paths: Number of independent paths to generate
            random_seed: Optional random seed for reproducibility

        Returns:
            Array of shape (num_steps, num_paths) containing random samples

        Note:
            The distribution of samples (normal, student-t, etc.) is determined
            by the stochastic model, not the simulation method. This method
            generates standard normal samples that can be scaled/transformed
            by the model.
        """
        ...


class MonteCarloMethod:
    """Standard Monte Carlo simulation using independent random sampling.

    This is the classic Monte Carlo approach where each path is generated
    independently using random samples from a standard normal distribution.

    Characteristics:
    - Simple and straightforward implementation
    - Convergence rate: O(1/sqrt(N)) where N is number of paths
    - No variance reduction techniques applied
    - Suitable for most applications

    Future alternative methods could include:
    - Quasi-Monte Carlo: Uses low-discrepancy sequences for better coverage
    - Antithetic Variates: Generates paired paths to reduce variance
    - Control Variates: Uses known analytical solutions for variance reduction
    - Importance Sampling: Focuses sampling on important regions
    """

    @property
    def name(self) -> str:
        """Return the name of this simulation method."""
        return "monte_carlo"

    def generate_random_samples(
        self, num_steps: int, num_paths: int, random_seed: int | None = None
    ) -> np.ndarray:
        """Generate independent standard normal random samples.

        Args:
            num_steps: Number of time steps to simulate
            num_paths: Number of independent paths to generate
            random_seed: Optional random seed for reproducibility

        Returns:
            Array of shape (num_steps, num_paths) with standard normal samples
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        # Generate standard normal random samples
        # Each path is independent, each time step is independent
        return np.random.standard_normal((num_steps, num_paths))


def get_simulation_method(method_name: str) -> SimulationMethod:
    """Factory function to get a simulation method by name.

    Args:
        method_name: Name of the simulation method (e.g., "monte_carlo")

    Returns:
        Instance of the requested simulation method

    Raises:
        ValueError: If the method name is not recognized

    Example:
        >>> method = get_simulation_method("monte_carlo")
        >>> samples = method.generate_random_samples(30, 10000)
    """
    methods = {
        "monte_carlo": MonteCarloMethod(),
    }

    if method_name not in methods:
        supported = ", ".join(f"'{m}'" for m in methods.keys())
        raise ValueError(
            f"[ERROR] Unknown simulation method: '{method_name}'\n"
            f"  Supported methods: {supported}\n"
            f"  Fix: Set mc.simulation_method to a valid method in config.yaml"
        )

    return methods[method_name]
