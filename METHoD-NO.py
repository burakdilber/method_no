"""METHoD-NO: robust statistics-based metaheuristic optimizer.

Required packages
-----------------
pip install numpy scipy

Basic use
---------
from METHoD_NO import method_no, sphere_function

result = method_no(
    population_size=30,
    max_iterations=200,
    lower_bound=-100,
    upper_bound=100,
    dimension=30,
    objective_function=sphere_function,
    seed=2026,
)

print(result["best_solution"])
print(result["best_fitness"])

Command-line examples
---------------------
python METHoD_NO.py quick
python METHoD_NO.py benchmarks
python METHoD_NO.py pressure_vessel
python METHoD_NO.py welded_beam
python METHoD_NO.py all
"""

from __future__ import annotations

import argparse
import math
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import betainc, gammaln

FloatArray = NDArray[np.float64]
ObjectiveFunction = Callable[[FloatArray], float]
Bounds = Union[float, Sequence[float], NDArray[np.float64]]


# -------------------------------------------------------------------------
# 1. NO lower and upper bounds
# -------------------------------------------------------------------------


def _binomial_probabilities(n: int, probability: float) -> FloatArray:
    """Return Binomial(n, probability) probabilities for k = 0, ..., n."""
    k = np.arange(n + 1, dtype=float)
    log_probabilities = (
        gammaln(n + 1.0)
        - gammaln(k + 1.0)
        - gammaln(n - k + 1.0)
        + k * math.log(probability)
        + (n - k) * math.log1p(-probability)
    )
    return np.exp(log_probabilities)


def _no_from_sorted(
    sorted_values: FloatArray,
    binomial_probabilities: FloatArray,
    probability: float,
) -> float:
    """Compute one NO estimate from a sorted one-dimensional sample."""
    n = sorted_values.size

    if n > 2:
        g = np.arange(1, n - 1)
        terms = (
            binomial_probabilities[g] * (1.0 - probability)
            + binomial_probabilities[g + 1] * probability
        )
        weighted_sum = float(np.dot(sorted_values[g], terms))

        lower_boundary_term = (
            2.0 * binomial_probabilities[0] * probability
            + binomial_probabilities[1] * probability
        ) * sorted_values[0]

        upper_boundary_term = (
            2.0 * (1.0 - probability) * binomial_probabilities[n]
            + binomial_probabilities[n - 1] * (1.0 - probability)
        ) * sorted_values[n - 1]

        correction_term = (
            binomial_probabilities[0]
            * (2.0 - 3.0 * probability)
            * sorted_values[1]
            - binomial_probabilities[0]
            * (1.0 - probability)
            * sorted_values[2]
            - binomial_probabilities[n]
            * probability
            * sorted_values[n - 3]
            + binomial_probabilities[n]
            * (3.0 * probability - 1.0)
            * sorted_values[n - 2]
        )

        return float(
            weighted_sum
            + lower_boundary_term
            + upper_boundary_term
            + correction_term
        )

    if n == 2:
        return float(
            (1.0 - probability) * sorted_values[0]
            + probability * sorted_values[1]
        )

    return float(sorted_values[0])


def no_bounds_all_columns(population: ArrayLike) -> FloatArray:
    """Compute the 0.1 and 0.9 NO bounds for every population column."""
    population_array = np.asarray(population, dtype=float)

    if population_array.ndim != 2 or population_array.shape[0] < 1:
        raise ValueError("population must be a non-empty two-dimensional array.")
    if not np.all(np.isfinite(population_array)):
        raise ValueError("population must contain only finite values.")

    population_size, dimension = population_array.shape
    sorted_population = np.sort(population_array, axis=0)

    lower_probability = 0.1
    upper_probability = 0.9
    lower_binomial = _binomial_probabilities(
        population_size, lower_probability
    )
    upper_binomial = _binomial_probabilities(
        population_size, upper_probability
    )

    bounds = np.empty((2, dimension), dtype=float)

    for column_index in range(dimension):
        sorted_column = sorted_population[:, column_index]
        bounds[0, column_index] = _no_from_sorted(
            sorted_column, lower_binomial, lower_probability
        )
        bounds[1, column_index] = _no_from_sorted(
            sorted_column, upper_binomial, upper_probability
        )

    return bounds


# -------------------------------------------------------------------------
# 2. General helper functions
# -------------------------------------------------------------------------


def _normalize_bounds(
    bounds: Bounds,
    dimension: int,
    argument_name: str,
) -> FloatArray:
    values = np.asarray(bounds, dtype=float)

    if values.ndim == 0:
        values = np.full(dimension, float(values), dtype=float)
    else:
        values = values.reshape(-1)
        if values.size == 1:
            values = np.full(dimension, float(values[0]), dtype=float)
        elif values.size != dimension:
            raise ValueError(
                f"{argument_name} must have length 1 or match dimension."
            )

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{argument_name} must contain finite values.")

    return values


def _initialize_population(
    rng: np.random.Generator,
    population_size: int,
    dimension: int,
    lower_bound: FloatArray,
    upper_bound: FloatArray,
) -> FloatArray:
    return rng.uniform(
        low=lower_bound,
        high=upper_bound,
        size=(population_size, dimension),
    )


def _harrell_davis_weights(
    sample_size: int,
    probability: float,
) -> FloatArray:
    m = sample_size + 1.0
    grid = np.arange(sample_size + 1, dtype=float) / sample_size
    cumulative = betainc(
        probability * m,
        (1.0 - probability) * m,
        grid,
    )
    return np.diff(cumulative)


def _harrell_davis_quantile(
    values: FloatArray,
    weights: FloatArray,
) -> float:
    sorted_values = np.sort(values)
    positive_weights = weights > 0.0
    return float(
        np.dot(sorted_values[positive_weights], weights[positive_weights])
    )


def _evaluate_objective(
    objective_function: ObjectiveFunction,
    x: FloatArray,
) -> float:
    value = objective_function(np.asarray(x, dtype=float))
    value_array = np.asarray(value)

    if value_array.ndim != 0:
        raise ValueError("The objective function must return one numeric value.")

    numeric_value = float(value_array)
    return numeric_value if math.isfinite(numeric_value) else math.inf


def _validate_positive_integer(value: int, argument_name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{argument_name} must be a positive integer.")
    return int(value)


# -------------------------------------------------------------------------
# 3. METHoD-NO optimizer
# -------------------------------------------------------------------------


def method_no(
    population_size: int,
    max_iterations: int,
    lower_bound: Bounds,
    upper_bound: Bounds,
    dimension: int,
    objective_function: ObjectiveFunction,
    seed: Optional[int] = None,
    verbose: bool = True,
    progress_interval: int = 1,
) -> Dict[str, Any]:
    """Minimize a bounded continuous objective function with METHoD-NO."""
    population_size = _validate_positive_integer(
        population_size, "population_size"
    )
    max_iterations = _validate_positive_integer(
        max_iterations, "max_iterations"
    )
    dimension = _validate_positive_integer(dimension, "dimension")
    progress_interval = _validate_positive_integer(
        progress_interval, "progress_interval"
    )

    if population_size < 2:
        raise ValueError("population_size must be at least 2.")
    if not callable(objective_function):
        raise TypeError("objective_function must be callable.")

    lower = _normalize_bounds(lower_bound, dimension, "lower_bound")
    upper = _normalize_bounds(upper_bound, dimension, "upper_bound")

    if np.any(lower >= upper):
        raise ValueError(
            "Every lower bound must be smaller than its upper bound."
        )

    rng = np.random.default_rng(seed)
    population = _initialize_population(
        rng,
        population_size,
        dimension,
        lower,
        upper,
    )

    objective_values = np.array(
        [
            _evaluate_objective(objective_function, population[index])
            for index in range(population_size)
        ],
        dtype=float,
    )

    best_index = int(np.argmin(objective_values))
    best_fitness = float(objective_values[best_index])
    convergence = np.empty(max_iterations, dtype=float)

    for iteration_index in range(max_iterations):
        iteration = iteration_index + 1
        progress_ratio = iteration / max_iterations

        learning_rate = 0.5 + rng.random() * (1.0 - progress_ratio)
        trim_fraction = 0.1 + progress_ratio * 0.4
        quantile_probability = 0.7 - progress_ratio * 0.4

        hd_weights = _harrell_davis_weights(
            population_size, quantile_probability
        )

        # Version counters prevent reuse of stale cached statistics.
        population_version = 0
        objective_version = 0

        median_cache: Optional[FloatArray] = None
        median_cache_version = -1

        trimmed_mean_cache: Optional[FloatArray] = None
        trimmed_mean_cache_version = -1

        hd_threshold_cache = math.nan
        hd_threshold_cache_version = -1

        no_bounds_cache: Optional[FloatArray] = None
        no_bounds_cache_version = -1

        for solution_index in range(population_size):
            current_best_solution = population[best_index].copy()
            interaction_factor = int(rng.integers(1, 3))

            # Phase 1: robust central-tendency guidance
            if rng.random() > 0.5:
                if median_cache_version != population_version:
                    median_cache = np.median(population, axis=0)
                    median_cache_version = population_version

                candidate_solution = (
                    population[solution_index]
                    + rng.random(dimension)
                    * (
                        current_best_solution
                        - interaction_factor * median_cache
                    )
                )
            else:
                if trimmed_mean_cache_version != population_version:
                    sorted_population = np.sort(population, axis=0)
                    trim_count = int(
                        math.floor(trim_fraction * population_size)
                    )
                    if 2 * trim_count >= population_size:
                        trim_count = max(0, (population_size - 1) // 2)

                    if trim_count == 0:
                        trimmed_mean_cache = np.mean(
                            sorted_population, axis=0
                        )
                    else:
                        trimmed_mean_cache = np.mean(
                            sorted_population[
                                trim_count : population_size - trim_count
                            ],
                            axis=0,
                        )
                    trimmed_mean_cache_version = population_version

                candidate_solution = (
                    population[solution_index]
                    + rng.random(dimension)
                    * (
                        current_best_solution
                        - interaction_factor * trimmed_mean_cache
                    )
                )

            candidate_solution = np.clip(candidate_solution, lower, upper)
            candidate_fitness = _evaluate_objective(
                objective_function, candidate_solution
            )

            if candidate_fitness < objective_values[solution_index]:
                population[solution_index] = candidate_solution
                objective_values[solution_index] = candidate_fitness
                population_version += 1
                objective_version += 1

                if candidate_fitness < best_fitness:
                    best_fitness = candidate_fitness
                    best_index = solution_index

            # Phase 2: Harrell-Davis threshold guidance
            if hd_threshold_cache_version != objective_version:
                hd_threshold_cache = _harrell_davis_quantile(
                    objective_values, hd_weights
                )
                hd_threshold_cache_version = objective_version

            reference_pool = np.flatnonzero(
                objective_values <= hd_threshold_cache
            )
            if reference_pool.size == 0:
                reference_index = best_index
            else:
                reference_index = int(rng.choice(reference_pool))

            if (
                objective_values[solution_index]
                < objective_values[reference_index]
            ):
                direction = (
                    population[solution_index]
                    - population[reference_index]
                )
            else:
                direction = (
                    population[reference_index]
                    - population[solution_index]
                )

            candidate_solution = (
                population[solution_index]
                + learning_rate * rng.random(dimension) * direction
            )
            candidate_solution = np.clip(candidate_solution, lower, upper)
            candidate_fitness = _evaluate_objective(
                objective_function, candidate_solution
            )

            if candidate_fitness < objective_values[solution_index]:
                population[solution_index] = candidate_solution
                objective_values[solution_index] = candidate_fitness
                population_version += 1
                objective_version += 1

                if candidate_fitness < best_fitness:
                    best_fitness = candidate_fitness
                    best_index = solution_index

            # Phase 3: NO interval guidance
            if no_bounds_cache_version != population_version:
                no_bounds_cache = no_bounds_all_columns(population)
                no_bounds_cache_version = population_version

            no_lower_bound = no_bounds_cache[0]
            no_upper_bound = no_bounds_cache[1]
            no_step = no_lower_bound + rng.random() * (
                no_upper_bound - no_lower_bound
            )

            if rng.random() < 0.5:
                candidate_solution = (
                    population[solution_index]
                    + learning_rate * no_step
                )
            else:
                candidate_solution = (
                    population[solution_index]
                    - learning_rate * no_step
                )

            candidate_solution = np.clip(candidate_solution, lower, upper)
            candidate_fitness = _evaluate_objective(
                objective_function, candidate_solution
            )

            if candidate_fitness < objective_values[solution_index]:
                population[solution_index] = candidate_solution
                objective_values[solution_index] = candidate_fitness
                population_version += 1
                objective_version += 1

                if candidate_fitness < best_fitness:
                    best_fitness = candidate_fitness
                    best_index = solution_index

        convergence[iteration_index] = best_fitness

        should_print = verbose and (
            iteration == 1
            or iteration == max_iterations
            or iteration % progress_interval == 0
        )
        if should_print:
            print(
                f"Iteration {iteration}/{max_iterations} | "
                f"Best fitness: {best_fitness:.12e}"
            )

    best_solution = population[best_index].copy()

    result: Dict[str, Any] = {
        "best_solution": best_solution,
        "best_fitness": best_fitness,
        "convergence": convergence,
        "population": population.copy(),
        "objective_values": objective_values.copy(),
        "function_evaluations": population_size
        * (1 + 3 * max_iterations),
        "settings": {
            "population_size": population_size,
            "max_iterations": max_iterations,
            "lower_bound": lower.copy(),
            "upper_bound": upper.copy(),
            "dimension": dimension,
            "seed": seed,
        },
    }

    # Original output names are retained for easier comparison with R code.
    result["Best_P"] = best_solution
    result["FVAL"] = best_fitness
    result["BestFVALIter"] = convergence
    result["pop"] = population.copy()

    return result


def METHoD_NO(
    N: int,
    M_Iter: int,
    LB: Bounds,
    UB: Bounds,
    Dim: int,
    F_obj: ObjectiveFunction,
    seed: Optional[int] = None,
    verbose: bool = True,
    progress_interval: int = 1,
) -> Dict[str, Any]:
    """Backward-compatible wrapper using the original argument names."""
    return method_no(
        population_size=N,
        max_iterations=M_Iter,
        lower_bound=LB,
        upper_bound=UB,
        dimension=Dim,
        objective_function=F_obj,
        seed=seed,
        verbose=verbose,
        progress_interval=progress_interval,
    )


# -------------------------------------------------------------------------
# 4. Standard continuous benchmark functions
# -------------------------------------------------------------------------


def sphere_function(x: FloatArray) -> float:
    return float(np.sum(x**2))


def rosenbrock_function(x: FloatArray) -> float:
    if x.size < 2:
        raise ValueError("Rosenbrock requires at least two variables.")
    return float(
        np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
    )


def rastrigin_function(x: FloatArray) -> float:
    return float(
        10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x))
    )


def ackley_function(x: FloatArray) -> float:
    dimension = x.size
    return float(
        -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / dimension))
        - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / dimension)
        + 20.0
        + math.e
    )


def griewank_function(x: FloatArray) -> float:
    indices = np.arange(1, x.size + 1, dtype=float)
    return float(
        np.sum(x**2) / 4000.0
        - np.prod(np.cos(x / np.sqrt(indices)))
        + 1.0
    )


# -------------------------------------------------------------------------
# 5. Constraint handling and engineering design problems
# -------------------------------------------------------------------------


def quadratic_penalty(
    objective_value: float,
    constraints: ArrayLike,
    scales: ArrayLike = 1.0,
    penalty_factor: float = 1.0e12,
) -> float:
    constraint_values = np.asarray(constraints, dtype=float).reshape(-1)
    scale_values = np.asarray(scales, dtype=float).reshape(-1)

    if scale_values.size == 1:
        scale_values = np.full(
            constraint_values.size, float(scale_values[0]), dtype=float
        )
    if scale_values.size != constraint_values.size:
        raise ValueError(
            "scales must have length 1 or match the number of constraints."
        )
    if np.any(scale_values <= 0.0):
        raise ValueError("scales must contain positive values.")

    normalized_violation = np.maximum(
        constraint_values / scale_values, 0.0
    )
    return float(
        objective_value
        + penalty_factor * np.sum(normalized_violation**2)
    )


def constraint_report(
    constraint_values: ArrayLike,
    constraint_names: Optional[Iterable[str]] = None,
    tolerance: float = 1.0e-8,
) -> list[dict[str, Any]]:
    values = np.asarray(constraint_values, dtype=float).reshape(-1)
    names = (
        list(constraint_names)
        if constraint_names is not None
        else [f"g{index + 1}" for index in range(values.size)]
    )

    if len(names) != values.size:
        raise ValueError(
            "constraint_names must match the number of constraints."
        )

    return [
        {
            "constraint": name,
            "value": float(value),
            "satisfied": bool(value <= tolerance),
        }
        for name, value in zip(names, values)
    ]


# Pressure vessel design ---------------------------------------------------


def pressure_vessel_decode(x: FloatArray) -> FloatArray:
    design = np.asarray(x, dtype=float).copy()
    thickness_increment = 0.0625
    design[:2] = np.round(design[:2] / thickness_increment) * (
        thickness_increment
    )
    return design


def pressure_vessel_cost(x: FloatArray) -> float:
    shell_thickness, head_thickness, inner_radius, cylinder_length = (
        pressure_vessel_decode(x)
    )
    return float(
        0.6224 * shell_thickness * inner_radius * cylinder_length
        + 1.7781 * head_thickness * inner_radius**2
        + 3.1661 * shell_thickness**2 * cylinder_length
        + 19.84 * shell_thickness**2 * inner_radius
    )


def pressure_vessel_constraints(x: FloatArray) -> FloatArray:
    shell_thickness, head_thickness, inner_radius, cylinder_length = (
        pressure_vessel_decode(x)
    )
    return np.array(
        [
            0.0193 * inner_radius - shell_thickness,
            0.00954 * inner_radius - head_thickness,
            1296000.0
            - np.pi * inner_radius**2 * cylinder_length
            - (4.0 / 3.0) * np.pi * inner_radius**3,
            cylinder_length - 240.0,
        ],
        dtype=float,
    )


def pressure_vessel_objective(x: FloatArray) -> float:
    return quadratic_penalty(
        objective_value=pressure_vessel_cost(x),
        constraints=pressure_vessel_constraints(x),
        scales=np.array([1.0, 1.0, 1296000.0, 240.0]),
        penalty_factor=1.0e12,
    )


# Welded beam design -------------------------------------------------------


def welded_beam_metrics(x: FloatArray) -> Dict[str, float]:
    weld_thickness, weld_length, beam_height, beam_thickness = x

    applied_load = 6000.0
    beam_length = 14.0
    elastic_modulus = 30.0e6
    shear_modulus = 12.0e6

    primary_shear = applied_load / (
        math.sqrt(2.0) * weld_thickness * weld_length
    )
    bending_moment = applied_load * (beam_length + weld_length / 2.0)
    radial_distance = math.sqrt(
        weld_length**2 / 4.0
        + ((weld_thickness + beam_height) / 2.0) ** 2
    )
    polar_moment = (
        2.0
        * math.sqrt(2.0)
        * weld_thickness
        * weld_length
        * (
            weld_length**2 / 12.0
            + ((weld_thickness + beam_height) / 2.0) ** 2
        )
    )
    secondary_shear = bending_moment * radial_distance / polar_moment
    shear_stress = math.sqrt(
        primary_shear**2
        + 2.0
        * primary_shear
        * secondary_shear
        * weld_length
        / (2.0 * radial_distance)
        + secondary_shear**2
    )
    normal_stress = (
        6.0
        * applied_load
        * beam_length
        / (beam_thickness * beam_height**2)
    )
    tip_deflection = (
        4.0
        * applied_load
        * beam_length**3
        / (elastic_modulus * beam_height**3 * beam_thickness)
    )
    critical_buckling_load = (
        4.013
        * elastic_modulus
        * math.sqrt(beam_height**2 * beam_thickness**6 / 36.0)
        / beam_length**2
        * (
            1.0
            - beam_height
            / (2.0 * beam_length)
            * math.sqrt(elastic_modulus / (4.0 * shear_modulus))
        )
    )

    return {
        "shear_stress": shear_stress,
        "normal_stress": normal_stress,
        "tip_deflection": tip_deflection,
        "critical_buckling_load": critical_buckling_load,
    }


def welded_beam_cost(x: FloatArray) -> float:
    weld_thickness, weld_length, beam_height, beam_thickness = x
    return float(
        1.10471 * weld_thickness**2 * weld_length
        + 0.04811
        * beam_height
        * beam_thickness
        * (14.0 + weld_length)
    )


def welded_beam_constraints(x: FloatArray) -> FloatArray:
    weld_thickness, weld_length, beam_height, beam_thickness = x
    metrics = welded_beam_metrics(x)

    return np.array(
        [
            metrics["shear_stress"] - 13600.0,
            metrics["normal_stress"] - 30000.0,
            weld_thickness - beam_thickness,
            0.10471 * weld_thickness**2
            + 0.04811
            * beam_height
            * beam_thickness
            * (14.0 + weld_length)
            - 5.0,
            0.125 - weld_thickness,
            metrics["tip_deflection"] - 0.25,
            6000.0 - metrics["critical_buckling_load"],
        ],
        dtype=float,
    )


def welded_beam_objective(x: FloatArray) -> float:
    return quadratic_penalty(
        objective_value=welded_beam_cost(x),
        constraints=welded_beam_constraints(x),
        scales=np.array(
            [13600.0, 30000.0, 1.0, 5.0, 0.125, 0.25, 6000.0]
        ),
        penalty_factor=1.0e12,
    )


# -------------------------------------------------------------------------
# 6. Reproducible example functions
# -------------------------------------------------------------------------


def _print_constraint_report(report: list[dict[str, Any]]) -> None:
    for row in report:
        print(
            f"  {row['constraint']:<28} "
            f"value={row['value']: .6e} "
            f"satisfied={row['satisfied']}"
        )


def run_quick_example() -> Dict[str, Any]:
    print("\nQuick example: 10-dimensional Sphere function")
    result = method_no(
        population_size=20,
        max_iterations=50,
        lower_bound=-100.0,
        upper_bound=100.0,
        dimension=10,
        objective_function=sphere_function,
        seed=2026,
        verbose=True,
        progress_interval=10,
    )
    print(f"Best fitness: {result['best_fitness']:.12e}")
    print("Best solution:")
    print(result["best_solution"])
    return result


def run_benchmark_examples() -> Dict[str, Dict[str, Any]]:
    benchmark_problems = {
        "Sphere": (sphere_function, -100.0, 100.0),
        "Rosenbrock": (rosenbrock_function, -30.0, 30.0),
        "Rastrigin": (rastrigin_function, -5.12, 5.12),
        "Ackley": (ackley_function, -32.768, 32.768),
        "Griewank": (griewank_function, -600.0, 600.0),
    }

    results: Dict[str, Dict[str, Any]] = {}
    dimension = 30

    for problem_name, (
        objective_function,
        lower_bound,
        upper_bound,
    ) in benchmark_problems.items():
        print(f"\nRunning {problem_name}...")
        result = method_no(
            population_size=30,
            max_iterations=200,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            dimension=dimension,
            objective_function=objective_function,
            seed=2026,
            verbose=False,
        )
        results[problem_name] = result
        print(
            f"{problem_name} best fitness: "
            f"{result['best_fitness']:.12e}"
        )

    print("\nBenchmark summary:")
    for problem_name, result in results.items():
        print(f"  {problem_name:<12} {result['best_fitness']:.12e}")

    return results


def run_pressure_vessel_example() -> Dict[str, Any]:
    print("\nEngineering example 1: pressure vessel design")
    result = method_no(
        population_size=40,
        max_iterations=500,
        lower_bound=np.array([0.0625, 0.0625, 10.0, 10.0]),
        upper_bound=np.array([6.1875, 6.1875, 200.0, 200.0]),
        dimension=4,
        objective_function=pressure_vessel_objective,
        seed=2026,
        verbose=True,
        progress_interval=50,
    )

    best_design = pressure_vessel_decode(result["best_solution"])
    constraints = pressure_vessel_constraints(best_design)
    variable_names = (
        "shell_thickness",
        "head_thickness",
        "inner_radius",
        "cylinder_length",
    )

    print("\nBest decoded design:")
    for name, value in zip(variable_names, best_design):
        print(f"  {name:<20} {value:.10f}")
    print(f"Raw fabrication cost: {pressure_vessel_cost(best_design):.10f}")
    print(f"Penalized fitness: {result['best_fitness']:.10f}")
    print("\nConstraint report:")
    _print_constraint_report(
        constraint_report(
            constraints,
            (
                "shell thickness",
                "head thickness",
                "minimum volume",
                "maximum length",
            ),
            tolerance=1.0e-2,
        )
    )

    return result


def run_welded_beam_example() -> Dict[str, Any]:
    print("\nEngineering example 2: welded beam design")
    result = method_no(
        population_size=40,
        max_iterations=500,
        lower_bound=np.array([0.125, 0.1, 0.1, 0.125]),
        upper_bound=np.array([2.0, 10.0, 10.0, 10.0]),
        dimension=4,
        objective_function=welded_beam_objective,
        seed=2026,
        verbose=True,
        progress_interval=50,
    )

    best_design = result["best_solution"]
    constraints = welded_beam_constraints(best_design)
    metrics = welded_beam_metrics(best_design)
    variable_names = (
        "weld_thickness",
        "weld_length",
        "beam_height",
        "beam_thickness",
    )

    print("\nBest design:")
    for name, value in zip(variable_names, best_design):
        print(f"  {name:<20} {value:.10f}")
    print(f"Raw fabrication cost: {welded_beam_cost(best_design):.10f}")
    print(f"Penalized fitness: {result['best_fitness']:.10f}")
    print("\nEngineering metrics:")
    for name, value in metrics.items():
        print(f"  {name:<28} {value:.10f}")
    print("\nConstraint report:")
    _print_constraint_report(
        constraint_report(
            constraints,
            (
                "maximum shear stress",
                "maximum normal stress",
                "weld-to-beam geometry",
                "maximum auxiliary cost",
                "minimum weld thickness",
                "maximum tip deflection",
                "minimum buckling load",
            ),
        )
    )

    return result


# -------------------------------------------------------------------------
# 7. Command-line entry point
# -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run METHoD-NO examples."
    )
    parser.add_argument(
        "example",
        nargs="?",
        default="quick",
        choices=(
            "quick",
            "benchmarks",
            "pressure_vessel",
            "welded_beam",
            "all",
        ),
        help="Example to run. The default is 'quick'.",
    )
    arguments = parser.parse_args()

    if arguments.example == "quick":
        run_quick_example()
    elif arguments.example == "benchmarks":
        run_benchmark_examples()
    elif arguments.example == "pressure_vessel":
        run_pressure_vessel_example()
    elif arguments.example == "welded_beam":
        run_welded_beam_example()
    else:
        run_benchmark_examples()
        run_pressure_vessel_example()
        run_welded_beam_example()


if __name__ == "__main__":
    main()
