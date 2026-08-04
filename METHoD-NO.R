# METHoD-NO: Robust Statistics-Based Metaheuristic Optimizer
#
# Required package:
#   install.packages("Rcpp")
#
# Optional package for faster column medians:
#   install.packages("matrixStats")
#
# Basic use after sourcing this file:
#   source("METHoD_NO.R")
#   result <- method_no(
#     population_size = 30,
#     max_iterations = 200,
#     lower_bound = -100,
#     upper_bound = 100,
#     dimension = 30,
#     objective_function = sphere_function,
#     seed = 2026
#   )
#   result$best_solution
#   result$best_fitness
#
# Command-line examples:
#   Rscript METHoD_NO.R quick
#   Rscript METHoD_NO.R benchmarks
#   Rscript METHoD_NO.R pressure_vessel
#   Rscript METHoD_NO.R welded_beam
#   Rscript METHoD_NO.R all

# -------------------------------------------------------------------------
# 1. Rcpp implementation of the NO lower and upper bounds
# -------------------------------------------------------------------------

compile_no_bounds <- function(force = FALSE, verbose = FALSE) {
  if (!force && exists("no_bounds_all_cols", mode = "function")) {
    return(invisible(TRUE))
  }

  if (!requireNamespace("Rcpp", quietly = TRUE)) {
    stop(
      "The Rcpp package is required. Install it with install.packages('Rcpp').",
      call. = FALSE
    )
  }

  Rcpp::cppFunction(
    code = '
      Rcpp::NumericMatrix no_bounds_all_cols(Rcpp::NumericMatrix X) {
        const int population_size = X.nrow();
        const int dimension = X.ncol();

        if (population_size < 1) {
          Rcpp::stop("The population must contain at least one solution.");
        }

        Rcpp::NumericMatrix bounds(2, dimension);

        const double lower_probability = 0.1;
        const double upper_probability = 0.9;

        std::vector<double> lower_binomial(population_size + 1);
        std::vector<double> upper_binomial(population_size + 1);

        for (int k = 0; k <= population_size; ++k) {
          lower_binomial[k] = R::dbinom(
            k, population_size, lower_probability, false
          );
          upper_binomial[k] = R::dbinom(
            k, population_size, upper_probability, false
          );
        }

        auto compute_no_from_sorted = [](
            const std::vector<double>& sorted_values,
            const std::vector<double>& binomial_probabilities,
            const double probability) {

          const int n = static_cast<int>(sorted_values.size());

          if (n > 2) {
            double weighted_sum = 0.0;

            for (int g = 1; g <= n - 2; ++g) {
              const double term =
                binomial_probabilities[g] * (1.0 - probability) +
                binomial_probabilities[g + 1] * probability;

              weighted_sum += sorted_values[g] * term;
            }

            const double lower_boundary_term =
              (2.0 * binomial_probabilities[0] * probability +
               binomial_probabilities[1] * probability) *
              sorted_values[0];

            const double upper_boundary_term =
              (2.0 * (1.0 - probability) * binomial_probabilities[n] +
               binomial_probabilities[n - 1] * (1.0 - probability)) *
              sorted_values[n - 1];

            const double correction_term =
              binomial_probabilities[0] * (2.0 - 3.0 * probability) *
                sorted_values[1] -
              binomial_probabilities[0] * (1.0 - probability) *
                sorted_values[2] -
              binomial_probabilities[n] * probability *
                sorted_values[n - 3] +
              binomial_probabilities[n] * (3.0 * probability - 1.0) *
                sorted_values[n - 2];

            return weighted_sum +
              lower_boundary_term +
              upper_boundary_term +
              correction_term;
          }

          if (n == 2) {
            return (1.0 - probability) * sorted_values[0] +
              probability * sorted_values[1];
          }

          return sorted_values[0];
        };

        std::vector<double> column(population_size);

        for (int j = 0; j < dimension; ++j) {
          for (int i = 0; i < population_size; ++i) {
            column[i] = X(i, j);
          }

          std::sort(column.begin(), column.end());

          bounds(0, j) = compute_no_from_sorted(
            column, lower_binomial, lower_probability
          );
          bounds(1, j) = compute_no_from_sorted(
            column, upper_binomial, upper_probability
          );
        }

        return bounds;
      }
    ',
    includes = "#include <algorithm>\n#include <vector>",
    plugins = "cpp11",
    verbose = verbose
  )

  invisible(TRUE)
}

compile_no_bounds()

# -------------------------------------------------------------------------
# 2. General helper functions
# -------------------------------------------------------------------------

normalize_bounds <- function(bounds, dimension, argument_name) {
  if (!is.numeric(bounds) || length(bounds) < 1L || any(!is.finite(bounds))) {
    stop(argument_name, " must contain finite numeric values.", call. = FALSE)
  }

  if (length(bounds) == 1L) {
    return(rep(as.numeric(bounds), dimension))
  }

  if (length(bounds) != dimension) {
    stop(
      argument_name,
      " must have length 1 or match the problem dimension.",
      call. = FALSE
    )
  }

  as.numeric(bounds)
}

clamp_to_bounds <- function(x, lower_bound, upper_bound) {
  pmin(upper_bound, pmax(lower_bound, x))
}

initialize_population <- function(
    population_size,
    dimension,
    lower_bound,
    upper_bound) {

  unit_population <- matrix(
    runif(population_size * dimension),
    nrow = population_size,
    ncol = dimension
  )

  sweep(
    sweep(
      unit_population,
      2L,
      upper_bound - lower_bound,
      `*`
    ),
    2L,
    lower_bound,
    `+`
  )
}

column_medians_fast <- function(population) {
  if (requireNamespace("matrixStats", quietly = TRUE)) {
    return(matrixStats::colMedians(population))
  }

  vapply(
    seq_len(ncol(population)),
    function(column_index) median(population[, column_index]),
    numeric(1)
  )
}

column_trimmed_means <- function(population, trim_fraction) {
  vapply(
    seq_len(ncol(population)),
    function(column_index) {
      mean(population[, column_index], trim = trim_fraction)
    },
    numeric(1)
  )
}

harrell_davis_weights <- function(sample_size, probability) {
  m <- sample_size + 1
  cumulative_weights <- pbeta(
    (0:sample_size) / sample_size,
    probability * m,
    (1.0 - probability) * m
  )

  cumulative_weights[-1L] - cumulative_weights[-m]
}

harrell_davis_quantile <- function(values, weights) {
  sorted_values <- sort(values, na.last = TRUE)
  positive_weights <- weights > 0

  sum(sorted_values[positive_weights] * weights[positive_weights])
}

evaluate_objective <- function(objective_function, x) {
  value <- objective_function(x)

  if (!is.numeric(value) || length(value) != 1L) {
    stop(
      "The objective function must return one numeric value.",
      call. = FALSE
    )
  }

  if (!is.finite(value)) {
    return(Inf)
  }

  as.numeric(value)
}

validate_method_no_inputs <- function(
    population_size,
    max_iterations,
    dimension,
    objective_function,
    progress_interval) {

  if (length(population_size) != 1L ||
      !is.numeric(population_size) ||
      !is.finite(population_size) ||
      population_size < 2 ||
      population_size != as.integer(population_size)) {
    stop(
      "population_size must be an integer greater than or equal to 2.",
      call. = FALSE
    )
  }

  if (length(max_iterations) != 1L ||
      !is.numeric(max_iterations) ||
      !is.finite(max_iterations) ||
      max_iterations < 1 ||
      max_iterations != as.integer(max_iterations)) {
    stop("max_iterations must be a positive integer.", call. = FALSE)
  }

  if (length(dimension) != 1L ||
      !is.numeric(dimension) ||
      !is.finite(dimension) ||
      dimension < 1 ||
      dimension != as.integer(dimension)) {
    stop("dimension must be a positive integer.", call. = FALSE)
  }

  if (!is.function(objective_function)) {
    stop("objective_function must be a function.", call. = FALSE)
  }

  if (length(progress_interval) != 1L ||
      !is.numeric(progress_interval) ||
      !is.finite(progress_interval) ||
      progress_interval < 1 ||
      progress_interval != as.integer(progress_interval)) {
    stop("progress_interval must be a positive integer.", call. = FALSE)
  }
}

# -------------------------------------------------------------------------
# 3. METHoD-NO optimizer
# -------------------------------------------------------------------------

method_no <- function(
    population_size,
    max_iterations,
    lower_bound,
    upper_bound,
    dimension,
    objective_function,
    seed = NULL,
    verbose = TRUE,
    progress_interval = 1L) {

  validate_method_no_inputs(
    population_size = population_size,
    max_iterations = max_iterations,
    dimension = dimension,
    objective_function = objective_function,
    progress_interval = progress_interval
  )

  population_size <- as.integer(population_size)
  max_iterations <- as.integer(max_iterations)
  dimension <- as.integer(dimension)
  progress_interval <- as.integer(progress_interval)

  lower_bound <- normalize_bounds(
    lower_bound,
    dimension,
    "lower_bound"
  )
  upper_bound <- normalize_bounds(
    upper_bound,
    dimension,
    "upper_bound"
  )

  if (any(lower_bound >= upper_bound)) {
    stop(
      "Every lower bound must be smaller than its upper bound.",
      call. = FALSE
    )
  }

  if (!is.null(seed)) {
    set.seed(seed)
  }

  population <- initialize_population(
    population_size = population_size,
    dimension = dimension,
    lower_bound = lower_bound,
    upper_bound = upper_bound
  )

  objective_values <- vapply(
    seq_len(population_size),
    function(i) evaluate_objective(objective_function, population[i, ]),
    numeric(1)
  )

  best_index <- which.min(objective_values)
  best_fitness <- objective_values[best_index]
  convergence <- numeric(max_iterations)

  for (iteration in seq_len(max_iterations)) {
    progress_ratio <- iteration / max_iterations

    learning_rate <- 0.5 + runif(1) * (1.0 - progress_ratio)
    trim_fraction <- 0.1 + progress_ratio * 0.4
    quantile_probability <- 0.7 - progress_ratio * 0.4

    hd_weights <- harrell_davis_weights(
      sample_size = population_size,
      probability = quantile_probability
    )

    # Version counters prevent reuse of stale cached statistics.
    population_version <- 0L
    objective_version <- 0L

    median_cache <- NULL
    median_cache_version <- -1L

    trimmed_mean_cache <- NULL
    trimmed_mean_cache_version <- -1L

    hd_threshold_cache <- NA_real_
    hd_threshold_cache_version <- -1L

    no_bounds_cache <- NULL
    no_bounds_cache_version <- -1L

    for (solution_index in seq_len(population_size)) {
      current_best_solution <- population[best_index, ]
      interaction_factor <- sample.int(2L, 1L)

      # Phase 1: robust central-tendency guidance
      if (runif(1) > 0.5) {
        if (median_cache_version != population_version) {
          median_cache <- column_medians_fast(population)
          median_cache_version <- population_version
        }

        candidate_solution <-
          population[solution_index, ] +
          runif(dimension) *
          (current_best_solution - interaction_factor * median_cache)
      } else {
        if (trimmed_mean_cache_version != population_version) {
          trimmed_mean_cache <- column_trimmed_means(
            population,
            trim_fraction
          )
          trimmed_mean_cache_version <- population_version
        }

        candidate_solution <-
          population[solution_index, ] +
          runif(dimension) *
          (current_best_solution - interaction_factor * trimmed_mean_cache)
      }

      candidate_solution <- clamp_to_bounds(
        candidate_solution,
        lower_bound,
        upper_bound
      )
      candidate_fitness <- evaluate_objective(
        objective_function,
        candidate_solution
      )

      if (candidate_fitness < objective_values[solution_index]) {
        population[solution_index, ] <- candidate_solution
        objective_values[solution_index] <- candidate_fitness
        population_version <- population_version + 1L
        objective_version <- objective_version + 1L

        if (candidate_fitness < best_fitness) {
          best_fitness <- candidate_fitness
          best_index <- solution_index
        }
      }

      # Phase 2: Harrell-Davis threshold guidance
      if (hd_threshold_cache_version != objective_version) {
        hd_threshold_cache <- harrell_davis_quantile(
          objective_values,
          hd_weights
        )
        hd_threshold_cache_version <- objective_version
      }

      reference_pool <- which(objective_values <= hd_threshold_cache)
      reference_index <- if (length(reference_pool) == 0L) {
        best_index
      } else {
        reference_pool[sample.int(length(reference_pool), 1L)]
      }

      if (objective_values[solution_index] <
          objective_values[reference_index]) {
        direction <-
          population[solution_index, ] - population[reference_index, ]
      } else {
        direction <-
          population[reference_index, ] - population[solution_index, ]
      }

      candidate_solution <-
        population[solution_index, ] +
        learning_rate * runif(dimension) * direction

      candidate_solution <- clamp_to_bounds(
        candidate_solution,
        lower_bound,
        upper_bound
      )
      candidate_fitness <- evaluate_objective(
        objective_function,
        candidate_solution
      )

      if (candidate_fitness < objective_values[solution_index]) {
        population[solution_index, ] <- candidate_solution
        objective_values[solution_index] <- candidate_fitness
        population_version <- population_version + 1L
        objective_version <- objective_version + 1L

        if (candidate_fitness < best_fitness) {
          best_fitness <- candidate_fitness
          best_index <- solution_index
        }
      }

      # Phase 3: NO interval guidance
      if (no_bounds_cache_version != population_version) {
        no_bounds_cache <- no_bounds_all_cols(population)
        no_bounds_cache_version <- population_version
      }

      no_lower_bound <- no_bounds_cache[1L, ]
      no_upper_bound <- no_bounds_cache[2L, ]
      no_step <- no_lower_bound +
        runif(1) * (no_upper_bound - no_lower_bound)

      if (runif(1) < 0.5) {
        candidate_solution <-
          population[solution_index, ] + learning_rate * no_step
      } else {
        candidate_solution <-
          population[solution_index, ] - learning_rate * no_step
      }

      candidate_solution <- clamp_to_bounds(
        candidate_solution,
        lower_bound,
        upper_bound
      )
      candidate_fitness <- evaluate_objective(
        objective_function,
        candidate_solution
      )

      if (candidate_fitness < objective_values[solution_index]) {
        population[solution_index, ] <- candidate_solution
        objective_values[solution_index] <- candidate_fitness
        population_version <- population_version + 1L
        objective_version <- objective_version + 1L

        if (candidate_fitness < best_fitness) {
          best_fitness <- candidate_fitness
          best_index <- solution_index
        }
      }
    }

    convergence[iteration] <- best_fitness

    should_print <-
      verbose &&
      (iteration == 1L ||
       iteration == max_iterations ||
       iteration %% progress_interval == 0L)

    if (should_print) {
      cat(
        sprintf(
          "Iteration %d/%d | Best fitness: %.12e\n",
          iteration,
          max_iterations,
          best_fitness
        )
      )
    }
  }

  best_solution <- population[best_index, ]

  result <- list(
    best_solution = best_solution,
    best_fitness = best_fitness,
    convergence = convergence,
    population = population,
    objective_values = objective_values,
    function_evaluations = population_size * (1L + 3L * max_iterations),
    settings = list(
      population_size = population_size,
      max_iterations = max_iterations,
      lower_bound = lower_bound,
      upper_bound = upper_bound,
      dimension = dimension,
      seed = seed
    )
  )

  # Original output names are retained for backward compatibility.
  result$Best_P <- best_solution
  result$FVAL <- best_fitness
  result$BestFVALIter <- convergence
  result$pop <- population

  class(result) <- c("method_no_result", "list")
  result
}

METHoD_NO <- function(
    N,
    M_Iter,
    LB,
    UB,
    Dim,
    F_obj,
    seed = NULL,
    verbose = TRUE,
    progress_interval = 1L) {

  method_no(
    population_size = N,
    max_iterations = M_Iter,
    lower_bound = LB,
    upper_bound = UB,
    dimension = Dim,
    objective_function = F_obj,
    seed = seed,
    verbose = verbose,
    progress_interval = progress_interval
  )
}

print.method_no_result <- function(x, ...) {
  cat("METHoD-NO optimization result\n")
  cat(sprintf("Best fitness: %.12e\n", x$best_fitness))
  cat("Best solution:\n")
  print(x$best_solution)
  invisible(x)
}

plot.method_no_result <- function(x, ...) {
  plot(
    seq_along(x$convergence),
    x$convergence,
    type = "l",
    log = "y",
    xlab = "Iteration",
    ylab = "Best fitness",
    ...
  )
}

# -------------------------------------------------------------------------
# 4. Standard continuous benchmark functions
# -------------------------------------------------------------------------

sphere_function <- function(x) {
  sum(x^2)
}

rosenbrock_function <- function(x) {
  if (length(x) < 2L) {
    stop("Rosenbrock requires at least two variables.", call. = FALSE)
  }

  sum(
    100.0 * (x[-1L] - x[-length(x)]^2)^2 +
      (1.0 - x[-length(x)])^2
  )
}

rastrigin_function <- function(x) {
  10.0 * length(x) + sum(x^2 - 10.0 * cos(2.0 * pi * x))
}

ackley_function <- function(x) {
  dimension <- length(x)

  -20.0 * exp(-0.2 * sqrt(sum(x^2) / dimension)) -
    exp(sum(cos(2.0 * pi * x)) / dimension) +
    20.0 + exp(1.0)
}

griewank_function <- function(x) {
  indices <- seq_along(x)
  sum(x^2) / 4000.0 - prod(cos(x / sqrt(indices))) + 1.0
}

# -------------------------------------------------------------------------
# 5. Constraint handling and engineering design problems
# -------------------------------------------------------------------------

quadratic_penalty <- function(
    objective_value,
    constraints,
    scales = 1.0,
    penalty_factor = 1.0e12) {

  if (length(scales) == 1L) {
    scales <- rep(scales, length(constraints))
  }

  if (length(scales) != length(constraints) || any(scales <= 0)) {
    stop(
      "scales must be positive and match the number of constraints.",
      call. = FALSE
    )
  }

  normalized_violation <- pmax(constraints / scales, 0.0)
  objective_value + penalty_factor * sum(normalized_violation^2)
}

constraint_report <- function(
    constraint_values,
    constraint_names = NULL,
    tolerance = 1.0e-8) {

  if (is.null(constraint_names)) {
    constraint_names <- paste0("g", seq_along(constraint_values))
  }

  data.frame(
    constraint = constraint_names,
    value = as.numeric(constraint_values),
    satisfied = constraint_values <= tolerance,
    row.names = NULL
  )
}

# Pressure vessel design ---------------------------------------------------

pressure_vessel_decode <- function(x) {
  design <- as.numeric(x)
  thickness_increment <- 0.0625
  design[1:2] <- round(design[1:2] / thickness_increment) *
    thickness_increment
  design
}

pressure_vessel_cost <- function(x) {
  design <- pressure_vessel_decode(x)
  shell_thickness <- design[1]
  head_thickness <- design[2]
  inner_radius <- design[3]
  cylinder_length <- design[4]

  0.6224 * shell_thickness * inner_radius * cylinder_length +
    1.7781 * head_thickness * inner_radius^2 +
    3.1661 * shell_thickness^2 * cylinder_length +
    19.84 * shell_thickness^2 * inner_radius
}

pressure_vessel_constraints <- function(x) {
  design <- pressure_vessel_decode(x)
  shell_thickness <- design[1]
  head_thickness <- design[2]
  inner_radius <- design[3]
  cylinder_length <- design[4]

  c(
    0.0193 * inner_radius - shell_thickness,
    0.00954 * inner_radius - head_thickness,
    1296000 -
      pi * inner_radius^2 * cylinder_length -
      (4.0 / 3.0) * pi * inner_radius^3,
    cylinder_length - 240.0
  )
}

pressure_vessel_objective <- function(x) {
  quadratic_penalty(
    objective_value = pressure_vessel_cost(x),
    constraints = pressure_vessel_constraints(x),
    scales = c(1.0, 1.0, 1296000.0, 240.0),
    penalty_factor = 1.0e12
  )
}

# Welded beam design -------------------------------------------------------

welded_beam_metrics <- function(x) {
  weld_thickness <- x[1]
  weld_length <- x[2]
  beam_height <- x[3]
  beam_thickness <- x[4]

  applied_load <- 6000.0
  beam_length <- 14.0
  elastic_modulus <- 30.0e6
  shear_modulus <- 12.0e6

  primary_shear <-
    applied_load / (sqrt(2.0) * weld_thickness * weld_length)

  bending_moment <-
    applied_load * (beam_length + weld_length / 2.0)

  radial_distance <- sqrt(
    weld_length^2 / 4.0 +
      ((weld_thickness + beam_height) / 2.0)^2
  )

  polar_moment <-
    2.0 * sqrt(2.0) * weld_thickness * weld_length *
    (
      weld_length^2 / 12.0 +
        ((weld_thickness + beam_height) / 2.0)^2
    )

  secondary_shear <- bending_moment * radial_distance / polar_moment

  shear_stress <- sqrt(
    primary_shear^2 +
      2.0 * primary_shear * secondary_shear *
        weld_length / (2.0 * radial_distance) +
      secondary_shear^2
  )

  normal_stress <-
    6.0 * applied_load * beam_length /
    (beam_thickness * beam_height^2)

  tip_deflection <-
    4.0 * applied_load * beam_length^3 /
    (elastic_modulus * beam_height^3 * beam_thickness)

  critical_buckling_load <-
    4.013 * elastic_modulus *
    sqrt(beam_height^2 * beam_thickness^6 / 36.0) /
    beam_length^2 *
    (
      1.0 -
        beam_height / (2.0 * beam_length) *
        sqrt(elastic_modulus / (4.0 * shear_modulus))
    )

  c(
    shear_stress = shear_stress,
    normal_stress = normal_stress,
    tip_deflection = tip_deflection,
    critical_buckling_load = critical_buckling_load
  )
}

welded_beam_cost <- function(x) {
  weld_thickness <- x[1]
  weld_length <- x[2]
  beam_height <- x[3]
  beam_thickness <- x[4]

  1.10471 * weld_thickness^2 * weld_length +
    0.04811 * beam_height * beam_thickness * (14.0 + weld_length)
}

welded_beam_constraints <- function(x) {
  metrics <- welded_beam_metrics(x)
  weld_thickness <- x[1]
  weld_length <- x[2]
  beam_height <- x[3]
  beam_thickness <- x[4]

  c(
    metrics["shear_stress"] - 13600.0,
    metrics["normal_stress"] - 30000.0,
    weld_thickness - beam_thickness,
    0.10471 * weld_thickness^2 +
      0.04811 * beam_height * beam_thickness *
        (14.0 + weld_length) - 5.0,
    0.125 - weld_thickness,
    metrics["tip_deflection"] - 0.25,
    6000.0 - metrics["critical_buckling_load"]
  )
}

welded_beam_objective <- function(x) {
  quadratic_penalty(
    objective_value = welded_beam_cost(x),
    constraints = welded_beam_constraints(x),
    scales = c(13600.0, 30000.0, 1.0, 5.0, 0.125, 0.25, 6000.0),
    penalty_factor = 1.0e12
  )
}

# -------------------------------------------------------------------------
# 6. Reproducible example functions
# -------------------------------------------------------------------------

run_quick_example <- function() {
  cat("\nQuick example: 10-dimensional Sphere function\n")

  result <- method_no(
    population_size = 20,
    max_iterations = 50,
    lower_bound = -100,
    upper_bound = 100,
    dimension = 10,
    objective_function = sphere_function,
    seed = 2026,
    verbose = TRUE,
    progress_interval = 10
  )

  print(result)
  invisible(result)
}

run_benchmark_examples <- function() {
  benchmark_problems <- list(
    Sphere = list(
      objective = sphere_function,
      lower_bound = -100.0,
      upper_bound = 100.0
    ),
    Rosenbrock = list(
      objective = rosenbrock_function,
      lower_bound = -30.0,
      upper_bound = 30.0
    ),
    Rastrigin = list(
      objective = rastrigin_function,
      lower_bound = -5.12,
      upper_bound = 5.12
    ),
    Ackley = list(
      objective = ackley_function,
      lower_bound = -32.768,
      upper_bound = 32.768
    ),
    Griewank = list(
      objective = griewank_function,
      lower_bound = -600.0,
      upper_bound = 600.0
    )
  )

  dimension <- 30
  results <- vector("list", length(benchmark_problems))
  names(results) <- names(benchmark_problems)

  for (problem_name in names(benchmark_problems)) {
    problem <- benchmark_problems[[problem_name]]
    cat("\nRunning", problem_name, "...\n")

    results[[problem_name]] <- method_no(
      population_size = 30,
      max_iterations = 200,
      lower_bound = problem$lower_bound,
      upper_bound = problem$upper_bound,
      dimension = dimension,
      objective_function = problem$objective,
      seed = 2026,
      verbose = FALSE
    )

    cat(
      sprintf(
        "%s best fitness: %.12e\n",
        problem_name,
        results[[problem_name]]$best_fitness
      )
    )
  }

  summary_table <- data.frame(
    problem = names(results),
    best_fitness = vapply(
      results,
      function(result) result$best_fitness,
      numeric(1)
    ),
    row.names = NULL
  )

  cat("\nBenchmark summary:\n")
  print(summary_table)
  invisible(results)
}

run_pressure_vessel_example <- function() {
  cat("\nEngineering example 1: pressure vessel design\n")

  result <- method_no(
    population_size = 40,
    max_iterations = 500,
    lower_bound = c(0.0625, 0.0625, 10.0, 10.0),
    upper_bound = c(6.1875, 6.1875, 200.0, 200.0),
    dimension = 4,
    objective_function = pressure_vessel_objective,
    seed = 2026,
    verbose = TRUE,
    progress_interval = 50
  )

  best_design <- pressure_vessel_decode(result$best_solution)
  names(best_design) <- c(
    "shell_thickness",
    "head_thickness",
    "inner_radius",
    "cylinder_length"
  )

  constraints <- pressure_vessel_constraints(best_design)

  cat("\nBest decoded design:\n")
  print(best_design)
  cat(sprintf("Raw fabrication cost: %.10f\n", pressure_vessel_cost(best_design)))
  cat(sprintf("Penalized fitness: %.10f\n", result$best_fitness))
  cat("\nConstraint report:\n")
  print(
    constraint_report(
      constraints,
      c(
        "shell thickness",
        "head thickness",
        "minimum volume",
        "maximum length"
      ),
      tolerance = 1.0e-2
    )
  )

  invisible(result)
}

run_welded_beam_example <- function() {
  cat("\nEngineering example 2: welded beam design\n")

  result <- method_no(
    population_size = 40,
    max_iterations = 500,
    lower_bound = c(0.125, 0.1, 0.1, 0.125),
    upper_bound = c(2.0, 10.0, 10.0, 10.0),
    dimension = 4,
    objective_function = welded_beam_objective,
    seed = 2026,
    verbose = TRUE,
    progress_interval = 50
  )

  best_design <- result$best_solution
  names(best_design) <- c(
    "weld_thickness",
    "weld_length",
    "beam_height",
    "beam_thickness"
  )

  constraints <- welded_beam_constraints(best_design)

  cat("\nBest design:\n")
  print(best_design)
  cat(sprintf("Raw fabrication cost: %.10f\n", welded_beam_cost(best_design)))
  cat(sprintf("Penalized fitness: %.10f\n", result$best_fitness))
  cat("\nEngineering metrics:\n")
  print(welded_beam_metrics(best_design))
  cat("\nConstraint report:\n")
  print(
    constraint_report(
      constraints,
      c(
        "maximum shear stress",
        "maximum normal stress",
        "weld-to-beam geometry",
        "maximum auxiliary cost",
        "minimum weld thickness",
        "maximum tip deflection",
        "minimum buckling load"
      )
    )
  )

  invisible(result)
}

# -------------------------------------------------------------------------
# 7. Command-line entry point
# -------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  arguments <- commandArgs(trailingOnly = TRUE)
  selected_example <- if (length(arguments) == 0L) "quick" else arguments[1]

  switch(
    selected_example,
    quick = run_quick_example(),
    benchmarks = run_benchmark_examples(),
    pressure_vessel = run_pressure_vessel_example(),
    welded_beam = run_welded_beam_example(),
    all = {
      run_benchmark_examples()
      run_pressure_vessel_example()
      run_welded_beam_example()
    },
    stop(
      paste0(
        "Unknown example: ", selected_example, "\n",
        "Use one of: quick, benchmarks, pressure_vessel, welded_beam, all"
      ),
      call. = FALSE
    )
  )
}
