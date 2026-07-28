# =========================
# 0) Rcpp derlenebiliyor mu? (en kritik test)
# =========================
if (!requireNamespace("Rcpp", quietly = TRUE)) install.packages("Rcpp")
library(Rcpp)

cat("Testing C++ compilation...\n")
Rcpp::cppFunction('int test_cpp(){ return 1; }', verbose = TRUE)
stopifnot(test_cpp() == 1)
cat("OK: C++ compilation works.\n\n")

# =========================
# 1) NO bounds C++ fonksiyonunu derle (no_bounds_all_cols)
# =========================
Rcpp::cppFunction('
  Rcpp::NumericMatrix no_bounds_all_cols(Rcpp::NumericMatrix X) {
    int N = X.nrow();
    int Dim = X.ncol();
    Rcpp::NumericMatrix out(2, Dim); // row0=lb(0.1), row1=ub(0.9)

    // Precompute dbinom(0:N) for q=0.1 and q=0.9 ONCE per call
    std::vector<double> db01(N+1), db09(N+1);
    for (int k=0; k<=N; k++) {
      db01[k] = R::dbinom(k, N, 0.1, 0);
      db09[k] = R::dbinom(k, N, 0.9, 0);
    }

    auto no_from_sorted_db = [&](const std::vector<double>& xs,
                                 const std::vector<double>& db,
                                 double q) {
      int n = (int)xs.size();
      if (n > 2) {
        double sum_s = 0.0;
        for (int g=1; g<=n-2; g++) {
          double xs_g1 = xs[g]; // R xs[g+1]
          double term  = db[g] * (1.0 - q) + db[g+1] * q;
          sum_s += xs_g1 * term;
        }

        double t1 = (2.0 * db[0] * q + db[1] * q) * xs[0];
        double t2 = (2.0 * (1.0 - q) * db[n] + db[n-1] * (1.0 - q)) * xs[n-1];

        double t3 =
          db[0] * (2.0 - 3.0*q) * xs[1]
          - db[0] * (1.0 - q)   * xs[2]
          - db[n] * q           * xs[n-3]
          + db[n] * (3.0*q - 1.0) * xs[n-2];

        return sum_s + t1 + t2 + t3;
      } else if (n == 2) {
        return (1.0 - q) * xs[0] + q * xs[1];
      } else {
        return xs[0];
      }
    };

    std::vector<double> col(N);

    for (int j=0; j<Dim; j++) {
      for (int i=0; i<N; i++) col[i] = X(i, j);
      std::sort(col.begin(), col.end());

      out(0, j) = no_from_sorted_db(col, db01, 0.1);
      out(1, j) = no_from_sorted_db(col, db09, 0.9);
    }

    return out;
  }
', verbose = FALSE)

stopifnot(exists("no_bounds_all_cols", mode = "function"))
cat("\nOK: no_bounds_all_cols() compiled.\n\n")

# =========================
# 2) Yardımcılar
# =========================
clamp_bounds <- function(x, LB, UB) pmin(UB, pmax(LB, x))

col_medians_fast <- function(X) {
  if (requireNamespace("matrixStats", quietly = TRUE)) {
    matrixStats::colMedians(X)
  } else {
    p <- ncol(X)
    vapply(seq_len(p), function(j) median(X[, j]), numeric(1))
  }
}

col_trimmeans_fast <- function(X, trim) {
  p <- ncol(X)
  vapply(seq_len(p), function(j) mean(X[, j], trim = trim), numeric(1))
}

hd_weights_scalar <- function(n, p) {
  m <- n + 1
  a <- pbeta((0:n) / n, p * m, (1 - p) * m)
  a[-1] - a[-m]
}

hd_scalar_fast <- function(x, w) {
  xs <- sort(x, na.last = TRUE)
  sum(xs * w)
}

# =========================
# 3) Optimizer (Rcpp NO açık)
# =========================
METHoD_NO <- function(N, M_Iter, LB, UB, Dim, F_obj) {

  initialization <- function(N, Dim, UB, LB) {
    B_no <- length(UB)
    X <- matrix(0, nrow = N, ncol = Dim)
    if (B_no == 1) {
      X <- matrix(runif(N * Dim, min = LB, max = UB), nrow = N, ncol = Dim)
    } else {
      for (d in 1:Dim) X[, d] <- runif(N, min = LB[d], max = UB[d])
    }
    X
  }

  X <- initialization(N, Dim, UB, LB)
  obj <- vapply(seq_len(N), function(i) F_obj(X[i, ]), numeric(1))
  BestFVALIter <- numeric(M_Iter)

  best_idx <- which.min(obj)
  best_val <- obj[best_idx]

  for (gen in 1:M_Iter) {

    learning_rate   <- 0.5 + runif(1) * (1 - gen / M_Iter)
    trim_factor     <- 0.1 + (gen / M_Iter) * 0.4
    quantile_factor <- 0.7 - (gen / M_Iter) * 0.4

    w_hd <- hd_weights_scalar(n = N, p = quantile_factor)

    # ----- cache state (reset each generation) -----
    X_dirty   <- TRUE
    obj_dirty <- TRUE

    med_cache <- NULL
    tr_cache  <- NULL

    hd_thr_cache <- NA_real_
    bounds_cache <- NULL

    for (i in 1:N) {

      best_sol <- X[best_idx, ]
      IF <- sample.int(2, 1)

      # ---------------- Phase 1 ----------------
      if (runif(1) > 0.5) {
        if (X_dirty || is.null(med_cache)) {
          med_cache <- col_medians_fast(X)
        }
        NewSol <- X[i, ] + runif(Dim) * (best_sol - IF * med_cache)
      } else {
        if (X_dirty || is.null(tr_cache)) {
          tr_cache <- col_trimmeans_fast(X, trim = trim_factor)
        }
        NewSol <- X[i, ] + runif(Dim) * (best_sol - IF * tr_cache)
      }

      NewSol <- clamp_bounds(NewSol, LB, UB)
      NewObj <- F_obj(NewSol)

      if (NewObj < obj[i]) {
        X[i, ] <- NewSol
        obj[i] <- NewObj

        # state dirtied
        X_dirty   <- TRUE
        obj_dirty <- TRUE

        if (NewObj < best_val) {
          best_val <- NewObj
          best_idx <- i
        }
      } else {
        # no change to X/obj
        X_dirty <- FALSE
      }

      # ---------------- Phase 2 (HD threshold cached) ----------------
      if (obj_dirty || is.na(hd_thr_cache)) {
        hd_thr_cache <- hd_scalar_fast(obj, w_hd)
      }
      best_sols_hd <- which(obj <= hd_thr_cache)
      random_best_hd <- if (length(best_sols_hd) == 0L) best_idx else best_sols_hd[sample.int(length(best_sols_hd), 1)]

      if (obj[i] < obj[random_best_hd]) {
        NewSol <- X[i, ] + learning_rate * runif(Dim) * (X[i, ] - X[random_best_hd, ])
      } else {
        NewSol <- X[i, ] + learning_rate * runif(Dim) * (X[random_best_hd, ] - X[i, ])
      }

      NewSol <- clamp_bounds(NewSol, LB, UB)
      NewObj <- F_obj(NewSol)

      if (NewObj < obj[i]) {
        X[i, ] <- NewSol
        obj[i] <- NewObj

        X_dirty   <- TRUE
        obj_dirty <- TRUE

        if (NewObj < best_val) {
          best_val <- NewObj
          best_idx <- i
        }
      } else {
        # if nothing changed in phase2, obj may or may not be dirty from phase1
        # do not force dirty here
      }

      # ---------------- Phase 3 (NO bounds cached) ----------------
      r2 <- runif(1); r3 <- runif(1)

      if (X_dirty || is.null(bounds_cache)) {
        bounds_cache <- no_bounds_all_cols(X)  # 2 x Dim (C++)
        X_dirty <- FALSE
      }

      lb_no <- bounds_cache[1, ]
      ub_no <- bounds_cache[2, ]

      step_vec <- (ub_no - lb_no) * r2 + lb_no
      NewSol <- if (r3 < 0.5) X[i, ] + learning_rate * step_vec else X[i, ] - learning_rate * step_vec

      NewSol <- clamp_bounds(NewSol, LB, UB)
      NewObj <- F_obj(NewSol)

      if (NewObj < obj[i]) {
        X[i, ] <- NewSol
        obj[i] <- NewObj

        X_dirty   <- TRUE
        obj_dirty <- TRUE

        if (NewObj < best_val) {
          best_val <- NewObj
          best_idx <- i
        }
      }
    }

    BestFVALIter[gen] <- best_val
    cat(sprintf("At iteration %d the best solution fitness is %e\n", gen, best_val))
  }

  list(Best_P = X[best_idx, ], FVAL = obj[best_idx], BestFVALIter = BestFVALIter, pop = X)
}

