# Tests for exact Stan engine optimizations:
#   1. Internal-only z_drift allocation (no phantom tip z_drift parameters)
#   2. Single `A \ b` vector solve outside the unique-branch-length loop
#   3. Closed-form Lyapunov, matrix exponential, and Cholesky for J = 1, 2, 3

make_sim_problem <- function(n_tips, n_traits, seed = 1L, star = FALSE) {
  withr::with_seed(seed, {
    if (star) {
      tree <- ape::stree(n_tips, type = "star")
      tree$edge.length <- stats::runif(nrow(tree$edge), 0.2, 1.0)
      tree$root.edge <- 0
    } else {
      tree <- ape::rcoal(n_tips)
    }
    df <- data.frame(id = tree$tip.label)
    vars <- list()
    for (j in seq_len(n_traits)) {
      nm <- paste0("v", j)
      df[[nm]] <- stats::rnorm(n_tips)
      vars[[nm]] <- "normal"
    }
    list(data = df, variables = vars, tree = tree)
  })
}

test_that("generated Stan code uses single A\\b solve and closed forms", {
  for (j in 1:4) {
    prob <- make_sim_problem(n_tips = 6, n_traits = j, seed = j)
    sc <- coev_make_stancode(
      data = prob$data,
      variables = prob$variables,
      id = "id",
      tree = prob$tree
    )
    # Never solve A \ add_diag(...) inside the branch loop
    expect_false(grepl("A \\\\ add_diag", sc))
    expect_false(grepl("A_solve_cache", sc))
    expect_true(grepl("b_delta_cache", sc))
    # Never allocate N_seg - 1 z_drift slots
    expect_false(grepl("N_seg - 1\\] vector\\[J\\] z_drift", sc))
    expect_true(grepl("array\\[N_tree, N_int\\] vector\\[J\\] z_drift;", sc))

    if (j <= 3) {
      expect_false(
        grepl("matrix_exp\\(A \\* unique_lengths", sc),
        info = paste("J =", j, "should use closed-form branch cache")
      )
    } else {
      expect_true(
        grepl("matrix_exp\\(A \\* unique_lengths", sc),
        info = "J >= 4 should use matrix_exp fallback"
      )
    }
  }
})

test_that("closed-form J = 1, 2, 3, 4 match exact R SDE math", {
  skip_on_cran()
  skip_if_not_installed("cmdstanr")
  skip_if(
    inherits(try(cmdstanr::cmdstan_path(), silent = TRUE), "try-error"),
    message = "CmdStan not configured"
  )

  configs <- list(
    list(j = 1L, star = FALSE, seed = 11L),
    list(j = 2L, star = FALSE, seed = 22L),
    list(j = 3L, star = FALSE, seed = 33L),
    list(j = 4L, star = FALSE, seed = 44L),
    list(j = 2L, star = TRUE,  seed = 55L)
  )

  for (cfg in configs) {
    prob <- make_sim_problem(
      n_tips = 6, n_traits = cfg$j, seed = cfg$seed, star = cfg$star
    )
    sc <- coev_make_stancode(
      data = prob$data, variables = prob$variables, id = "id", tree = prob$tree
    )
    sd <- coev_make_standata(
      data = prob$data, variables = prob$variables, id = "id", tree = prob$tree
    )
    fit <- compile_with_methods(sc, sd)
    n_upars <- ncol(posterior::as_draws_matrix(
      fit$unconstrain_draws(draws = fit$draws())
    ))

    # Probe the first transition with zero innovations. Scaling A by 1/dt
    # fixes A * dt independently of the simulated tree's branch lengths.
    dt_first <- sd$ts[1, 2]
    pars <- fit$constrain_variables(rep(0, n_upars))
    expect_length(pars$z_drift, cfg$j * (sd$N_seg - sd$N_tips - 1L))
    first_eta <- function(rates, root, cross = 0, intercept = 0) {
      pars$A_diag[] <- -rates / dt_first
      pars$eta_anc[] <- root
      pars$b[] <- intercept
      if (cfg$j > 1L) pars$A_offdiag[1] <- cross / dt_first
      u <- fit$unconstrain_variables(pars)
      out <- fit$constrain_variables(u, transformed_parameters = TRUE)
      array(out$eta, c(sd$N_tree, sd$N_seg, cfg$j))[1, sd$node_seq[1, 2], ]
    }
    if (cfg$j == 1L) {
      eta <- first_eta(1e-14, 0, intercept = 1)
      expect_equal(eta / dt_first, -expm1(-1e-14) / 1e-14, tolerance = 1e-13)
    } else if (cfg$j == 2L) {
      eta <- first_eta(c(0.1, 1e9), c(1, 0))
      expect_equal(eta[1], exp(-0.1), tolerance = 1e-12)
    } else if (cfg$j == 3L) {
      # A Jordan block with a repeated slow rate and a stiff third mode.
      # Check both sides of the scaling and matrix_exp thresholds.
      scales <- outer(c(0.0625, 0.125, 32, 1e6), c(1 - 1e-7, 1 + 1e-7))
      for (scale in scales) {
        cross <- scale / 4
        eta <- first_eta(c(1, 1, 1 + 1.5 * scale), c(0, 1, 0), cross)
        expect_equal(eta, c(cross, 1, 0) * exp(-1), tolerance = 1e-9)
      }
      eta <- first_eta(c(10, 1e5, 1e9), c(1, 0, 0))
      expect_equal(eta[1], exp(-10), tolerance = 1e-7)
    }

    # Test u = 0 (isotropic repeated-eigenvalue boundary A = -I), a stiff
    # diagonal point (triggers exp(mu*dt) underflow / cosh overflow if
    # unshifted), and random unconstrained points (complex & non-stationary A)
    u_stiff <- rep(0, n_upars)
    u_stiff[cfg$j] <- 8.5
    if (cfg$j > 1L) u_stiff[cfg$j + 1L] <- 0.3
    withr::with_seed(cfg$seed, {
      pts <- c(
        list(rep(0, n_upars), u_stiff),
        lapply(1:4, function(i) stats::rnorm(n_upars, 0, 0.8))
      )
    })

    if (cfg$j == 2L) {
      # A tiny diagonal need not make the Lyapunov operator singular.
      # Check both trait orders with the residual and traversal tests below.
      for (k in 1:2) {
        u_small <- rep(0, n_upars)
        u_small[k] <- log(1e-17)
        u_small[3:4] <- c(-1, 1)
        pts <- c(pts, list(u_small))
      }
    }

    # Singular A (det(A) == 0) must reject in transformed parameters rather
    # than silently propagating NaNs through closed-form Cholesky
    if (cfg$j >= 2L) {
      u_sing <- rep(0, n_upars)
      u_sing[cfg$j + 1L] <- 1
      u_sing[2L * cfg$j] <- 1
      expect_error(
        fit$constrain_variables(u_sing, transformed_parameters = TRUE)
      )
    }

    for (u in pts) {
      # Gradients must be finite everywhere (including isotropic u = 0)
      gr <- fit$grad_log_prob(u, jacobian = TRUE)
      expect_true(all(is.finite(gr)))

      cons <- fit$constrain_variables(u, transformed_parameters = TRUE)
      j_dim <- cfg$j
      a_mat <- matrix(cons$A, j_dim, j_dim)
      q_mat <- matrix(cons$Q, j_dim, j_dim)
      q_inf <- matrix(cons$Q_inf, j_dim, j_dim)
      b_vec <- as.numeric(cons$b)

      # 1. Exact Lyapunov equation residual A Q_inf + Q_inf A' + Q == 0
      lyap_err <- max(abs(a_mat %*% q_inf + q_inf %*% t(a_mat) + q_mat))
      expect_lt(lyap_err, 1e-10)

      # 2. Independent R pre-order traversal check of eta, VCV_tips, L_VCV_tips
      eta_stan <- array(
        cons$eta, c(sd$N_tree, sd$N_seg, j_dim)
      )[1, , , drop = FALSE]
      vcv_stan <- array(cons$VCV_tips, c(sd$N_tree, sd$N_seg, j_dim, j_dim))
      lvcv_stan <- array(
        cons$L_VCV_tips, c(sd$N_tree, sd$N_seg, j_dim, j_dim)
      )
      n_int <- sd$N_seg - 1L - sd$N_tips
      z_dr <- if (n_int > 0L) {
        array(cons$z_drift, c(sd$N_tree, n_int, j_dim))
      } else {
        array(0, c(sd$N_tree, 0L, j_dim))
      }

      eta_r <- matrix(0, sd$N_seg, j_dim)
      eta_r[sd$node_seq[1, 1], ] <- as.numeric(cons$eta_anc)
      int_counter <- 0L
      for (i in 2:sd$N_seg) {
        nd <- sd$node_seq[1, i]
        pa <- sd$parent[1, i]
        dt <- sd$ts[1, i]
        phi <- as.matrix(Matrix::expm(a_mat * dt))
        vcv_r <- q_inf - phi %*% q_inf %*% t(phi)
        vcv_r <- 0.5 * (vcv_r + t(vcv_r))
        lvcv_r <- t(chol(vcv_r))
        b_del <- as.vector((phi - diag(j_dim)) %*% solve(a_mat, b_vec))
        if (sd$tip[1, i] == 0L) {
          int_counter <- int_counter + 1L
          eta_r[nd, ] <- as.vector(
            phi %*% eta_r[pa, ] + b_del + lvcv_r %*% z_dr[1, int_counter, ]
          )
        } else {
          eta_r[nd, ] <- as.vector(phi %*% eta_r[pa, ] + b_del)
          expect_lt(max(abs(vcv_stan[1, nd, , ] - vcv_r)), 1e-10)
          expect_lt(max(abs(lvcv_stan[1, nd, , ] - lvcv_r)), 1e-10)
        }
      }
      expect_lt(max(abs(eta_stan[1, , ] - eta_r)), 1e-10)
    }
  }
})

test_that("Stan and JAX logp/gradients agree for J = 1, 3, and star tree", {
  skip_on_cran()
  skip_if_not(identical(Sys.getenv("COEVOLVE_EXTENDED_TESTS"), "true"))
  skip_if_not(coevolve:::check_jax_available())
  skip_if_not_installed("cmdstanr")
  skip_if(
    inherits(try(cmdstanr::cmdstan_path(), silent = TRUE), "try-error"),
    message = "CmdStan not configured"
  )

  for (cfg in list(list(j = 1L, star = FALSE),
                   list(j = 3L, star = FALSE),
                   list(j = 2L, star = TRUE))) {
    prob <- make_sim_problem(
      n_tips = 6, n_traits = cfg$j, seed = 70L + cfg$j, star = cfg$star
    )
    res <- coevolve:::compare_stan_jax_logprob(
      data = prob$data,
      variables = prob$variables,
      id = "id",
      tree = prob$tree,
      estimate_correlated_drift = cfg$j > 1L,
      prior_only = FALSE,
      n_points = 3L
    )
    expect_lt(res$offset_sd, 1e-5)
    expect_lt(res$max_grad_diff, 1e-5)
  }
})

test_that("JAX transition agrees with analytic solutions across scales", {
  skip_on_cran()
  skip_if_not(identical(Sys.getenv("COEVOLVE_EXTENDED_TESTS"), "true"))
  skip_if_not(coevolve:::check_jax_available())
  jax <- reticulate::import("jax", convert = FALSE)
  jax$config$update("jax_enable_x64", TRUE)
  np <- reticulate::import("numpy", convert = FALSE)
  model <- coevolve:::load_jax_model_module(convert = FALSE)
  # Separate batches exercise both sides of the norm-based switch.
  for (rate in c(4 - 1e-7, 4 + 1e-7, 1e9)) {
    a <- diag(c(-1, -1, -rate))
    a[1, 2] <- 2
    phi <- model$matrix_exp_batch(np$array(array(a, c(1, 3, 3))))
    actual <- reticulate::py_to_r(np$asarray(phi))[1, , ]
    expected <- diag(exp(diag(a)))
    expected[1, 2] <- 2 * exp(-1)
    expect_equal(actual, expected, tolerance = 1e-7)
  }
})
