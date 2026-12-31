tree_example <- function(mixed) {
  tree <- ape::read.tree(text = "((a:1,b:1):1,(c:0.7,d:0.7):1.3);")
  d <- data.frame(id = c("d", "a", "c", "b"), x = c(2, 1, 4, 3),
                  y = c(3, 2, 1, 5))
  if (mixed) d$y <- ordered(d$y)
  family <- if (mixed) "ordered_logistic" else "normal"
  list(data = d, tree = tree, id = "id",
       variables = list(x = "normal", y = family))
}

test_that("the marginal model is opt-in and restricted to supported data", {
  expect_identical(formals(coev_fit)$marginalize, FALSE)
  x <- tree_example(TRUE)
  expect_error(do.call(coev_fit, c(x, list(marginalize = NA))),
               "must be TRUE or FALSE")
  d <- do.call(coev_make_standata, x)
  v <- x$variables
  can_marginalize <- get("can_marginalize", asNamespace("coevolve"))
  if (utils::packageVersion("cmdstanr") >= "0.9.0") {
    expect_true(can_marginalize(d, v, list()))
  }
  expect_false(can_marginalize(d, rev(v), list()))
  expect_false(can_marginalize(d, rep(v[2], 2), list()))
  expect_false(can_marginalize(d, v, list(init = 0)))
  expect_false(can_marginalize(d, v, list(extra_stanc_args = "--O1")))
  changed <- utils::modifyList(d, list(N_tree = 2L))
  expect_false(can_marginalize(changed, v, list()))
  changed <- utils::modifyList(d, list(N_obs = 5L))
  expect_false(can_marginalize(changed, v, list()))
  expect_false(can_marginalize(within(d, miss[1, 1] <- 1), v, list()))
  expect_false(can_marginalize(within(d, length_index[1, 2] <- 0), v, list()))
})

test_that("the mixed marginal model compiles and recovers draws", {
  skip_on_cran()
  skip_if_not_installed("cmdstanr", minimum_version = "0.9.0")
  skip_if(inherits(try(cmdstanr::cmdstan_path(), silent = TRUE), "try-error"),
          "CmdStan is unavailable")

  # Exercise the installed user header and generated quantities in regular CI.
  args <- list(marginalize = TRUE, chains = 1L, seed = 712L,
               iter_warmup = 100L, iter_sampling = 10L, refresh = 0L)
  fit <- do.call(coev_fit, c(tree_example(TRUE), args))
  expect_true(fit$marginalized)
  expect_match(fit$stan_code, "coev_table2(", fixed = TRUE)
  expect_equal(dim(fit$fit$draws("tip_z", format = "draws_matrix")), c(10, 4))

  p <- extract_samples(fit)
  expect_false("tip_z" %in% names(p))
  expect_equal(dim(p$eta), c(10, 1, 7, 2))
  expect_equal(dim(p$eta_anc), c(10, 1, 2))
  expect_equal(dim(p$z_drift), c(10, 1, 2, 2))
  expect_equal(dim(p$terminal_drift), c(10, 1, 4, 2))
  expect_equal(dim(p$yrep), c(10, 1, 4, 2))
  expect_true(all(is.finite(unlist(p))))
  expect_true(all(p$yrep[, , , 2] %in% 1:4))
})

# Independent dense oracle. At A = -I and Q = I the traits decouple.
# Setting every ordinal innovation to zero fixes all ordinal predictors at
# zero. Condition *jointly* on the tips, retaining cross-node covariance.
check_tree_recovery <- function(fit, mixed) {
  d <- fit$stan_data
  n <- d$N_tips
  size <- d$N_seg
  model <- cmdstanr::cmdstan_model(
    cmdstanr::write_stan_file(fit$stan_code),
    user_header = system.file("stan", "coev_transition.hpp",
                              package = "coevolve")
  )
  init <- list(A_diag = c(-1, -1), A_offdiag = c(0, 0), L_R = diag(2),
               Q_sigma = c(1, 1), b = c(0, 0))
  if (mixed) {
    init$tip_z <- rep(0, n)
    init$c2 <- c(-1, 0, 1)
  }
  # Exercise real, repeated and complex eigenvalues, including a
  # non-symmetric selection matrix and correlated drift.
  for (effect in c(0.2, 0, -0.2)) {
    point <- init
    point$A_offdiag <- c(0.3, effect)
    point$b <- c(0.4, -0.1)
    point$L_R[2, ] <- c(0.6, 0.8)
    if (mixed) point$tip_z <- c(0.4, -0.2, 0.1, -0.8)
    diag_fit <- model$diagnose(data = d, init = list(point), seed = 18L)
    gradients <- diag_fit$gradients()
    expected_n <- if (mixed) 16L else 9L
    testthat::expect_equal(nrow(gradients), expected_n)
    testthat::expect_lt(max(abs(gradients$error)), 1e-5)
  }
  fit$fit <- model$sample(
    data = d, fixed_param = TRUE, init = list(init), seed = 197L,
    chains = 1L, iter_warmup = 0L, iter_sampling = 6000L, refresh = 0L,
    sig_figs = 15L
  )
  p <- extract_samples(fit)
  basis <- diag(size)
  counter <- 0L
  for (i in 2:size) {
    k <- d$node_seq[1, i]
    parent <- d$parent[1, i]
    f <- exp(-d$unique_lengths[d$length_index[1, i]])
    sigma <- sqrt((1 - f^2) / 2)
    basis[k, ] <- f * basis[parent, ]
    basis[k, k] <- sigma
    mu <- f * p$eta[, 1, parent, ]
    if (k > n) {
      counter <- counter + 1L
      testthat::expect_equal(
        p$eta[, 1, k, ], mu + sigma * p$z_drift[, 1, counter, ],
        tolerance = 1e-10
      )
    } else {
      testthat::expect_equal(p$eta[, 1, k, ], mu, tolerance = 1e-10)
      if (mixed) {
        predictor <- mu[, 2] + sigma * p$terminal_drift[, 1, k, 2]
        testthat::expect_lt(max(abs(predictor)), 1e-10)
      }
    }
  }
  tips <- seq_len(n)
  internal <- (n + 1):size
  cov <- tcrossprod(basis)
  gain <- cov[internal, tips] %*% solve(cov[tips, tips])
  expected <- cov[internal, internal] - gain %*% cov[tips, internal]
  y <- d$y[order(d$tip_id), ]
  if (mixed) y[, 2] <- 0
  # Standardize the entire joint draw so errors in off-diagonals count too.
  z <- lapply(1:2, function(j) {
    m <- gain %*% y[, j]
    sweep(p$eta[, 1, internal, j], 2, as.vector(m)) %*% solve(chol(expected))
  })
  z <- do.call(cbind, z)
  testthat::expect_lt(max(abs(colMeans(z))), 0.07)
  testthat::expect_lt(max(abs(stats::cov(z) - diag(ncol(z)))), 0.10)

  # These transitions still have positive innovation variance. The
  # residual parent variance can be smaller than one ulp of the prior.
  init$Q_sigma <- rep(sqrt(0.02), 2)
  for (tip_first in c(TRUE, FALSE)) {
    lengths <- if (tip_first) c("1e-15", "8e-16") else c("8e-16", "1e-15")
    spec <- tree_example(mixed)
    spec$tree <- ape::read.tree(text = paste0(
      "(a:", lengths[1], ",(b:0.5,c:1,d:0.4):", lengths[2], ");"
    ))
    short <- do.call(coev_make_standata, spec)
    # The filter visits root children in reverse node_seq order.
    expected <- if (tip_first) c(5, 6, 1) else c(5, 1, 6)
    testthat::expect_equal(as.integer(short$node_seq[1, 1:3]), expected)
    fit$fit <- model$sample(
      data = short, fixed_param = TRUE, init = list(init), seed = 477L,
      chains = 1L, iter_warmup = 0L, iter_sampling = 1000L, refresh = 0L,
      sig_figs = 16L
    )
    recovered <- extract_samples(fit)
    testthat::expect_true(all(is.finite(unlist(recovered))))
    # Descendant branches are long compared with the internal edge.
    # The conditional variance of its standardized innovation tends to 1.
    z <- recovered$z_drift[, 1, 1, 1]
    testthat::expect_lt(abs(stats::var(z) - 1), 0.2)
    # Conditioning on a pins the root to within one terminal noise SD.
    v <- recovered$VCV_tips[1, 1, 1, 1, 1]
    observed <- stats::var(recovered$eta_anc[, 1, 1])
    testthat::expect_lt(abs(observed / v - 1), 0.2)
  }
}

test_that("marginal fits retain the coevfit schema and joint ancestral law", {
  skip_if_not(identical(Sys.getenv("COEVOLVE_EXTENDED_TESTS"), "true"))
  for (mixed in c(TRUE, FALSE)) {
    spec <- tree_example(mixed)
    args <- list(marginalize = TRUE, chains = 1L, seed = 712L,
                 iter_warmup = 100L, iter_sampling = 30L, refresh = 0L)
    fit <- suppressWarnings(do.call(coev_fit, c(spec, args)))
    expect_true(fit$marginalized)
    expect_s3_class(suppressWarnings(summary(fit)), "coevsummary")
    plots <- suppressWarnings(coev_plot_predictive_check(fit, ndraws = 10L))
    expect_setequal(names(plots), names(spec$variables))
    p <- extract_samples(fit)
    expect_false("tip_z" %in% names(p))
    expect_equal(dim(p$yrep), c(30, 1, 4, 2))
    expect_equal(dim(p$terminal_drift), c(30, 1, 4, 2))
    expect_equal(dim(p$VCV_tips), c(30, 1, 7, 2, 2))
    expect_true(all(is.finite(unlist(p))))
    if (mixed) expect_true(all(p$yrep[, , , 2] %in% 1:4))
    nodes <- coev_ancestral_states(fit, nodes = "all", summary = FALSE)
    expect_equal(unname(nodes$draws), unname(p$eta[, 1, , ]))
    series <- coev_pred_series(fit, ntimes = 3L)
    expect_equal(unname(series[, 1, ]), unname(p$eta_anc[, 1, ]))
    check_tree_recovery(fit, mixed)
  }
})

test_that("nutpie uses the same marginalization eligibility gate", {
  a <- tree_example(TRUE)
  d <- do.call(coev_make_standata, a)
  can_marginalize <- get("can_marginalize", asNamespace("coevolve"))
  eligible <- function(x, args = list()) {
    can_marginalize(x, a$variables, args, "nutpie")
  }
  expect_true(eligible(d))
  expect_false(eligible(d, list(init_mean = 0)))
  expect_false(eligible(d, list(save_warmup = TRUE)))
  expect_false(eligible(utils::modifyList(d, list(N_tree = 2L))))
  star <- utils::modifyList(d, list(N_seg = d$N_tips + 1L))
  expect_false(eligible(star))
  expect_false(eligible(within(d, miss[1, 1] <- 1L)))
})

test_that("JAX marginal densities agree with a dense Gaussian oracle", {
  ns <- asNamespace("coevolve")
  if (!identical(Sys.getenv("COEVOLVE_EXTENDED_TESTS"), "true")) {
    skip_on_cran()
    skip_if_not(ns$check_jax_available())
  }
  jax <- reticulate::import("jax", convert = FALSE)
  jax$config$update("jax_enable_x64", TRUE)
  np <- reticulate::import("numpy", convert = FALSE)
  for (mixed in c(FALSE, TRUE)) {
    a <- tree_example(mixed)
    d <- do.call(coev_make_standata, a)
    cfg <- do.call(ns$coev_make_model_config, a)
    cfg$marginalize <- 1L
    inputs <- ns$embed_model_config(
      ns$standata_to_jax(d, as.character(a$variables)), cfg
    )
    m <- ns$load_jax_model_module(convert = FALSE)$CoevJaxModel()
    m$build(ns$convert_r_to_python_data_jax(inputs))
    lp <- jax$jit(m$log_density)
    score <- function(x) reticulate::py_to_r(lp(np$array(x))$item())
    # A = -I, Q = I. The two traits decouple and the zero ordinal
    # innovations fix every predictor to zero. Include prior constants.
    basis <- diag(d$N_seg)
    for (i in 2:d$N_seg) {
      k <- d$node_seq[1, i]
      f <- exp(-d$ts[1, i])
      basis[k, ] <- f * basis[d$parent[1, i], ]
      basis[k, k] <- sqrt((1 - f^2) / 2)
    }
    upper <- chol(tcrossprod(basis[d$tip_id, ]))
    gaussian <- function(y) {
      sum(stats::dnorm(forwardsolve(t(upper), y), log = TRUE)) -
        sum(log(diag(upper)))
    }
    expected <- gaussian(d$y[, 1]) - lbeta(0.5, 4) +
      sum(stats::dnorm(rep(0:1, each = 4), log = TRUE))
    if (mixed) {
      probs <- diff(c(0, stats::plogis(0:2), 1))
      expected <- expected + sum(log(probs[d$y[, 2]])) +
        4 * stats::dnorm(0, log = TRUE) +
        sum(stats::dnorm(0:2, sd = 2, log = TRUE))
    } else {
      expected <- expected + gaussian(d$y[, 2])
    }
    x <- numeric(if (mixed) 16L else 9L)
    expect_equal(score(x), expected, tolerance = 1e-9)
    # At this point the traits are independent. Check that recovering
    # the innovations reconstructs a single consistent set of nodes.
    expand <- m$make_expand_fn(91L)
    r <- reticulate::py_to_r(expand(np$array(x)))
    again <- m$make_expand_fn(91L)
    other <- m$make_expand_fn(91L, chain = 1L)
    root <- function(f) reticulate::py_to_r(f(np$array(x)))$eta_anc
    expect_equal(root(again), r$eta_anc)
    expect_false(identical(root(expand), r$eta_anc))
    expect_false(identical(root(other), r$eta_anc))
    j <- 0L
    for (i in 2:d$N_seg) {
      k <- d$node_seq[1, i]
      mu <- exp(-d$ts[1, i]) * r$eta[1, d$parent[1, i], ]
      if (k > d$N_tips) {
        j <- j + 1L
        mu <- mu + basis[k, k] * r$z_drift[1, j, ]
      } else if (mixed) {
        latent <- mu[2] + basis[k, k] * r$terminal_drift[1, k, 2]
        expect_equal(latent, 0, tolerance = 1e-10)
      }
      expect_equal(r$eta[1, k, ], mu, tolerance = 1e-10)
    }
    x <- seq(-0.2, 0.2, length.out = length(x))
    g <- jax$jit(jax$grad(m$log_density))
    grad <- as.numeric(reticulate::py_to_r(np$array(g(np$array(x)))))
    h <- 1e-5 * cos(seq_along(x))
    expect_equal(sum(grad * h), (score(x + h) - score(x - h)) / 2,
                 tolerance = 1e-7)
  }
})

test_that("nutpie returns coherent marginal fits and warns on fallback", {
  skip_if_not(identical(Sys.getenv("COEVOLVE_EXTENDED_TESTS"), "true"))
  args <- list(nuts_sampler = "nutpie", marginalize = TRUE, chains = 1L,
               seed = 712L, iter_warmup = 80L, iter_sampling = 20L,
               progress_bar = FALSE)
  for (mixed in c(FALSE, TRUE)) {
    a <- tree_example(mixed)
    fit <- do.call(coev_fit, c(a, args))
    expect_true(fit$marginalized)
    p <- extract_samples(fit)
    expect_false("tip_z" %in% names(p))
    expect_equal(dim(p$z_drift), c(20, 1, 2, 2))
    expect_equal(dim(p$terminal_drift), c(20, 1, 4, 2))
    expect_equal(dim(p$VCV_tips), c(20, 1, 7, 2, 2))
    expect_true(all(is.finite(unlist(p))))
    if (mixed) expect_true(all(p$yrep[, , , 2] %in% 1:4))
    nodes <- coev_ancestral_states(fit, nodes = "all", summary = FALSE)
    expect_equal(unname(nodes$draws), unname(p$eta[, 1, , ]))
    expect_equal(unname(p$eta[, 1, 5, ]), unname(p$eta_anc[, 1, ]))
    series <- coev_pred_series(fit, ntimes = 3L)
    expect_equal(unname(series[, 1, ]), unname(p$eta_anc[, 1, ]))
  }
  a$tree <- c(a$tree, a$tree)
  expect_warning(fit <- do.call(coev_fit, c(a, args)),
                 "Marginalization unavailable")
  expect_false(fit$marginalized)
  expect_equal(dim(extract_samples(fit)$eta), c(20, 2, 7, 2))
})
