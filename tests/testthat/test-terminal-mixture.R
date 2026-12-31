# The terminal innovations are tree-specific, even if a row is completely
# missing. Comparing Stan with JAX alone would miss a shared mixture bug.
terminal_fixture <- function() {
  first <- ape::read.tree(text = "((a:0.2,b:0.6):0.3,(c:0.5,d:0.6):0.8);")
  second <- ape::read.tree(text = "((a:1.3,b:0.8):0.7,(c:0.2,d:0.9):0.5);")
  list(
    data = data.frame(
      id = letters[1:4], z = c(NA_integer_, 1L, 0L, 1L),
      x = c(NA, -0.4, 0.8, 0.15)
    ),
    variables = list(z = "bernoulli_logit", x = "normal"),
    id = "id", tree = c(first, second), log_lik = TRUE
  )
}

# At zero unconstrained parameters A = -I, Q = I, and all tip means are
# zero. Compute the change in density from moving just the terminal matrix.
check_terminal_mixture <- function(sd, n, lp, grad, expand) {
  zero <- numeric(n)
  base <- lp(zero)
  # Last parameter is array[N_tree] matrix[N_tips, J] terminal_drift.
  ix <- array(tail(seq_len(n), sd$N_tree * sd$N_tips * sd$J),
              c(sd$N_tips, sd$J, sd$N_tree))
  for (k in ix[1, , ]) {
    u <- zero
    u[k] <- 100
    testthat::expect_equal(lp(u) - base, -5000, tolerance = 1e-10)
    testthat::expect_equal(grad(u)[k], -100, tolerance = 1e-10)
  }
  # Each observed Gaussian slot is unused padding with exactly one prior.
  u <- zero
  u[ix[2, 2, ]] <- c(1, -2)
  testthat::expect_equal(lp(u) - base, -2.5, tolerance = 1e-10)

  # Unequal conditional scales. Form the mixture independently for each row
  # so a single tree choice shared across rows also fails this check.
  u <- zero
  expected <- 0
  cell <- matrix(0, sd$N_obs, sd$J)
  for (i in 2:sd$N_obs) {
    dt <- sd$ts[cbind(seq_len(sd$N_tree), sd$tip_to_seg[, i])]
    sigma <- sqrt(-expm1(-2 * dt) / 2)
    z <- c(0.7, -1.2) * (i - 1) / 2
    u[ix[i, 1, ]] <- z
    gaussian <- dnorm(sd$y[i, 2], sd = sigma)
    binary <- plogis((2 * sd$y[i, 1] - 1) * sigma * z)
    expected <- expected - sum(z^2) / 2 +
      log(mean(gaussian * binary)) - log(mean(gaussian * 0.5))
    cell[i, ] <- log(c(mean(binary), mean(gaussian)))
  }
  testthat::expect_equal(lp(u) - base, expected, tolerance = 1e-5)
  out <- expand(u)
  yrep <- array(out$yrep, c(sd$N_tree, sd$N_obs, sd$J))
  testthat::expect_equal(as.numeric(out$log_lik), as.vector(cell),
                         tolerance = 1e-5)
  for (i in 2:sd$N_obs) {
    t <- out$tip_tree[i]
    testthat::expect_true(t %in% seq_len(sd$N_tree))
    dt <- sd$ts[t, sd$tip_to_seg[t, i]]
    x <- u[ix[i, 1, t]] * sqrt(-expm1(-2 * dt) / 2)
    testthat::expect_equal(unname(out$tip_state[i, 1]), x, tolerance = 1e-5)
    testthat::expect_equal(unname(out$tip_state[i, 2]), unname(sd$y[i, 2]))
    same <- function(j) all(out$yrep_mix[i, ] == yrep[j, i, ])
    testthat::expect_true(any(vapply(1:2, same, logical(1))))
  }
  # Force opposing Bernoulli scores. The wrong component has negligible
  # probability in each row, and the auxiliary densities are identical.
  extreme <- zero
  extreme[ix[2:3, 1, 1]] <- -1000
  extreme[ix[2:3, 1, 2]] <- 1000
  selected <- expand(extreme)$tip_tree
  testthat::expect_equal(as.numeric(selected)[2:3], c(2, 1))
  k <- ix[2, 1, 1]
  h <- zero
  h[k] <- 1e-5
  fd <- (lp(u + h) - lp(u - h)) / 2e-5
  testthat::expect_equal(grad(u)[k], fd, tolerance = 1e-6)
}

test_that("Stan scores all innovations and recovers one tip per row", {
  skip_on_cran()
  args <- terminal_fixture()
  sd <- do.call(coev_make_standata, args)
  fit <- compile_with_methods(do.call(coev_make_stancode, args), sd)
  n <- ncol(posterior::as_draws_matrix(
    fit$unconstrain_draws(draws = fit$draws())
  ))
  check_terminal_mixture(
    sd, n, function(u) as.numeric(fit$log_prob(u)),
    function(u) as.numeric(fit$grad_log_prob(u)),
    function(u) fit$constrain_variables(u, generated_quantities = TRUE)
  )
})

test_that("JAX scores all innovations and recovers one tip per row", {
  skip_on_cran()
  skip_if_not(check_jax_available())
  args <- terminal_fixture()
  sd <- do.call(coev_make_standata, args)
  cfg <- do.call(coev_make_model_config, args)
  inputs <- embed_model_config(
    standata_to_jax(sd, as.character(args$variables)), cfg
  )
  jax <- reticulate::import("jax", convert = FALSE)
  jax$config$update("jax_enable_x64", TRUE)
  np <- reticulate::import("numpy", convert = FALSE)
  model <- load_jax_model_module(convert = FALSE)$CoevJaxModel()
  model$build(convert_r_to_python_data_jax(inputs))
  lp <- jax$jit(model$log_density)
  grad <- jax$jit(jax$grad(model$log_density))
  expand <- model$make_expand_fn()
  check_terminal_mixture(
    sd, reticulate::py_to_r(model$ndim),
    function(u) reticulate::py_to_r(lp(np$array(u))$item()),
    function(u) as.numeric(reticulate::py_to_r(np$array(grad(np$array(u))))),
    function(u) reticulate::py_to_r(expand(np$array(u)))
  )
})

test_that("only unique multi-tree observations need latent tip recovery", {
  args <- terminal_fixture()
  recovery <- function(a) {
    do.call(coev_make_model_config, a)$recover_tip == 1L
  }
  args$log_lik <- FALSE
  expect_true(recovery(args))
  single <- args
  single$tree <- args$tree[[1]]
  expect_false(recovery(single))
  repeated <- args
  repeated$data <- rbind(args$data, args$data[2, ])
  expect_false(recovery(repeated))
  repeated$estimate_residual <- FALSE
  expect_false(recovery(repeated))
  args$variables$x <- "bernoulli_logit"
  args$data$x <- c(1L, 0L, 1L, 0L)
  expect_true(recovery(args))
  args$variables <- list(z = "normal", x = "normal")
  expect_true(recovery(args))
  args$data$z[1] <- 0
  expect_false(recovery(args))
})
