#' Generate the reduced two-trait target for complete single-tree data.
#' @noRd
tree_marginal_code <- function(data, variables, id, header) {
  data <- as.data.frame(data)
  distributions <- as.character(variables)
  mixed <- distributions[2] == "ordered_logistic"
  flags <- list(mixed = mixed, gaussian = !mixed)
  priors <- default_priors()
  stopifnot(identical(priors$eta_anc, "std_normal()"))
  filter_code <- render_stan_template(
    "stan/templates/tree-filter.stan", c(flags, list(score = TRUE))
  )
  recovery <- render_stan_template(
    "stan/templates/tree-filter.stan", c(flags, list(recover = TRUE))
  )
  cuts <- if (mixed) max(as.numeric(data[[names(variables)[2]]])) - 1L
  # Invalidate cached executables when the callback changes.
  paste(
    paste("// coev_transition.hpp", unname(tools::md5sum(header))),
    write_functions_block(NULL, NA, "exp_quad", marginal = TRUE),
    write_data_block(NULL, NULL, NA),
    render_stan_template(
      "stan/templates/tree-model.stan",
      c(priors, flags, list(cuts = cuts, filter = filter_code))
    ),
    write_gen_quantities_block(
      data, distributions, id, NULL, NULL, TRUE, TRUE, FALSE,
      conditional_ncp = mixed, recovery = list(code = recovery)
    ),
    sep = "\n\n"
  )
}

#' Restrict the reduced target to configurations with joint recovery.
#' @noRd
can_marginalize <- function(sd, variables, args, sampler = "stan") {
  families <- as.character(variables)
  incompatible <- c(
    "init", "inv_metric", "metric_file", "fixed_param", "extra_stanc_args",
    "extra_compile_args", "compile_mode", "save_warmup",
    "init_mean", "init_std"
  )
  isTRUE(
    sd$N_tree == 1L && sd$J == 2L &&
      families[1] == "normal" &&
      families[2] %in% c("normal", "ordered_logistic") &&
      sd$N_obs == sd$N_tips && !anyDuplicated(sd$tip_id) &&
      sd$N_seg > sd$N_tips + 1L && sd$num_effects == 4L &&
      all(sd$miss == 0) && all(sd$length_index[1, -1] > 0L) &&
      !any(names(args) %in% incompatible) &&
      (sampler == "nutpie" || utils::packageVersion("cmdstanr") >= "0.9.0")
  )
}
