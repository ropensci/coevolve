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
    sep = "\n\n"
  )
}
