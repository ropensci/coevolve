transformed parameters{

  array[N_tree, N_seg] vector[J] eta;
  matrix[J,J] A = diag_matrix(A_diag); // selection matrix
  {{#estimate_correlated_drift}}
  matrix[J,J] Q = diag_matrix(Q_sigma) * (L_R * L_R') * diag_matrix(Q_sigma); // drift matrix
  {{/estimate_correlated_drift}}
  {{#no_correlated_drift}}
  matrix[J,J] Q = diag_matrix(square(Q_sigma)); // drift matrix
  {{/no_correlated_drift}}
  matrix[J,J] Q_inf; // asymptotic covariance matrix
  array[N_tree, N_seg] matrix[J,J] VCV_tips; // vcov matrix for drift
  array[N_tree, N_seg] matrix[J,J] L_VCV_tips; // Cholesky factor of VCV_tips
  {{#gps}}
  matrix[N_tips,J] dist_v; // distance covariance random effects
  {{/gps}}
  {{#tdrift}}
  array[N_tree,N_tips] vector[J] tdrift; // terminal drift
  {{/tdrift}}
  {{#residual}}
  matrix[N_obs,J] residual_v; // residual pars
  // scale and correlate residual pars
  residual_v = (diag_pre_multiply(sigma_residual, L_residual) * residual_z)';
  {{/residual}}
  // fill off diagonal of A matrix
  {
    int ticker = 1;
    for (i in 1:J) {
      for (j in 1:J) {
        if (i != j) {
          if (effects_mat[i,j] == 1) {
            A[i,j] = A_offdiag[ticker];
            ticker += 1;
          } else if (effects_mat[i,j] == 0) {
            A[i,j] = 0;
          }
        }
      }
    }
  }
  // calculate asymptotic covariance
  Q_inf = ksolve(A, Q);
  {
    array[N_unique_lengths] matrix[J,J] A_delta_cache;
    array[N_unique_lengths] matrix[J,J] VCV_cache;
    array[N_unique_lengths] matrix[J,J] L_VCV_cache;
    array[N_unique_lengths] vector[J] b_delta_cache;
    {{#j_is_1}}
    real a11 = A[1, 1];
    real qinf11 = Q_inf[1, 1];
    real a_inv_b1 = b[1] / a11;
    for (u in 1:N_unique_lengths) {
      real dt = unique_lengths[u];
      real phi11 = exp(a11 * dt);
      real v11 = -qinf11 * expm1(2.0 * a11 * dt);
      if (!(v11 > 0.0) || is_inf(v11)) {
        reject("j_is_1: VCV variance is not positive");
      }
      A_delta_cache[u][1, 1] = phi11;
      VCV_cache[u][1, 1] = v11;
      L_VCV_cache[u][1, 1] = sqrt(v11);
      b_delta_cache[u][1] = expm1(a11 * dt) * a_inv_b1;
    }
    {{/j_is_1}}
    {{#j_is_2}}
    vector[2] a_inv_b = A \ b;
    real mu_2 = 0.5 * (A[1, 1] + A[2, 2]);
    real hd_2 = 0.5 * (A[1, 1] - A[2, 2]);
    real disc_2 = hd_2 * hd_2 + A[1, 2] * A[2, 1];
    real det_2 = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1];
    matrix[2, 2] A0_2;
    A0_2[1, 1] = hd_2;     A0_2[1, 2] = A[1, 2];
    A0_2[2, 1] = A[2, 1];  A0_2[2, 2] = -hd_2;
    real q11 = Q_inf[1, 1];
    real q12 = Q_inf[1, 2];
    real q22 = Q_inf[2, 2];
    for (u in 1:N_unique_lengths) {
      matrix[2, 2] Phi = exp_2x2(mu_2, disc_2, det_2, A0_2, unique_lengths[u]);
      real p11 = Phi[1, 1]; real p12 = Phi[1, 2];
      real p21 = Phi[2, 1]; real p22 = Phi[2, 2];
      matrix[2, 2] V;
      V[1, 1] = q11 - (p11 * p11 * q11 + 2.0 * p11 * p12 * q12 + p12 * p12 * q22);
      V[2, 1] = q12 - (p21 * (p11 * q11 + p12 * q12) + p22 * (p11 * q12 + p12 * q22));
      V[1, 2] = V[2, 1];
      V[2, 2] = q22 - (p21 * p21 * q11 + 2.0 * p21 * p22 * q12 + p22 * p22 * q22);
      A_delta_cache[u] = Phi;
      VCV_cache[u] = V;
      L_VCV_cache[u] = chol_2x2(V);
      b_delta_cache[u] = add_diag(Phi, -1.0) * a_inv_b;
    }
    {{/j_is_2}}
    {{#j_is_3}}
    vector[3] a_inv_b = A \ b;
    real mu_3 = (A[1, 1] + A[2, 2] + A[3, 3]) / 3.0;
    matrix[3, 3] B_3 = add_diag(A, -mu_3);
    matrix[3, 3] B2_3 = B_3 * B_3;
    real p_3 = -0.5 * (B2_3[1, 1] + B2_3[2, 2] + B2_3[3, 3]);
    real q_3 = B_3[1, 1] * (B_3[2, 2] * B_3[3, 3] - B_3[2, 3] * B_3[3, 2])
               - B_3[1, 2] * (B_3[2, 1] * B_3[3, 3] - B_3[2, 3] * B_3[3, 1])
               + B_3[1, 3] * (B_3[2, 1] * B_3[3, 2] - B_3[2, 2] * B_3[3, 1]);
    real b_norm_3 = 0.0;
    for (ri in 1:3) {
      real rsum = abs(B_3[ri, 1]) + abs(B_3[ri, 2]) + abs(B_3[ri, 3]);
      if (rsum > b_norm_3) b_norm_3 = rsum;
    }
    for (u in 1:N_unique_lengths) {
      real dt = unique_lengths[u];
      matrix[3, 3] Phi;
      // Repeated squaring in the polynomial basis can lose precision well
      // before the Taylor step overflows, especially for clustered slow rates.
      if (b_norm_3 * dt <= 32.0) {
        vector[3] cc = exp_3x3_coeffs(mu_3, p_3, q_3, b_norm_3, dt);
        Phi = add_diag(cc[2] * B_3 + cc[3] * B2_3, cc[1]);
      } else {
        Phi = matrix_exp(A * dt);
      }
      matrix[3, 3] V_raw = Q_inf - Phi * Q_inf * Phi';
      matrix[3, 3] V = 0.5 * (V_raw + V_raw');
      A_delta_cache[u] = Phi;
      VCV_cache[u] = V;
      L_VCV_cache[u] = chol_3x3(V);
      b_delta_cache[u] = add_diag(Phi, -1.0) * a_inv_b;
    }
    {{/j_is_3}}
    {{#j_gt_3}}
    vector[J] a_inv_b = A \ b;
    for (u in 1:N_unique_lengths) {
      A_delta_cache[u] = matrix_exp(A * unique_lengths[u]);
      VCV_cache[u] = Q_inf - quad_form_sym(Q_inf, A_delta_cache[u]');
      L_VCV_cache[u] = cholesky_decompose(VCV_cache[u]);
      b_delta_cache[u] = add_diag(A_delta_cache[u], -1.0) * a_inv_b;
    }
    {{/j_gt_3}}
    for (t in 1:N_tree) {
      // setting ancestral states and placeholders
      eta[t, node_seq[t, 1]] = eta_anc[t];
      VCV_tips[t, node_seq[t, 1]] = diag_matrix(rep_vector(-99, J));
      L_VCV_tips[t, node_seq[t, 1]] = diag_matrix(rep_vector(1.0, J));
      for (i in 2:N_seg) {
        matrix[J,J] A_delta;
        matrix[J,J] VCV;
        matrix[J,J] L_VCV;
        vector[J] b_delta;
        if (length_index[t, i] > 0) {
          A_delta = A_delta_cache[length_index[t, i]];
          VCV = VCV_cache[length_index[t, i]];
          L_VCV = L_VCV_cache[length_index[t, i]];
          b_delta = b_delta_cache[length_index[t, i]];
        } else {
          A_delta = matrix_exp(A * ts[t, i]);
          VCV = Q_inf - quad_form_sym(Q_inf, A_delta');
          L_VCV = cholesky_decompose(VCV);
          b_delta = add_diag(A_delta, -1.0) * (A \ b);
        }
        // if not a tip, add the drift parameter
        if (tip[t, i] == 0) {
          vector[J] drift_seg = L_VCV * z_drift[t, int_idx[t, i]];
          eta[t, node_seq[t, i]] = to_vector(
            A_delta * eta[t, parent[t, i]] + b_delta + drift_seg
          );
          VCV_tips[t, node_seq[t, i]] = diag_matrix(rep_vector(-99, J));
          L_VCV_tips[t, node_seq[t, i]] = diag_matrix(rep_vector(1.0, J));
        }
        // if is a tip, omit, we'll deal with it in the model block;
        else {
          eta[t, node_seq[t, i]] = to_vector(
            A_delta * eta[t, parent[t, i]] + b_delta
          );
          VCV_tips[t, node_seq[t, i]] = VCV;
          L_VCV_tips[t, node_seq[t, i]] = L_VCV;
        }
      }
    }
  }
  {{#tdrift}}
  for (t in 1:N_tree) {
    for (i in 1:N_tips) {
      tdrift[t,i] = L_VCV_tips[t, i] * to_vector(terminal_drift[t][i,]);
    }
  }
  {{/tdrift}}
  {{#gps}}
  // distance covariance functions
  {{#exact_gps}}
  for (j in 1:J) {
    matrix[N_tips, N_tips] dist_cov;
    dist_cov = {{dist_cov_function}}(coords, sigma_dist[j], rho_dist[j]);
    for (n in 1:N_tips) {
      dist_cov[n, n] += 1e-12;
    }
    dist_v[, j] = cholesky_decompose(dist_cov) * dist_z[, j];
  }
  {{/exact_gps}}
  {{#approximate_gps}}
  for (j in 1:J) {
    vector[NBgp] rgp = sqrt({{dist_cov_function}}(slambda, sigma_dist[j], rho_dist[j])) .* dist_z[, j];
    dist_v[, j] = Xgp * rgp;
  }
  {{/approximate_gps}}
  {{/gps}}

}
