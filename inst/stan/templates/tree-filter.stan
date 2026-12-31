  {{#recover}}
  array[N_tree] vector[J] eta_anc;
  array[N_tree, N_int] vector[J] z_drift;
  array[N_tree] matrix[N_tips, J] terminal_drift;
  array[N_tree, N_seg] vector[J] eta;
  array[N_tree, N_seg] matrix[J, J] VCV_tips;
  array[N_tree, N_seg] matrix[J, J] L_VCV_tips;
  {{/recover}}
  {
    real mu = 0.5 * (A[1, 1] + A[2, 2]);
    real hd = 0.5 * (A[1, 1] - A[2, 2]);
    real disc = hd * hd + A[1, 2] * A[2, 1];
    real det_A = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1];
    matrix[2, 2] A0 = [[hd, A[1, 2]], [A[2, 1], -hd]];
    // Per duration, columns 1:2 = F, 3:4 = V, 5:6 = chol(V), 7 = d.
    array[N_unique_lengths] matrix[2, 7] tab =
      coev_table2(mu, disc, det_A, A0, Q_inf, A \ b, unique_lengths);
    array[N_seg] vector[2] m;
    array[N_seg] matrix[2, 2] P;
    array[N_seg] vector[2] prior_m;
    array[N_seg] matrix[2, 2] residual;
    array[N_seg] matrix[2, 2] gain;
    {{#recover}}
    array[N_seg] matrix[2, 2] slope;
    array[N_seg] vector[2] intercept;
    array[N_seg] matrix[2, 2] noise;
    {{/recover}}
    // Moments given all earlier visited tip values, starting at the root.
    m[root] = rep_vector(0, 2);
    P[root] = diag_matrix(rep_vector(1.0, 2));
    for (t in 1:size(visit)) {
      int i = abs(visit[t]);
      int k = node_seq[1, i];
      int p = parent[1, i];
      if (visit[t] > 0) {
        int u = length_index[1, i];
        matrix[2, 2] F = tab[u, :, 1:2];
        matrix[2, 2] C = P[p] * F';
        matrix[2, 2] S = F * C + tab[u, :, 3:4];
        vector[2] a = F * m[p] + tab[u, :, 7];
        S = 0.5 * (S + S');
        prior_m[k] = a;
        gain[k] = C * inverse_spd(S);
        // Joseph form for Cov(parent | child). On short edges the
        // subtractive update P[p] - G S G' can lose all precision.
        {
          matrix[2, 2] H = identity_matrix(2) - gain[k] * F;
          residual[k] = quad_form_sym(P[p], H')
                        + quad_form_sym(tab[u, :, 3:4], gain[k]');
        }
        if (k <= N_tips) {
          int r = rowid[k];
          matrix[2, 2] L = chol_2x2(S);
          P[k] = rep_matrix(0, 2, 2);
          {{#mixed}}
          // Draw the ordinal predictor conditional on the observed Gaussian
          // coordinate. Its innovation already has a standard normal prior.
          m[k, 1] = y[r, 1];
          m[k, 2] = a[2] + L[2, 1] * (y[r, 1] - a[1]) / L[1, 1]
                    + L[2, 2] * tip_z[k];
          {{#score}}
          target += normal_lpdf(y[r, 1] | a[1], L[1, 1]);
          target += ordered_logistic_lpmf(to_int(y[r, 2]) | m[k, 2], c2);
          {{/score}}
          {{/mixed}}
          {{#gaussian}}
          m[k] = y[r]';
          {{#score}}
          target += multi_normal_cholesky_lpdf(m[k] | a, L);
          {{/score}}
          {{/gaussian}}
        } else {
          m[k] = a;
          P[k] = S;
        }
      } else {
        // Fold the completed subtree into the parent's conditional moments.
        m[p] += gain[k] * (m[k] - prior_m[k]);
        P[p] = residual[k];
        if (k > N_tips)
          P[p] += quad_form_sym(P[k], gain[k]');
        {{#recover}}
        if (k > N_tips) {
          // Cov(child, parent | subtree) = P[k] gain[k]'. Given
          // the parent, future siblings cannot change this conditional.
          matrix[2, 2] B = P[k] * gain[k]' * inverse_spd(0.5 * (P[p] + P[p]'));
          // The parent is a noisy linear observation of this child.
          // Use the same Joseph form for the reverse conditional.
          matrix[2, 2] H = identity_matrix(2) - B * gain[k];
          slope[k] = B;
          intercept[k] = m[k] - B * m[p];
          noise[k] = quad_form_sym(P[k], H')
                     + quad_form_sym(residual[k], B');
        }
        {{/recover}}
      }
    }
    {{#recover}}
    // Draw a single coherent ancestry, then undo the original branch map.
    eta_anc[1] = multi_normal_rng(m[root], 0.5 * (P[root] + P[root]'));
    eta[1, root] = eta_anc[1];
    VCV_tips[1, root] = diag_matrix(rep_vector(-99, J));
    L_VCV_tips[1, root] = diag_matrix(rep_vector(1.0, J));
    for (i in 2:N_seg) {
      int k = node_seq[1, i];
      int p = parent[1, i];
      int u = length_index[1, i];
      matrix[2, 2] L = tab[u, :, 5:6];
      vector[2] a = tab[u, :, 1:2] * eta[1, p] + tab[u, :, 7];
      if (k > N_tips) {
        eta[1, k] = multi_normal_rng(intercept[k] + slope[k] * eta[1, p], noise[k]);
        z_drift[1, int_idx[i]] = mdivide_left_tri_low(L, eta[1, k] - a);
        VCV_tips[1, k] = diag_matrix(rep_vector(-99, J));
        L_VCV_tips[1, k] = diag_matrix(rep_vector(1.0, J));
      } else {
        // Tip eta is the branch mean. Observed Gaussian slots in
        // terminal_drift are independent placeholders in the full model.
        eta[1, k] = a;
        VCV_tips[1, k] = tab[u, :, 3:4];
        L_VCV_tips[1, k] = L;
        terminal_drift[1, k, 1] = normal_rng(0, 1);
        {{#mixed}}
        terminal_drift[1, k, 2] = mdivide_left_tri_low(L, m[k] - a)[2];
        {{/mixed}}
        {{#gaussian}}
        terminal_drift[1, k, 2] = normal_rng(0, 1);
        {{/gaussian}}
      }
    }
    {{/recover}}
  }
