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
    array[N_seg] matrix[2, 2] prior_P;
    array[N_seg] matrix[2, 2] gain;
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
        prior_P[k] = S;
        gain[k] = C * inverse_spd(S);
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
        P[p] += gain[k] * (P[k] - prior_P[k]) * gain[k]';
      }
    }
  }
