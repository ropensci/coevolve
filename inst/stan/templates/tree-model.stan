transformed data {
  int root = node_seq[1, 1];
  int N_int = N_seg - N_tips - 1;
  array[N_seg] int int_idx = rep_array(0, N_seg);
  array[N_tips] int rowid;
  // Positive events enter edges, negative events return to the parent.
  // Edge indices address node_seq and parent. Node IDs address states.
  array[2 * (N_seg - 1)] int visit;
  if (N_tree != 1 || J != 2 || N_obs != N_tips || prior_only ||
      sum(miss) != 0 || num_effects != 4)
    reject("Incompatible data for single-tree marginalization");
  for (i in 1:N_obs) rowid[tip_id[i]] = i;
  {
    array[N_seg] int first = rep_array(0, N_seg);
    array[N_seg] int sibling = rep_array(0, N_seg);
    array[N_seg] int stack;
    int top = 0;
    int k = root;
    int index = 0;
    for (i in 2:N_seg) {
      int p = parent[1, i];
      sibling[i] = first[p];
      first[p] = i;
      if (!tip[1, i]) {
        index += 1;
        int_idx[i] = index;
      }
    }
    for (t in 1:size(visit)) {
      if (first[k] != 0) {
        int i = first[k];
        first[k] = sibling[i];
        top += 1;
        stack[top] = i;
        visit[t] = i;
        k = node_seq[1, i];
      } else {
        int i = stack[top];
        top -= 1;
        visit[t] = -i;
        k = parent[1, i];
      }
    }
  }
}
parameters {
  vector<upper=0>[J] A_diag;
  vector[2] A_offdiag;
  cholesky_factor_corr[J] L_R;
  vector<lower=0>[J] Q_sigma;
  vector[J] b;
  {{#mixed}}
  vector[N_tips] tip_z;
  ordered[{{cuts}}] c2;
  {{/mixed}}

}
transformed parameters {
  matrix[J, J] A = diag_matrix(A_diag);
  matrix[J, J] Q = diag_matrix(Q_sigma) * (L_R * L_R') * diag_matrix(Q_sigma);
  matrix[J, J] Q_inf;
  A[1, 2] = A_offdiag[1];
  A[2, 1] = A_offdiag[2];
  Q_inf = ksolve(A, Q);
}
model {
  {{{filter}}}
  b ~ {{{b}}};
  A_offdiag ~ {{{A_offdiag}}};
  A_diag ~ {{{A_diag}}};
  Q_sigma ~ {{{Q_sigma}}};
  L_R ~ {{{L_R}}};
  {{#mixed}}
  tip_z ~ std_normal();
  c2 ~ {{{c}}};
  {{/mixed}}

}
