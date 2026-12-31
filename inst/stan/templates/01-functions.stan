functions {
  {{#marginal}}
  array[] matrix coev_table2(real mu, real disc, real determinant_A,
                             matrix A0, matrix h, vector ainvb,
                             data array[] real dt);
  {{/marginal}}

  // Solver for the asymptotic covariance matrix (A * X + X * A' = -Q),
  // with exact closed-form solutions for d = 1, 2, 3 and Charles Driver's
  // linear-system solver for d >= 4.
  matrix ksolve (matrix A, matrix Q) {
    int d = rows(A);
    if (d == 1) {
      matrix[1, 1] X1;
      X1[1, 1] = -Q[1, 1] / (2.0 * A[1, 1]);
      return X1;
    }
    if (d == 2) {
      real a11 = A[1, 1];
      real a12 = A[1, 2];
      real a21 = A[2, 1];
      real a22 = A[2, 2];
      real denom = 2.0 * (a11 + a22) * (a11 * a22 - a12 * a21);
      real x12 = (-2.0 * a11 * a22 * Q[1, 2]
                  + a21 * a22 * Q[1, 1]
                  + a11 * a12 * Q[2, 2]) / denom;
      // Solve each diagonal directly. Recovering it from x12 divides a
      // near-cancelling difference by a potentially tiny diagonal of A.
      real x11 = -((a22 * (a11 + a22) - a12 * a21) * Q[1, 1]
                   - 2.0 * a12 * a22 * Q[1, 2]
                   + a12 * a12 * Q[2, 2]) / denom;
      real x22 = -((a11 * (a11 + a22) - a12 * a21) * Q[2, 2]
                   - 2.0 * a11 * a21 * Q[1, 2]
                   + a21 * a21 * Q[1, 1]) / denom;
      matrix[2, 2] X2;
      X2[1, 1] = x11; X2[1, 2] = x12;
      X2[2, 1] = x12; X2[2, 2] = x22;
      return X2;
    }
    if (d == 3) {
      real a11 = A[1, 1]; real a12 = A[1, 2]; real a13 = A[1, 3];
      real a21 = A[2, 1]; real a22 = A[2, 2]; real a23 = A[2, 3];
      real a31 = A[3, 1]; real a32 = A[3, 2]; real a33 = A[3, 3];
      // Eliminate diagonal unknowns x11, x22, x33 via Schur complement
      // (a11, a22, a33 < 0) to get a well-conditioned 3x3 system for
      // (x12, x13, x23).
      matrix[3, 3] M;
      M[1, 1] = (a11 + a22) * (1.0 - (a12 * a21) / (a11 * a22));
      M[1, 2] = a23 - (a21 * a13) / a11;
      M[1, 3] = a13 - (a12 * a23) / a22;
      M[2, 1] = a32 - (a31 * a12) / a11;
      M[2, 2] = (a11 + a33) * (1.0 - (a13 * a31) / (a11 * a33));
      M[2, 3] = a12 - (a13 * a32) / a33;
      M[3, 1] = a31 - (a32 * a21) / a22;
      M[3, 2] = a21 - (a23 * a31) / a33;
      M[3, 3] = (a22 + a33) * (1.0 - (a23 * a32) / (a22 * a33));
      vector[3] rhs;
      rhs[1] = -Q[1, 2] + (a21 * Q[1, 1]) / (2.0 * a11)
                        + (a12 * Q[2, 2]) / (2.0 * a22);
      rhs[2] = -Q[1, 3] + (a31 * Q[1, 1]) / (2.0 * a11)
                        + (a13 * Q[3, 3]) / (2.0 * a33);
      rhs[3] = -Q[2, 3] + (a32 * Q[2, 2]) / (2.0 * a22)
                        + (a23 * Q[3, 3]) / (2.0 * a33);
      vector[3] off = M \ rhs;
      real x12 = off[1];
      real x13 = off[2];
      real x23 = off[3];
      matrix[3, 3] X3;
      X3[1, 1] = -(Q[1, 1] + 2.0 * (a12 * x12 + a13 * x13)) / (2.0 * a11);
      X3[2, 2] = -(Q[2, 2] + 2.0 * (a21 * x12 + a23 * x23)) / (2.0 * a22);
      X3[3, 3] = -(Q[3, 3] + 2.0 * (a31 * x13 + a32 * x23)) / (2.0 * a33);
      X3[1, 2] = x12; X3[2, 1] = x12;
      X3[1, 3] = x13; X3[3, 1] = x13;
      X3[2, 3] = x23; X3[3, 2] = x23;
      return X3;
    }
    int d2 = (d * d - d) %/% 2;
    matrix [d + d2, d + d2] O = rep_matrix(0.0, d + d2, d + d2);
    vector [d + d2] triQ;
    matrix[d,d] AQ;
    int z = 0;         // z is row of output
    for (j in 1:d) {   // for column reference of solution vector
      for (i in 1:j) { // and row reference...
        if (j >= i) {  // if i and j denote a covariance parameter
          int y = 0;   // start new output row
          z += 1;      // shift current output row down
          for (ci in 1:d) {   // for columns and
            for (ri in 1:d) { // rows of solution
              if (ci >= ri) { // when in upper tri (inc diag)
                y += 1;       // move to next column of output
                if (i == j) { // if output row is a diag element
                  if (ri == i) O[z, y] = 2 * A[ri, ci];
                  if (ci == i) O[z, y] = 2 * A[ci, ri];
                }
                if (i != j) { // if output row is not a diag element
                  //if column matches row, sum both A diags
                  if (y == z) O[z, y] = A[ri, ri] + A[ci, ci];
                  if (y != z) { // otherwise...
                    // if solution element is related to output row...
                    if (ci == ri) { // if solution element is variance
                      // if variance of solution corresponds to row
                      if (ci == i) O[z, y] = A[j, ci];
                      // if variance of solution corresponds to col
                      if (ci == j) O[z, y] = A[i, ci];
                    }
                    //if solution element is a related covariance
                    if (ci != ri && (ri == i || ri == j || ci == i || ci == j )) {
                      if (ri == i) O[z, y] = A[j, ci];
                      if (ri == j) O[z, y] = A[i, ci];
                      if (ci == i) O[z, y] = A[j, ri];
                      if (ci == j) O[z, y] = A[i, ri];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    z = 0; // get upper tri of Q
    for (j in 1:d) {
      for (i in 1:j) {
        z += 1;
        triQ[z] = Q[i, j];
      }
    }
    triQ = -O \ triQ; // get upper tri of asymQ
    z = 0; // put upper tri of asymQ into matrix
    for (j in 1:d) {
      for (i in 1:j) {
        z += 1;
        AQ[i, j] = triQ[z];
        if (i != j) AQ[j, i] = triQ[z];
      }
    }
    return AQ;
  }
  {{#j_is_2}}

  // Closed-form 2x2 matrix exponential via Putzer/Euler decomposition
  matrix exp_2x2(real mu, real disc, real det_A, matrix A0, real dt) {
    real disc_t2 = disc * dt * dt;
    real c0;
    real s0;
    if (disc_t2 > 1e-8) {
      real w = sqrt(disc);
      // mu < 0. Use the product of the eigenvalues to avoid cancellation
      // in the slow rate mu + w when the two time scales are far apart.
      real ep = exp((det_A / (mu - w)) * dt);
      c0 = 0.5 * ep * (1.0 + exp(-2.0 * w * dt));
      s0 = -0.5 * ep * expm1(-2.0 * w * dt) / w;
    } else if (disc_t2 < -1e-8) {
      real em = exp(mu * dt);
      real w = sqrt(-disc);
      c0 = em * cos(w * dt);
      s0 = em * sin(w * dt) / w;
    } else {
      real em = exp(mu * dt);
      c0 = em * (1.0 + 0.5 * disc_t2 + (disc_t2 * disc_t2) / 24.0);
      s0 = em * dt * (1.0 + disc_t2 / 6.0 + (disc_t2 * disc_t2) / 120.0);
    }
    matrix[2, 2] Phi;
    Phi[1, 1] = c0 + s0 * A0[1, 1];
    Phi[1, 2] = s0 * A0[1, 2];
    Phi[2, 1] = s0 * A0[2, 1];
    Phi[2, 2] = c0 + s0 * A0[2, 2];
    return Phi;
  }

  // Closed-form 2x2 lower Cholesky factor
  matrix chol_2x2(matrix V) {
    real v11 = V[1, 1];
    if (!(v11 > 0.0) || is_inf(v11)) {
      reject("chol_2x2: matrix is not positive definite");
    }
    real l11 = sqrt(v11);
    real l21 = V[2, 1] / l11;
    real d22 = V[2, 2] - l21 * l21;
    if (!(d22 > 0.0) || is_inf(d22)) {
      reject("chol_2x2: matrix is not positive definite");
    }
    real l22 = sqrt(d22);
    matrix[2, 2] L;
    L[1, 1] = l11; L[1, 2] = 0.0;
    L[2, 1] = l21; L[2, 2] = l22;
    return L;
  }
  {{/j_is_2}}
  {{#j_is_3}}

  // Cayley-Hamilton polynomial coefficients (c0, c1, c2) for
  // exp((mu * I + B) * dt) where tr(B) = 0 and B^3 = q * I - p * B
  vector exp_3x3_coeffs(real mu, real p, real q, real b_norm, real dt) {
    int s = 0;
    // The caller bounds ||B||_inf * dt by 32, hence at most 9 squarings.
    real scaled = b_norm * dt;
    while (scaled > 0.0625) {
      scaled *= 0.5;
      s += 1;
    }
    real h = dt / (2.0 ^ s);
    real h2 = h * h;
    real P = p * h2;
    real Q = q * h2 * h;
    real em_h = exp(mu * h);
    // Degree-7 Taylor reduction of exp(h * (mu * I + B)) mod H^3 = Q*I - P*H
    real c0 = em_h * (1.0 + Q / 6.0 - (P * Q) / 120.0 + (Q * Q) / 720.0
              + (P * P * Q) / 5040.0);
    real c1 = em_h * (1.0 - P / 6.0 + Q / 24.0 + (P * P) / 120.0
              - (2.0 * P * Q) / 720.0 - (P * P * P - Q * Q) / 5040.0);
    real c2 = em_h * (0.5 - P / 24.0 + Q / 120.0 + (P * P) / 720.0
              - (2.0 * P * Q) / 5040.0);
    for (k in 1:s) {
      real c0_n = c0 * c0 + 2.0 * Q * c1 * c2;
      real c1_n = 2.0 * c0 * c1 - 2.0 * P * c1 * c2 + Q * c2 * c2;
      real c2_n = c1 * c1 + 2.0 * c0 * c2 - P * c2 * c2;
      c0 = c0_n;
      c1 = c1_n;
      c2 = c2_n;
    }
    vector[3] out;
    out[1] = c0;
    out[2] = c1 * h;
    out[3] = c2 * h2;
    return out;
  }

  // Closed-form 3x3 lower Cholesky factor
  matrix chol_3x3(matrix V) {
    real v11 = V[1, 1];
    if (!(v11 > 0.0) || is_inf(v11)) {
      reject("chol_3x3: matrix is not positive definite");
    }
    real l11 = sqrt(v11);
    real l21 = V[2, 1] / l11;
    real l31 = V[3, 1] / l11;
    real d22 = V[2, 2] - l21 * l21;
    if (!(d22 > 0.0) || is_inf(d22)) {
      reject("chol_3x3: matrix is not positive definite");
    }
    real l22 = sqrt(d22);
    real l32 = (V[3, 2] - l31 * l21) / l22;
    real d33 = V[3, 3] - l31 * l31 - l32 * l32;
    if (!(d33 > 0.0) || is_inf(d33)) {
      reject("chol_3x3: matrix is not positive definite");
    }
    real l33 = sqrt(d33);
    matrix[3, 3] L = rep_matrix(0.0, 3, 3);
    L[1, 1] = l11;
    L[2, 1] = l21; L[2, 2] = l22;
    L[3, 1] = l31; L[3, 2] = l32; L[3, 3] = l33;
    return L;
  }
  {{/j_is_3}}

  // return number of matches of y in vector x
  int num_matches(vector x, real y) {
    int n = 0;
    for (i in 1:rows(x))
      if (x[i] == y)
        n += 1;
    return n;
  }

  // return indices in vector x where x == y
  array[] int which_equal(vector x, real y) {
    array [num_matches(x, y)] int match_positions;
    int pos = 1;
    for (i in 1:rows(x)) {
      if (x[i] == y) {
        match_positions[pos] = i;
        pos += 1;
      }
    }
    return match_positions;
  }

  {{#approximate_gps}}
  {{#exp_quad}}
  // spectral density function of Gaussian process with exp_quad kernel
  vector spd_gp_exp_quad(data array[] vector x, real sdgp, real lscale) {
    int NB = dims(x)[1];
    int D = dims(x)[2];
    real constant = square(sdgp) * sqrt(2 * pi())^D;
    vector[NB] out;
    real neg_half_lscale2 = -0.5 * square(lscale);
    constant = constant * lscale^D;
    for (m in 1:NB) {
      out[m] = constant * exp(neg_half_lscale2 * dot_self(x[m]));
    }
    return out;
  }
  {{/exp_quad}}
  {{#exponential}}
  // spectral density function of Gaussian process with exponential kernel
  vector spd_gp_exponential(data array[] vector x, real sdgp, real lscale) {
    int NB = dims(x)[1];
    int D = dims(x)[2];
    real constant = square(sdgp) *
      (2^D * pi()^(D / 2.0) * tgamma((D + 1.0) / 2)) / sqrt(pi());
    real expo = -(D + 1.0) / 2;
    vector[NB] out;
    real lscale2 = square(lscale);
    constant = constant * lscale^D;
    for (m in 1:NB) {
      out[m] = constant * (1 + lscale2 * dot_self(x[m]))^expo;
    }
    return out;
  }
  {{/exponential}}
  {{#matern32}}
  // spectral density function of Gaussian process with matern32 kernel
  vector spd_gp_matern32(data array[] vector x, real sdgp, real lscale) {
    int NB = dims(x)[1];
    int D = dims(x)[2];
    real constant = square(sdgp) *
      (2^D * pi()^(D / 2.0) * tgamma((D + 3.0) / 2) * 3^(3.0 / 2)) /
      (0.5 * sqrt(pi()));
    real expo = -(D + 3.0) / 2;
    vector[NB] out;
    real lscale2 = square(lscale);
    constant = constant * lscale^D;
    for (m in 1:NB) {
      out[m] = constant * (3 + lscale2 * dot_self(x[m]))^expo;
    }
    return out;
  }
  {{/matern32}}
  {{/approximate_gps}}
  {{#conditional_ncp}}

  // map standard normal innovations to latent terminal drift, conditional on
  // the observed Gaussian residuals of the same taxon. After permuting by
  // perm, the first n_obs elements of x are observed residuals and the
  // remaining elements are innovations. L is the Cholesky factor of the
  // permuted terminal drift covariance matrix.
  vector ncp_terminal_drift(vector x, matrix L, array[] int perm, int n_obs) {
    int J = rows(x);
    vector[J] x_perm = x[perm];
    vector[J] out;
    if (n_obs == 0) {
      x_perm = L * x_perm;
    } else if (n_obs < J) {
      vector[n_obs] w = mdivide_left_tri_low(L[1:n_obs, 1:n_obs], x_perm[1:n_obs]);
      vector[J - n_obs] z = x_perm[(n_obs + 1):J];
      x_perm[(n_obs + 1):J] = L[(n_obs + 1):J, 1:n_obs] * w
        + L[(n_obs + 1):J, (n_obs + 1):J] * z;
    }
    out[perm] = x_perm;
    return out;
  }

  // log absolute determinant of the Jacobian of ncp_terminal_drift() with
  // respect to the innovations
  real ncp_log_det(matrix L, int n_obs) {
    int J = rows(L);
    if (n_obs == J) return 0;
    return sum(log(diagonal(L)[(n_obs + 1):J]));
  }
  {{/conditional_ncp}}

}
