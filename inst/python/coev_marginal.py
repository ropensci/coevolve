"""Exact two-trait filter and joint posterior simulation for one tree."""

import jax
import jax.numpy as jnp
import numpy as np


def _transpose(a):
    return a.swapaxes(-1, -2)


def _sym(a):
    return (a + _transpose(a)) * 0.5


def _chol(a):
    """Lower Cholesky for a batch of 2 x 2 matrices, without jitter."""
    x = jnp.sqrt(a[..., 0, 0])
    y = a[..., 1, 0] / x
    z = jnp.sqrt(a[..., 1, 1] - y * y)
    return jnp.stack((x, jnp.zeros_like(x), y, z), -1).reshape(a.shape)


def _whiten(L, x):
    a = x[..., 0] / L[..., 0, 0]
    b = (x[..., 1] - L[..., 1, 0] * a) / L[..., 1, 1]
    return jnp.stack((a, b), -1)


def _matvec(a, x):
    return (a @ x[..., None])[..., 0]


def _gain(C, S):
    """C / S via two triangular solves. Also return the predictive factor."""
    L = _chol(S)
    a = C[..., 0] / L[..., 0, 0, None]
    b = (C[..., 1] - a * L[..., 1, 0, None]) / L[..., 1, 1, None]
    y = b / L[..., 1, 1, None]
    x = (a - y * L[..., 1, 0, None]) / L[..., 0, 0, None]
    return jnp.stack((x, y), -1), L


def _joseph(P, F, V, G):
    H = jnp.eye(2) - G @ F
    return _sym(H @ P @ _transpose(H) + G @ V @ _transpose(G))


def transitions(A, b, H, times):
    """Vectorized 2 x 2 OU table, differentiable at repeated eigenvalues.

    Evaluate exp(A*t) = c*I + s*(A-mu*I) once per distinct length.
    Form D = exp(A*t)-I with expm1 near zero. Then -D H - F H D'
    equals H - F H F' without losing the short-branch covariance.
    """
    mu = jnp.trace(A) * 0.5
    eye = jnp.eye(2)
    B = A - mu * eye
    disc = B[0, 0] ** 2 + A[0, 1] * A[1, 0]
    a = disc * times**2
    real, complex_pair = a > 1e-8, a < -1e-8
    # Keep inactive branches finite for reverse mode.
    w = jnp.sqrt(jnp.where(real | complex_pair, jnp.abs(disc), 1.0))
    wt = w * times
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    slow = jnp.exp(jnp.where(real, det / (mu - w) * times, 0.0))
    em = jnp.exp(mu * times)
    c = jnp.where(real, 0.5 * slow * (1 + jnp.exp(-2 * wt)),
                  em * jnp.cos(wt))
    s = jnp.where(real, -0.5 * slow * jnp.expm1(-2 * wt) / w,
                  em * jnp.sin(wt) / w)
    small = ~(real | complex_pair)
    corr = a * (0.5 + a / 24)
    s = jnp.where(small, em * times * (1 + a / 6 + a*a / 120), s)
    dc = jnp.where(small, jnp.expm1(mu * times) + em * corr, c - 1)
    c = jnp.where(small, em * (1 + corr), c)
    part = s[:, None, None] * B
    F = c[:, None, None] * eye + part
    D = dc[:, None, None] * eye + part
    V = _sym(-D @ H - F @ H @ _transpose(D))
    shift = D @ jnp.linalg.solve(A, b)
    return F, V, shift


class MarginalTree:
    """Precompute Stan's reverse-sibling depth-first order once per fit."""

    def __init__(self, data):
        self.n = n = int(data["N_tips"])
        nodes = np.asarray(data["node_seq"]).ravel()
        parents = np.asarray(data["parent"]).ravel()
        lengths = np.asarray(data["length_index"]).ravel()
        self.root = nodes[0]
        self.rows = np.argsort(data["tip_id"])
        self.internal = nodes[1:][nodes[1:] >= n]
        self.children = nodes[1:]
        self.parents = parents[1:]
        self.lengths = lengths[1:]
        children = [[] for _ in nodes]
        for edge, parent in enumerate(self.parents, 1):
            children[parent].append(edge)

        # Internal edges have enter and return events. A tip is processed
        # in one event. The order defines the ordinal innovation transform.
        stack = [(e, 0) for e in children[self.root]]
        events = []
        returns = {}
        self.tips = np.empty(n, dtype=np.int32)
        while stack:
            edge, depth = stack.pop()
            k = nodes[abs(edge)]
            if edge < 0:
                returns[k] = len(events)
            elif k < n:
                self.tips[k] = len(events)
            else:
                stack.append((-edge, depth))
                stack.extend((e, depth + 1) for e in children[k])
            events.append((edge < 0, k < n, depth, lengths[abs(edge)], k))
        self.returns = np.array([returns[k] for k in self.internal])
        leave, tip, depth, length, node = map(np.asarray, zip(*events))
        self.depth = depth.max() + 1
        self.events = (leave, tip, depth, length, np.where(tip, node, 0))
        self.internal_parents = self.parents[self.children >= n]
        self.tip_lengths = lengths[np.asarray(data["tip_to_seg"]).ravel()]

    def filter(self, table, y, tip_z, recover=False):
        """Condition on each visited tip and fold its subtree into the parent."""
        F, V, d = table
        leave, tip, depth, length, node = self.events
        obs = y[self.rows]
        mixed = tip_z is not None
        z = tip_z if mixed else jnp.zeros(self.n)
        eye = jnp.eye(2)

        def step(state, event):
            m, P, stack = state
            back, leaf, level, f, v, shift, value, u = event

            def predict():
                a = f @ m + shift
                C = P @ f.T
                S = _sym(f @ C + v)
                G, L = _gain(C, S)
                R = _joseph(P, f, v, G)
                frame = jnp.stack((jnp.stack((m, a)), G, R))
                return frame, S, L

            def restore():
                return stack[level], P, eye

            frame, S, L = jax.lax.cond(back, restore, predict)
            stack = jax.lax.dynamic_update_index_in_dim(stack, frame, level, 0)
            G, R = frame[1], frame[2]
            base, a = frame[0, 0], frame[0, 1]
            if mixed:
                e = (value[0] - a[0]) / L[0, 0]
                value = jnp.stack((value[0], a[1] + L[1, 0]*e + L[1, 1]*u))
            child = jnp.where(leaf, value, m)
            folded = base + G @ (child - a)
            cov = jnp.where(leaf, R, _sym(R + G @ P @ G.T))
            forward = ~(back | leaf)
            result = (jnp.where(forward, a, folded),
                      jnp.where(forward, S, cov), stack)
            output = (child, a, L)
            if recover:
                output += (P, G, R, folded, cov)
            return result, output

        init = (jnp.zeros(2), eye, jnp.zeros((self.depth, 3, 2, 2)))
        events = (leave, tip, depth, F[length], V[length], d[length],
                  obs[node], z[node])
        (root_m, root_P, _), out = jax.lax.scan(step, init, events)
        values, a, L = (x[self.tips] for x in out[:3])
        if recover:
            return root_m, root_P, values, tuple(x[self.returns] for x in out)
        # Score only the Gaussian coordinates. tip_z is already standardized.
        dim = 1 if mixed else 2
        e = _whiten(L, values - a)[:, :dim]
        diag = jnp.diagonal(L, axis1=-2, axis2=-1)[:, :dim]
        score = -0.5 * jnp.sum(e**2 + jnp.log(2 * jnp.pi)) - jnp.log(diag).sum()
        return score, values

    def recover(self, table, y, tip_z, key):
        """One joint draw of all nodes given this draw's realized tip values."""
        root_m, root_P, values, frames = self.filter(table, y, tip_z, True)
        child, _, _, P, G, R, folded, cov = frames
        B, _ = _gain(P @ _transpose(G), cov)
        noise = _chol(_joseph(P, G, R, B))
        eps = jax.random.normal(key, (len(self.children) + 1, 2))
        root = root_m + _chol(root_P) @ eps[self.root]
        eta = jnp.zeros_like(eps).at[self.root].set(root)

        def draw(states, args):
            k, p, mean, slope, center, delta = args
            x = mean + slope @ (states[p] - center) + delta
            return states.at[k].set(x), None

        args = (self.internal, self.internal_parents, child, B, folded,
                _matvec(noise, eps[self.internal]))
        eta, _ = jax.lax.scan(draw, eta, args)
        F, V, d = table
        L = _chol(V)
        a = _matvec(F[self.lengths], eta[self.parents]) + d[self.lengths]
        innovations = _whiten(L[self.lengths], eta[self.children] - a)
        drift = innovations[self.children >= self.n]
        eta = eta.at[self.children].set(jnp.where(
            (self.children < self.n)[:, None], a, eta[self.children]))
        # Tip eta is the predicted branch mean. Observed Gaussian slots
        # retain their independent standard-normal placeholder draws.
        terminal = eps[:self.n]
        if tip_z is not None:
            u = _whiten(L[self.tip_lengths], values - eta[:self.n])
            terminal = terminal.at[:, 1].set(u[:, 1])
        eye = jnp.broadcast_to(jnp.eye(2), (len(eps), 2, 2))
        covs = (-99 * eye).at[:self.n].set(V[self.tip_lengths])
        chols = eye.at[:self.n].set(L[self.tip_lengths])
        return (root[None], eta[None], drift[None], terminal[None],
                covs[None], chols[None])
