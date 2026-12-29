"""B5: greedy matched-field inversion of band energies with the forward table (no learning)."""
import numpy as np
SDL = .15                                             # scatter of log energy from model error (+-10 % randomisation, tilt)

def fit_amp(Eo, Gs, mask, it=12):
    """Non-negative amplitudes a2 (K,) minimising sum (ln(Gs a2 + 1) - ln Eo)^2 by multiplicative updates. Gs (K, S, 8)."""
    K = len(Gs); w = mask[:, None]; a = np.array([max(np.median(((Eo - 1).clip(1e-3) / g)[np.argmax((Eo - 1).mean(1) * mask)]), 1e-9) for g in Gs]) / K
    for _ in range(it):
        P = (a[:, None, None] * Gs).sum(0) + 1; r = np.log(Eo) - np.log(P); J = Gs * a[:, None, None] / P
        A = np.einsum("ksb,lsb,s->kl", J, J, mask) + 1e-3 * np.eye(K); d = np.linalg.solve(A, np.einsum("ksb,sb,s->k", J, r, mask)); a = a * np.exp(np.clip(d, -2, 2))
    P = (a[:, None, None] * Gs).sum(0) + 1; return a, (((np.log(Eo) - np.log(P)) ** 2) * w).sum()

def invert(Eobs, G, mask, Kmax=3, stop=0.):
    """Eobs (S, 8) linear band energies relative to noise. Returns [(edge, xi, score, a2)] where score = drop in misfit."""
    E, X, S, B = G.shape; g = G.reshape(-1, S, B); w = mask[:, None]; cur = np.ones((S, B)); lo = np.log(Eobs)
    J0 = ((lo - np.log(cur)) ** 2 * w).sum(); out = []; Gs = []
    for _ in range(Kmax):
        res = (Eobs - cur).clip(0); amps = np.logspace(-1, 1, 9)
        s, b = np.unravel_index(np.argmax(np.where(res > .15 * cur, np.log(Eobs / cur), -1) * w), (S, B))
        ref = max(res[s, b], 1e-3) / (g[:, s, b] + 1e-30)
        best = (np.inf,)
        for a in amps:
            m = np.log(cur[None] + (ref * a)[:, None, None] * g); J = ((lo - m) ** 2 * w).sum((1, 2)); i = J.argmin()
            if J[i] < best[0]: best = (J[i], i)
        Gn = Gs + [g[best[1]]]; a, J1 = fit_amp(Eobs, np.stack(Gn), mask)
        if not np.isfinite(J1) or J0 - J1 <= stop: break
        e, x = divmod(best[1], X); Gs = Gn; out.append([e, x / (X - 1), J0 - J1]); J0 = J1
        cur = (a[:, None, None] * np.stack(Gs)).sum(0) + 1
        if J0 < .3: break
    return [tuple(o) + (a[k],) for k, o in enumerate(out)] if out else []
