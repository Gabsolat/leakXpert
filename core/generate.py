"""Scenario synthesis: leak sources, interference, preprocessing to pooled band energies (thesis Section 3.6)."""
import numpy as np
from scipy.fft import rfft, irfft, ifft
from .acoustics import *

FREQ = np.fft.rfftfreq(NREC, 1 / FS); FM = (FREQ >= 15e3) & (FREQ <= 110e3); FB = FREQ[FM]
BP2 = 1 / (1 + ((FB ** 2 - 20e3 * 100e3) / (FB * 80e3)) ** 12)          # zero-phase 6th-order Butterworth (forward-backward)
WINF = np.hanning(NFFT + 1)[:-1]; SF = np.fft.rfftfreq(NFFT, 1 / FS)
BIDX = [np.where((SF >= a) & (SF < b))[0] for a, b in BANDS]
NF = 1 + (NREC - NFFT) // HOP
EVENTS = ["none", "tones", "impulses", "valve closure", "compressor start"]


def _spec(x): return rfft(x, axis=-1)[..., FM]
def _time(X):
    F = np.zeros(X.shape[:-1] + (len(FREQ),), complex); F[..., FM] = X
    return irfft(F, NREC, axis=-1)
def _lp(rng, fc):
    F = np.zeros(len(FREQ), complex); n = int(fc / FREQ[1])
    F[1:n] = rng.normal(size=n - 1) + 1j * rng.normal(size=n - 1); x = irfft(F, NREC); return x / x.std()


def source_spectrum(rng, d_o=None, cg=420., beta=.8):
    """Unit-variance band noise with fluctuating envelope and optional orifice tilt."""
    n = _time(_spec(rng.normal(size=NREC)) * BP2); m = np.exp(beta * _lp(rng, 1500.)); x = m / m.mean() * n; x /= x.std()
    S = _spec(x) * BP2
    if d_o: S = S / np.sqrt(1 + (FB / (.2 * cg / (d_o * 1e-3))) ** 2)
    return S


def stft_mag(x):
    i = np.arange(NFFT)[None] + HOP * np.arange(NF)[:, None]
    return rfft(x[..., i] * WINF, axis=-1)


def bands(P):
    return np.stack([P[..., i].mean(-1) for i in BIDX], -1)


def pool_windows(E):
    """(S, NF, 8) power -> two windows of (S, 32, 8) pooled over 8 frames."""
    o = [E[:, a:a + WIN_FRAMES].reshape(len(E), T_FRAMES, POOL, 8).mean(2) for a in (0, WIN_FRAMES // 2)]
    return np.stack(o)


_ref = None
def reference():
    """Leak-free reference: mean STFT magnitude and band power for unit-variance sensor noise."""
    global _ref
    if _ref is None:
        r = np.random.default_rng(0); M = []; 
        for _ in range(12):
            x = _time(_spec(r.normal(size=NREC)) * BP2); x /= x.std(); M.append(np.abs(stft_mag(x)))
        M = np.concatenate(M); _ref = (M.mean(0), bands(M ** 2).mean(0))
    return _ref


def sensor_response(rng, S):
    """Digital-twin sensors: resonant response, so the flat-response assumption is violated."""
    f0 = rng.uniform(30e3, 80e3, S); g = 10 ** (rng.uniform(2, 8, S) / 20) - 1; q = rng.uniform(3, 6, S); tilt = rng.uniform(-3, 3, S)
    r = 1 + g * 1 / np.sqrt(1 + (q * (FB[:, None] / f0 - f0 / FB[:, None])) ** 2)
    return r * 10 ** (tilt * (FB[:, None] - 60e3) / 40e3 / 20)


def simulate(net, solver, rng, leaks=(), snr=None, event="none", d_o=None, cg=420., gate=1.5, resp=None, abs_scale=None, keep_raw=False):
    """leaks: [(edge, xi, relative amplitude)], first is the strongest. Noise standard deviation is 1 at every sensor."""
    S = net.S; X = np.zeros((S, len(FB)), complex); lv = []; scale = 0.
    if leaks:
        C = []
        for (e, xi, a), do in zip(leaks, d_o if d_o is not None else [None] * len(leaks)):
            H = solver.H(e, xi)
            if resp is not None: H = H * resp
            C.append(a * (H * source_spectrum(rng, do, cg)[:, None]).T)
        C = np.stack(C); rms = np.sqrt(2 * (np.abs(C) ** 2).sum(-1)) / NREC
        tot = np.sqrt((rms ** 2).sum(0)).max(); scale = abs_scale if abs_scale is not None else 10 ** (snr / 20) / tot
        X = C.sum(0) * scale; lv = rms * scale
    n = rng.normal(size=(S, NREC)); N = _spec(n) * BP2; N = N / (np.sqrt(2 * (np.abs(N) ** 2).sum(-1, keepdims=True)) / NREC); X = X + N
    x = _time(X); t = np.arange(NREC) / FS
    if event == "tones":
        for s in rng.choice(S, max(1, S // 3), replace=False):
            for f0 in (33e3, 71e3): x[s] += rng.uniform(.1, .6) * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6.28))
    elif event in ("impulses", "valve closure", "compressor start"):
        nodes = rng.integers(0, net.N, rng.integers(1, 4) if event == "impulses" else 1)
        for v in nodes:
            b = rng.normal(size=NREC); t0 = rng.uniform(.01, .2)
            if event == "impulses": env = (t > t0) * np.exp(-(t - t0).clip(0) / rng.uniform(4e-4, 9e-4))
            elif event == "valve closure": env = (t > t0) * np.exp(-(t - t0).clip(0) / rng.uniform(.01, .03))
            else: env = np.clip((t - t0) / .06, 0, 1) * (.6 + .4 * np.sin(2 * np.pi * 50 * t) ** 2)
            B = _spec(b * env) * BP2 / np.sqrt(1 + (FB / 25e3) ** 4)      # mainly low-frequency
            y = _time((B[:, None] * solver.H_node(v)).T); pk = np.abs(y).max(); x += y / pk * 10 ** (rng.uniform(5, 25) / 20) * 1.5
    F = stft_mag(x); M = np.abs(F); mu, Nb = reference()
    Eu = bands(M ** 2) / Nb; Eg = bands(np.maximum(M - gate * mu, .05 * M) ** 2) / Nb
    out = dict(Eu=pool_windows(Eu), Eg=pool_windows(Eg), level=np.array(lv), scale=scale)
    if keep_raw: out["x"] = x
    return out


# ---------------------------------------------------------------- B1: GCC-PHAT on all pairs, mapped along graph paths
def srp_setup(net):
    pairs = [(i, j) for i in range(net.S) for j in range(i)]
    T = np.array([[[net.dist(e, x, *_node(net, s)) for s in net.sensors] for x in XI_GRID] for e in range(net.E)]) / 5100.
    return pairs, T
def _node(net, v):
    e = np.where((net.edges == v).any(1))[0][0]; return e, float(net.edges[e, 1] == v)
def srp_map(x, pairs, T, tol=.6e-3):
    """x: (S, n) one window. Returns (E, 21) mean PHAT envelope, in units of its own noise level."""
    n = 2 ** 16; X = rfft(x, n, axis=-1); f = np.fft.rfftfreq(n, 1 / FS); m = (f > 22e3) & (f < 98e3); X = X * m
    X /= np.abs(X) + 1e-9; out = 0; w = int(tol * FS); 
    for i, j in pairs:
        c = np.zeros(n, complex); c[:len(f)] = X[i] * X[j].conj(); c = np.abs(ifft(c)); c /= np.sqrt((c ** 2).mean())
        k = 2 * w // 8 * 8; mx = c.reshape(-1, 32).max(1)                   # block maxima, 0.128 ms
        lag = np.round((T[..., i] - T[..., j]) * FS / 32).astype(int); r = w // 32 
        q = np.max([mx[(lag + o) % len(mx)] for o in range(-r, r + 1)], 0); out = out + q
    return out / len(pairs)
