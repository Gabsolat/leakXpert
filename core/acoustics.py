"""Reduced-order acoustic model of a gas pipe network (thesis Sections 3.4-3.6)."""
from dataclasses import dataclass, field
import numpy as np

R = 8.314; RHO_S = 7850.0; C_S = 5100.0; EPS = -0.02; F_REF = 60e3; KAPPA = 0.05
FS = 250_000; NREC = 2 ** 16; NFFT = 512; HOP = 128; POOL = 8
WIN_FRAMES = 256; T_FRAMES = WIN_FRAMES // POOL; DT = POOL * HOP / FS          # 32 pooled frames of 4.096 ms
BANDS = np.array([(20e3 + 10e3 * i, 30e3 + 10e3 * i) for i in range(8)]); F_C = BANDS.mean(1)
XI_GRID = np.linspace(0, 1, 21); DB = 8.686
GASES = {"methane": dict(M=.01604, g=1.31, mu=1.1e-5, Pr=.77, Zc=.90),
         "nitrogen": dict(M=.02801, g=1.40, mu=1.76e-5, Pr=.71, Zc=1.0)}
ETA = {"exposed": 1e-4, "coated": 2e-4, "buried": 4e-4}


@dataclass
class Network:
    name: str; edges: np.ndarray; L: np.ndarray; d: np.ndarray; t: np.ndarray
    install: list; sensors: np.ndarray; pos: dict; labels: list = None
    gas: str = "methane"; gamma_t: float = 0.5
    def __post_init__(s):
        s.N = int(s.edges.max()) + 1; s.E = len(s.edges); s.S = len(s.sensors)
        s.eta = np.array([ETA[i] for i in s.install])
        s.labels = s.labels or [str(i) for i in range(s.N)]
        deg = np.bincount(s.edges.ravel(), minlength=s.N); s.deg = deg; s.term = np.where(deg == 1)[0]
        D = np.full((s.N, s.N), np.inf); np.fill_diagonal(D, 0)
        for (u, v), l in zip(s.edges, s.L): D[u, v] = D[v, u] = min(D[u, v], l)
        for k in range(s.N): D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1])
        s.D = D
    def edge_name(s, e): return f"{s.labels[s.edges[e,0]]}–{s.labels[s.edges[e,1]]}"
    def dist(s, e1, x1, e2, x2):
        """Shortest along-pipe distance between two positions."""
        if e1 == e2: d0 = abs(x1 - x2) * s.L[e1]
        else: d0 = np.inf
        a = [(s.edges[e1, 0], x1 * s.L[e1]), (s.edges[e1, 1], (1 - x1) * s.L[e1])]
        b = [(s.edges[e2, 0], x2 * s.L[e2]), (s.edges[e2, 1], (1 - x2) * s.L[e2])]
        return min(d0, min(da + s.D[u, v] + db for u, da in a for v, db in b))


def gas_state(p_bar, T, gas="methane"):
    g = GASES[gas]; rho = p_bar * 1e5 * g["M"] / (g["Zc"] * R * T)
    return rho, np.sqrt(g["g"] * g["Zc"] * R * T / g["M"]), g["mu"] / rho


def alpha_terms(f, d, t, eta, p_bar, T=288., gas="methane"):
    """Three attenuation terms of Eq. (3.4), Np/m."""
    rho, c, nu = gas_state(p_bar, T, gas); g = GASES[gas]; w = 2 * np.pi * np.asarray(f, float)
    k = np.sqrt(w * nu / 2) / (d / 2 * c) * (1 + (g["g"] - 1) / np.sqrt(g["Pr"]))
    return k, w * eta / (2 * C_S), np.broadcast_to(KAPPA * rho * c / (RHO_S * C_S * t), w.shape)


def alpha(f, d, t, eta, p_bar, T=288., gas="methane"): return sum(alpha_terms(f, d, t, eta, p_bar, T, gas))
def speed(f): return C_S * (1 + EPS * (np.asarray(f, float) - F_REF) / F_REF)
def group_speed(): return C_S / (1 - EPS)


def impedance(net): return RHO_S * C_S / (np.pi * (net.d + net.t) * net.t)


class Solver:
    """Nodal admittance solution on a frequency grid; Eq. (3.8). rand = domain randomisation (+-10 %)."""
    def __init__(s, net, freqs, p_bar, T=288., rng=None, twin=False, a_scale=None, node_cond=True):
        s.net, s.f, s.twin = net, freqs, twin; nf = len(freqs)
        ra = rng.uniform(.9, 1.1, net.E) if rng is not None else np.ones(net.E)
        rc = rng.uniform(.9, 1.1) if rng is not None else 1.
        rg = rng.uniform(.9, 1.1, net.N) if rng is not None else np.ones(net.N)
        if a_scale is not None: ra = ra * a_scale
        al = np.stack([alpha(freqs, net.d[e], net.t[e], net.eta[e], p_bar, T, net.gas) * ra[e] for e in range(net.E)])
        if twin: al = al + np.array([.03 if i == "coated" else .01 for i in net.install])[:, None] / DB
        k1 = 2 * np.pi * freqs / (speed(freqs) * rc) - 1j * al
        y1 = 1 / impedance(net); y1 = y1 / y1.max(); M = 2 if twin else 1; n = net.N
        Y = np.zeros((nf, M * n, M * n), complex); s.k = [k1]; s.gam = net.gamma_t * rg
        s._stamp(Y, k1, y1, 0)
        if twin:                                     # second, fluid-borne mode and conversion at tees/ends
            _, cg, _ = gas_state(p_bar, T, net.gas)
            a2 = np.stack([alpha_terms(freqs, net.d[e], net.t[e], net.eta[e], p_bar, T, net.gas)[0] for e in range(net.E)])
            k2 = 2 * np.pi * freqs / cg - 1j * a2; s.k.append(k2); s._stamp(Y, k2, y1, n)
            for v in range(n):
                c = .15 * y1.mean()
                Y[:, v, v] += c; Y[:, v + n, v + n] += c; Y[:, v, v + n] -= c; Y[:, v + n, v] -= c
        B = np.zeros((M * n, net.S), complex); B[net.sensors, range(net.S)] = 1
        if twin: B[net.sensors + n, range(net.S)] = .3
        s.Z = np.linalg.solve(Y, np.broadcast_to(B, (nf,) + B.shape))      # (nf, nodes, sensors) by reciprocity
    def _stamp(s, Y, k, y, o):
        net = s.net
        for e, (u, v) in enumerate(net.edges):
            kl = k[e] * net.L[e]; q = y[e] / (1j * np.sin(kl)); c = np.cos(kl)
            Y[:, u + o, u + o] += q * c; Y[:, v + o, v + o] += q * c; Y[:, u + o, v + o] -= q; Y[:, v + o, u + o] -= q
        for v in net.term:
            e = np.where((net.edges == v).any(1))[0][0]; g = s.gam[v]; Y[:, v + o, v + o] += y[e] * (1 - g) / (1 + g)
    def H(s, e, xi):
        """Transfer functions leak -> sensors, (nf, S)."""
        net = s.net; L = net.L[e]; u, v = net.edges[e]; out = 0
        for m, k in enumerate(s.k):
            kl = k[e] * L; o = m * net.N; w = 1. if m == 0 else .5
            a = np.sin(k[e] * L * (1 - xi)) / np.sin(kl); b = np.sin(k[e] * L * xi) / np.sin(kl)
            out = out + w * (a[:, None] * s.Z[:, u + o] + b[:, None] * s.Z[:, v + o])
        return out
    def H_node(s, n): return s.Z[:, n]


# ---------------------------------------------------------------- edge features and forward table
def edge_features(net, p_bar, T, zref=None):
    """phi_e of Eq. (3.7): 8 band losses (dB), ln tau, ln Z/Zref, ln L."""
    loss = np.stack([DB * alpha(F_C, net.d[e], net.t[e], net.eta[e], p_bar, T, net.gas) * net.L[e] for e in range(net.E)])
    Z = impedance(net); zref = zref or RHO_S * C_S / (np.pi * .209 * .009)
    return np.concatenate([loss, np.log(net.L / C_S)[:, None], np.log(Z / zref)[:, None], np.log(net.L)[:, None]], 1).astype("f4")


def forward_table(net, p_bar, T, n_per_band=60):
    """G[e, xi, s, b]: band-mean squared transfer function."""
    f = np.concatenate([np.linspace(a + 40, b - 40, n_per_band) + np.random.default_rng(1).uniform(-30, 30, n_per_band) for a, b in BANDS])
    sv = Solver(net, f, p_bar, T)
    G = np.stack([np.stack([(np.abs(sv.H(e, x)) ** 2).reshape(8, n_per_band, net.S).mean(1).T for x in XI_GRID]) for e in range(net.E)])
    return G.astype("f4")


# ---------------------------------------------------------------- networks
def b18():
    r = [(0,1,120,400,12,"c"),(1,2,140,400,12,"c"),(2,3,140,400,12,"c"),(3,4,140,400,12,"c"),(4,5,140,400,12,"c"),
         (1,6,110,200,9,"e"),(6,7,120,200,9,"e"),(6,16,95,100,7,"e"),(2,8,120,200,9,"c"),(8,10,120,200,9,"c"),
         (10,3,110,200,9,"c"),(10,17,100,100,7,"c"),(3,11,120,200,9,"c"),(11,12,140,200,9,"c"),(4,13,110,200,9,"c"),
         (13,14,100,200,9,"c"),(14,5,125,200,9,"c"),(14,15,100,100,7,"c")]
    lab = [0,1,2,3,4,5,6,7,8,10,11,12,13,14,15,16,17]; ix = {l: i for i, l in enumerate(lab)}
    xy = {0:(0,0),1:(120,0),2:(260,8),3:(400,0),4:(540,8),5:(680,0),6:(120,110),7:(120,230),8:(270,-110),10:(390,-110),
          11:(400,120),12:(500,200),13:(540,115),14:(640,115),15:(640,215),16:(25,110),17:(390,-215)}
    return Network("B18-R", np.array([(ix[a], ix[b]) for a, b, *_ in r]), np.array([x[2] for x in r], float),
                   np.array([x[3] for x in r]) / 1e3, np.array([x[4] for x in r]) / 1e3,
                   [{"c": "coated", "e": "exposed"}[x[5]] for x in r],
                   np.array([ix[i] for i in (0,2,4,5,7,10,12,15,17)]), {ix[k]: v for k, v in xy.items()}, [str(l) for l in lab])


def random_network(n, seed):
    """Seeded spanning tree plus a few loops, 80-180 m segments, planar-ish layout."""
    rng = np.random.default_rng(seed); pos = {0: (0., 0.)}; E = []; L = []; deg = np.zeros(n, int)
    for v in range(1, n):
        for _ in range(500):
            u = rng.integers(0, v)
            if deg[u] >= 3: continue
            l = rng.uniform(80, 180); a = rng.integers(0, 8) * np.pi / 4 + rng.normal(0, .12)
            q = (pos[u][0] + l * np.cos(a), pos[u][1] + l * np.sin(a))
            if min(np.hypot(q[0] - x, q[1] - y) for x, y in pos.values()) > 75: break
        pos[v] = q; E.append((u, v)); L.append(l); deg[u] += 1; deg[v] += 1
    c = sorted((np.hypot(pos[a][0]-pos[b][0], pos[a][1]-pos[b][1]), a, b) for a in range(n) for b in range(a)
               if (b, a) not in E and deg[a] <= 2 and deg[b] <= 2)
    k = 0
    for q, a, b in c:
        if 80 <= q <= 180 and deg[a] <= 2 and deg[b] <= 2: E.append((b, a)); L.append(q); deg[a] += 1; deg[b] += 1; k += 1
        if k == max(2, n // 12): break
    m = len(E); d = rng.choice([.1, .2, .2, .4], m); t = np.array([{.1:.007,.2:.009,.4:.012}[x] for x in d])
    s = [v for v in range(n) if deg[v] == 1]; rest = [v for v in range(n) if deg[v] > 1]; E = np.array(E)
    net = Network(f"U{n}", E, np.array(L), d, t, list(rng.choice(["coated", "exposed"], m, p=[.75, .25])), np.array(s), pos)
    while len(s) < round(.53 * n):                  # farthest-point placement for the remaining sensors
        v = max((v for v in rest if v not in s), key=lambda v: net.D[v, s].min()); s.append(v)
    net.sensors = np.array(sorted(s)); net.S = len(s); return net


def rig():
    """Virtual (simulated) version of the planned nitrogen rig: one loop, three branches."""
    r = [(0,1,6),(1,2,5),(2,3,6),(3,4,5),(4,1,6),(2,5,4),(3,6,4),(0,7,3)]
    xy = {0:(0,0),1:(6,0),2:(11,0),3:(11,-6),4:(6,-6),5:(15,0),6:(15,-6),7:(0,3)}
    m = len(r)
    return Network("V-RIG", np.array([x[:2] for x in r]), np.array([x[2] for x in r], float), np.full(m, .0525), np.full(m, .0039),
                   ["exposed"] * m, np.array([1, 4, 5, 6, 7]), xy, gas="nitrogen")
