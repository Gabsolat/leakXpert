"""ST-GAE: shared TCN, physics-biased delay-aligned graph attention, decoder, edge head (thesis Section 3.7)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .acoustics import DT, T_FRAMES, C_S, XI_GRID

PHI_MU = np.r_[np.full(8, 18.), -3.8, 0., 4.8].astype("f4"); PHI_SD = np.r_[np.full(8, 8.), .25, .8, .25].astype("f4")


class Graph:
    """Directed edges (two per pipe) plus self-connections, delays in pooled frames."""
    def __init__(s, net):
        e = torch.as_tensor(net.edges); n = net.N; E = len(e)
        s.N, s.E = n, E; s.und = e
        s.src = torch.cat([e[:, 0], e[:, 1], torch.arange(n)]); s.dst = torch.cat([e[:, 1], e[:, 0], torch.arange(n)])
        s.pid = torch.cat([torch.arange(E), torch.arange(E), torch.full((n,), E)])
        s.delay = torch.cat([torch.as_tensor(np.round(net.L / C_S / DT)).long().repeat(2), torch.zeros(n, dtype=torch.long)])
        s.sensors = torch.as_tensor(net.sensors).long(); s.S = len(s.sensors)


class TCNBlock(nn.Module):
    def __init__(s, D, d, causal=True, p=.1):
        super().__init__(); s.c = nn.ModuleList([nn.Conv1d(D, D, 3, dilation=d) for _ in range(2)])
        s.n = nn.ModuleList([nn.LayerNorm(D) for _ in range(2)]); s.pad = (2 * d, 0) if causal else (d, d); s.p = p
    def forward(s, x):                                  # (B, D, T)
        h = x
        for c, n in zip(s.c, s.n): h = F.gelu(n(c(F.pad(h, s.pad)).transpose(1, 2)).transpose(1, 2))
        return x + F.dropout(h, s.p, s.training)


class GAT(nn.Module):
    def __init__(s, D, H, opt):
        super().__init__(); s.H, s.K, s.opt = H, D // H, opt
        s.ws = nn.Linear(D, D); s.wd = nn.Linear(D, D); s.we = nn.Linear(11, D); s.selfe = nn.Parameter(torch.zeros(D))
        s.wv = nn.Linear(D, D); s.a = nn.Parameter(torch.randn(H, D // H) * .2); s.gam = nn.Parameter(torch.ones(1)); s.ln = nn.LayerNorm(D)
        s.att = None
    def forward(s, h, g, phi, bias):                    # h (B, N, T, D); phi (B, E, 11) scaled; bias (B, E)
        B, N, T, D = h.shape; o = s.opt
        if o["delay"]:
            t = torch.arange(T)[None] - g.delay[:, None]; hp = F.pad(h, (0, 0, 1, 0)); hs = hp[:, g.src[:, None], (t + 1).clamp(min=0)]
        else: hs = h[:, g.src]
        v = s.wv(hs)
        if o["gcn"]:
            deg = torch.bincount(g.dst, minlength=N).float(); w = (deg[g.src] * deg[g.dst]) ** -.5
            m = v * w[None, :, None, None]; s.att = None
        else:
            q = s.ws(hs) + s.wd(h)[:, g.dst]
            if o["edge"]: q = q + torch.cat([s.we(phi), s.selfe.expand(B, 1, D)], 1)[:, g.pid][:, :, None]
            e = (F.leaky_relu(q, .2).view(B, -1, T, s.H, s.K) * s.a).sum(-1)
            if o["bias"]: e = e + s.gam.clamp(min=0) * torch.cat([bias, bias.new_zeros(B, 1)], 1)[:, g.pid][:, :, None, None]
            e = e - e.amax(1, keepdim=True).detach(); x = e.exp()
            den = torch.zeros(B, N, T, s.H).index_add(1, g.dst, x); al = x / (den[:, g.dst] + 1e-9)
            s.att = al.detach().mean((2, 3)) if not s.training else None
            m = (v.view(B, -1, T, s.H, s.K) * al[..., None]).reshape(B, -1, T, D)
        return s.ln(h + F.gelu(torch.zeros(B, N, T, D).index_add(1, g.dst, m)))


LNA0 = 5.                                             # offset of the log-amplitude output
def squash(x): return torch.sign(x) * torch.log1p(x.abs())


class STGAE(nn.Module):
    def __init__(s, D=32, H=4, layers=3, blocks=3, bias=True, delay=True, edge=True, uniform=False, gcn=False, phys=True, **_):
        super().__init__(); s.cfg = dict(D=D, H=H, layers=layers, blocks=blocks, bias=bias, delay=delay, edge=edge, uniform=uniform, gcn=gcn, phys=phys)
        opt = dict(bias=bias, delay=delay, edge=edge, gcn=gcn); s.edge, s.uniform = edge, uniform
        s.inp = nn.Conv1d(9, D, 1); s.enc = nn.ModuleList([TCNBlock(D, 2 ** i) for i in range(blocks)])
        s.gat = nn.ModuleList([GAT(D, H, opt) for _ in range(layers)])
        s.dec = nn.Sequential(*[TCNBlock(D, 2 ** i, False) for i in range(2)]); s.out = nn.Conv1d(D, 8, 1)
        s.head = nn.Sequential(nn.Linear(4 * D + 11, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3))
        s.register_buffer("mu", torch.zeros(8)); s.register_buffer("sd", torch.ones(8))
        s.register_buffer("pm", torch.tensor(PHI_MU)); s.register_buffer("ps", torch.tensor(PHI_SD))
        nn.init.constant_(s.head[-1].bias, 0); s.head[-1].bias.data[0] = -2.
    def norm(s, logE): return squash((logE - s.mu) / s.sd)
    def edgef(s, phi):
        if s.uniform:                                     # A4: one decay number per segment, no frequency dependence
            phi = phi.clone(); m = phi[..., :8].mean((-1, -2), keepdim=True); phi[..., :8] = m
        p = (phi - s.pm) / s.ps
        return p if s.edge else torch.zeros_like(p)
    def forward(s, X, mask, g, phi, head=True):
        """X (B, S, T, 8) normalised; mask (B, S) 1 = working sensor."""
        B, S, T, _ = X.shape; D = s.cfg["D"]
        x = torch.cat([X * mask[:, :, None, None], mask[:, :, None, None].expand(B, S, T, 1)], -1)
        x = torch.cat([x, x.new_zeros(1, S, T, 9)]) .reshape(-1, T, 9).transpose(1, 2)
        x = x[: (B * S) + 1]; h = s.inp(x)                 # last row: the zero input shared by all unobserved nodes
        for b in s.enc: h = b(h)
        h = h.transpose(1, 2); z = h[-1].expand(B, g.N, T, D).clone(); z[:, g.sensors] = h[:-1].view(B, S, T, D)
        p = s.edgef(phi); bias = -phi[..., :8].mean(-1) / 8.686
        for l in s.gat: z = l(z, g, p, bias)
        hs = z[:, g.sensors].reshape(B * S, T, D).transpose(1, 2); Xh = s.out(s.dec(hs)).transpose(1, 2).view(B, S, T, 8)
        if not head: return Xh, None, z
        zz = torch.cat([z.mean(2), z.amax(2)], -1); o = s.head(torch.cat([zz[:, g.und[:, 0]], zz[:, g.und[:, 1]], p], -1))
        return Xh, o, zz


class CNNLSTM(nn.Module):
    """B2: Euclidean model on the flattened sensor stack (fixed topology)."""
    def __init__(s, S=9, E=18, D=96, **_):
        super().__init__(); s.cfg = dict(S=S, E=E, D=D); s.c = nn.Sequential(nn.Conv1d(S * 9, D, 3, padding=1), nn.GELU(), nn.Conv1d(D, D, 3, padding=1), nn.GELU(), nn.MaxPool1d(2))
        s.l = nn.LSTM(D, D, batch_first=True); s.o = nn.Sequential(nn.Linear(2 * D, 192), nn.GELU(), nn.Dropout(.1), nn.Linear(192, E * 3)); s.E = E
        s.register_buffer("mu", torch.zeros(8)); s.register_buffer("sd", torch.ones(8)); s.o[-1].bias.data.view(E, 3)[:, 0] = -2.
    norm = STGAE.norm
    def forward(s, X, mask, g, phi, head=True):
        B, S, T, _ = X.shape; x = torch.cat([X * mask[:, :, None, None], mask[:, :, None, None].expand(B, S, T, 1)], -1)
        h, _ = s.l(s.c(x.permute(0, 1, 3, 2).reshape(B, S * 9, T)).transpose(1, 2)); return None, s.o(torch.cat([h.mean(1), h[:, -1]], -1)).view(B, s.E, 3), None


def render(o, G, Nb=1.):
    """Forward consistency, Eq. (3.21): band energies implied by the edge head. G (B, E, 21, S, 8)."""
    q = torch.sigmoid(o[..., 0]); xi = torch.sigmoid(o[..., 1]) * 20; i = xi.detach().floor().clamp(max=19).long(); w = (xi - i)[..., None, None]
    ix = i[..., None, None, None].expand(-1, -1, 1, *G.shape[3:]); G0 = G.gather(2, ix)[:, :, 0]; G1 = G.gather(2, ix + 1)[:, :, 0]
    return ((q * torch.exp(2 * (o[..., 2] + LNA0).clamp(-8, 14)))[..., None, None] * ((1 - w) * G0 + w * G1)).sum(1) + Nb


def nms(q, xi, net, thr, dmin=40.):
    """Graph non-maximum suppression; returns [(edge, xi, q)] sorted by q."""
    keep = []
    for e in np.argsort(-q):
        if q[e] <= thr: break
        adj = [k for k in keep if set(net.edges[k[0]]) & set(net.edges[e])]
        if all(net.dist(e, xi[e], k[0], k[1]) > dmin for k in adj): keep.append((int(e), float(xi[e]), float(q[e])))
    return keep
