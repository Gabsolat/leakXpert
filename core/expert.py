"""Expert-system layer: inference, evidence, leak rate, wall life, risk and maintenance schedule."""
import json, math
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np, pandas as pd, torch
from .acoustics import *
from .generate import simulate, stft_mag, bands, pool_windows, reference, EVENTS, FB
from .model import STGAE, Graph, nms, LNA0
from .inversion import invert

ROOT = Path(__file__).resolve().parent.parent
CD = 0.8


def load_model(name):
    c = torch.load(ROOT / "models" / f"{name}.pt", map_location="cpu", weights_only=True)
    m = STGAE(**c["cfg"]); m.load_state_dict(c["state"]); m.eval(); return m, c["meta"]


def orifice_rate(d_mm, p_bar, T, gas="methane"):
    """Release rate (kg/s) through a round hole to atmosphere; choked or subcritical."""
    g = GASES[gas]; k = g["g"]; A = math.pi * (d_mm / 1e3) ** 2 / 4; p = p_bar * 1e5; r = 1.01325 / p_bar
    if r >= 1: return 0.
    rc = (2 / (k + 1)) ** (k / (k - 1)); r = max(r, rc)
    return CD * A * p * math.sqrt(2 * k / (k - 1) * g["M"] / (g["Zc"] * R * T) * (r ** (2 / k) - r ** ((k + 1) / k)))


def run_scenario(net, p, T, leaks, snr, event, seed, twin=False):
    """leaks: [(edge, xi, orifice_mm, relative level dB)]"""
    rng = np.random.default_rng(seed); sv = Solver(net, FB, p, T, twin=twin); cg = gas_state(p, T, net.gas)[1]
    L = [(e, x, 10 ** (db / 20)) for e, x, _, db in leaks]
    return simulate(net, sv, rng, L, snr if L else None, event, [k[2] for k in leaks] or None, cg, gate=0., keep_raw=True)


def from_raw(x, noise_rms):
    """x: (S, n>=65536) samples at 250 kHz; noise_rms: leak-free RMS per sensor. Returns pooled windows."""
    x = np.asarray(x, float)[:, :NREC]; _, Nb = reference()
    E = bands(np.abs(stft_mag(x / np.asarray(noise_rms)[:, None])) ** 2) / Nb; return pool_windows(E)


@torch.no_grad()
def analyse(model, meta, net, p, T, Eu, mask=None, thr=None):
    """Eu: (W, S, T, 8) band energies relative to noise. Averages the logits of the windows."""
    g = Graph(net); W = len(Eu); mask = np.ones(net.S) if mask is None else np.asarray(mask, float)
    mk = torch.tensor(np.tile(mask, (W, 1)), dtype=torch.float); phi = torch.tensor(np.tile(edge_features(net, p, T), (W, 1, 1)))
    Xn = model.norm(torch.tensor(np.log(np.asarray(Eu) + 1e-6), dtype=torch.float)); thr = meta["thr"] if thr is None else thr
    Xh, o, _ = model(Xn, mk, g, phi); o = o.mean(0).numpy(); att = np.stack([l.att.mean(0).numpy() for l in model.gat])
    q = 1 / (1 + np.exp(-o[:, 0])); pa, pb = meta['platt']; prob = 1 / (1 + np.exp(-(pa * o[:, 0] + pb))); xi = 1 / (1 + np.exp(-o[:, 1])); an = float((((Xn - Xh) ** 2).mean((2, 3)) * mk).max(1)[0].mean())
    Eo = np.exp(np.log(np.asarray(Eu) + 1e-6).mean(0)) * 0 + np.asarray(Eu).mean(0); Eo = Eo.mean(1)
    det = nms(q, xi, net, thr)
    # evidence: occlude one sensor at a time
    imp = np.zeros((net.S, net.E)); lo = o[:, 0]
    if det:
        ms = np.tile(mask, (net.S, 1)); ms[range(net.S), range(net.S)] = 0; X1 = Xn[:1].expand(net.S, -1, -1, -1)
        o0 = model(Xn[:1], mk[:1], g, phi[:1])[1][0, :, 0].numpy()
        o2 = model(X1, torch.tensor(ms, dtype=torch.float), g, phi[:1].expand(net.S, -1, -1))[1][..., 0].numpy(); imp = o0 - o2
    G = forward_table(net, p, T); phys = [r for r in invert(np.maximum(Eo, 1e-3), G, mask) if r[2] > meta["thr_phys"]]
    rows = []
    for k, (e, x, s) in enumerate(det):
        near = [(net.dist(e, x, a, b), a, b) for a, b, *_ in phys]; dmin = min(near)[0] if near else np.inf
        rows.append(dict(edge=e, segment=net.edge_name(e), prob=float(prob[e]), score=s, xi=x, pos_m=x * net.L[e], level_db=8.686 * (o[e, 2] + LNA0),
                         agree_m=dmin, top_sensors=np.argsort(-imp[:, e])[:3].tolist()))
    return dict(q=q, prob=prob, xi=xi, det=rows, thr=thr, anomaly=an, anomaly_thr=meta["thr_anom"], excess_db=10 * np.log10(np.maximum(Eo, 1e-3)),
                phys=[(a, b, c) for a, b, c, *_ in phys], imp=imp, att=att, mask=mask)


def fused_status(r):
    """Traceable decision rules."""
    T = []; n = len(r["det"]); a = r["anomaly"] > r["anomaly_thr"]
    T.append(("R1", "Reconstruction residual above the leak-free limit", a, f"{r['anomaly']:.3g} against limit {r['anomaly_thr']:.3g}"))
    T.append(("R2", "At least one segment above the detection threshold", n > 0, f"{n} segment(s) above {r['thr']:.2f}"))
    ag = n > 0 and all(d["agree_m"] <= 50 for d in r["det"])
    T.append(("R3", "Physics inversion places a source within 50 m of every detection", ag, f"{len(r['phys'])} source(s) from inversion"))
    st = "LEAK CONFIRMED" if n and ag else "LEAK SUSPECTED" if n or r["phys"] else "ANOMALY, NO LEAK LOCATED" if a else "NORMAL"
    return st, T


# ---------------------------------------------------------------- maintenance
def default_assets(net, seed=3):
    r = np.random.default_rng(seed); n = net.E
    return pd.DataFrame(dict(Segment=[net.edge_name(e) for e in range(n)], Length_m=net.L.round(1), OD_mm=((net.d + 2 * net.t) * 1e3).round(0),
        Nominal_wall_mm=(net.t * 1e3).round(1), Measured_wall_mm=(net.t * 1e3 * r.uniform(.72, .98, n)).round(2),
        Corrosion_mm_per_yr=r.uniform(.03, .22, n).round(3), Consequence_1to5=r.integers(1, 6, n), Repair_hours=np.where(net.d >= .4, 16, np.where(net.d >= .2, 10, 6))))


def health(assets, p_max, smys=245., design=.5):
    """Remaining life from Barlow minimum wall and linear corrosion."""
    a = assets.copy(); a["Min_wall_mm"] = (p_max * .1 * a.OD_mm / (2 * smys * design)).round(2)
    a["Remaining_life_yr"] = ((a.Measured_wall_mm - a.Min_wall_mm) / a.Corrosion_mm_per_yr.clip(lower=1e-3)).clip(lower=0).round(1)
    a["Wall_failure_1yr"] = 1 / (1 + np.exp(1.2 * (a.Remaining_life_yr - 3)))        # screening index, not a calibrated probability
    return a


def prioritise(a, r=None, days=(1, 14, 60)):
    """Risk = likelihood x consequence. Likelihood joins the leak evidence and the wall screening index."""
    a = a.copy(); a["Leak_prob"] = 0.; a["Agreed"] = False; a["Detected"] = False
    if r is not None:
        a["Leak_prob"] = r["prob"]
        for d in r["det"]: a.loc[d["edge"], ["Detected", "Agreed"]] = [True, d["agree_m"] <= 50]
    pl = np.where(a.Detected, a.Leak_prob, 0.); a["Likelihood"] = 1 - (1 - pl) * (1 - a.Wall_failure_1yr); a["Risk"] = (100 * a.Likelihood * a.Consequence_1to5 / 5).round(1)
    def rule(x):
        if x.Detected and x.Agreed: return "Repair confirmed leak", days[0], "P1"
        if x.Detected: return "Verify leak on site", min(days[0] * 3, days[1]), "P1"
        if x.Remaining_life_yr < 1: return "Replace or sleeve wall", days[1], "P2"
        if x.Remaining_life_yr < 5: return "Ultrasonic wall survey", days[2], "P3"
        return "Routine inspection", 365, "P4"
    z = a.apply(rule, axis=1, result_type="expand"); a["Action"], a["Due_days"], a["Class"] = z[0], z[1], z[2]
    a["Job_hours"] = np.select([a.Action.str.startswith("Verify"), a.Action.str.startswith("Ultra"), a.Action.str.startswith("Routine")], [4, 3, 2], a.Repair_hours)
    return a.sort_values(["Class", "Risk"], ascending=[True, False])


def schedule(jobs, start, crews=2, hours=8, weekends=False):
    """Earliest-due-date list scheduling with risk as tie-break. P1 jobs may run on any day."""
    free = [datetime.combine(start, datetime.min.time()) + timedelta(hours=8)] * crews; out = []
    def run(t, h, any_day):
        s = None
        while h > 1e-9:
            if t.hour + t.minute / 60 >= 8 + hours or (t.weekday() >= 5 and not (weekends or any_day)):
                t = datetime.combine(t.date() + timedelta(days=1), datetime.min.time()) + timedelta(hours=8); continue
            s = s or t; u = min(h, 8 + hours - t.hour - t.minute / 60); t += timedelta(hours=u); h -= u
        return s, t
    for _, j in jobs.sort_values(["Due_days", "Risk"], ascending=[True, False]).iterrows():
        c = int(np.argmin(free)); s, t = run(free[c], float(j.Job_hours), j.Class == "P1"); free[c] = t
        due = datetime.combine(start + timedelta(days=int(j.Due_days)), datetime.min.time()) + timedelta(hours=24)
        out.append(dict(Segment=j.Segment, Action=j.Action, Class=j.Class, Crew=f"Crew {c+1}", Start=s, Finish=t, Due=due, On_time=t <= due, Risk=j.Risk))
    return pd.DataFrame(out)
