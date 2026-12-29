"""LeakXpert: acoustic leak localization and maintenance planning for gas pipe networks."""
import io, json
from datetime import date, timedelta
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st, torch
from core.acoustics import *
from core import expert as X
from core.generate import EVENTS

torch.set_num_threads(1)
st.set_page_config(page_title="LeakXpert", page_icon=":material/sensors:", layout="wide")
BLUE, ORANGE, INK, MUTED, GRID, CRIT, WARN, GOOD = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#dc3c3d", "#fbb315", "#0aac23"
SEQ = [[0, "#d9dee5"], [.15, "#b6d5f8"], [.5, "#f2a600"], [1, "#dc3c3d"]]
st.markdown("""<style>
.block-container{padding-top:2.6rem;max-width:1380px} h1{font-size:1.75rem!important;letter-spacing:-.01em} h2{font-size:1.25rem!important} h3{font-size:1.05rem!important}
.status{border-left:6px solid var(--c);background:#f3f5f8;padding:.8rem 1.1rem;border-radius:4px;margin:.2rem 0 1rem}
.status b{font-size:1.15rem}.status span{color:#555}
[data-testid=stMetric]{background:#f3f5f8;border-radius:4px;padding:.65rem .9rem}</style>""", unsafe_allow_html=True)


@st.cache_resource
def model(name): return X.load_model(name)
@st.cache_resource
def networks():
    return {"B18-R benchmark (17 nodes)": b18(), "U24 (24 nodes)": random_network(24, 11), "U32 (32 nodes)": random_network(32, 12), "U40 (40 nodes)": random_network(40, 14)}
@st.cache_data
def results(): return json.load(open(X.ROOT / "models" / "summary.json"))


def fig_base(f, h=430, **k):
    f.update_layout(height=h, margin=dict(l=10, r=10, t=64, b=10), paper_bgcolor="#fff", plot_bgcolor="#fff", font=dict(family="Arial", size=13, color=INK),
                    legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right"), hoverlabel=dict(bgcolor="#fff"), **k)
    f.update_xaxes(gridcolor=GRID, linecolor="#c2c2c2", zeroline=False); f.update_yaxes(gridcolor=GRID, linecolor="#c2c2c2", zeroline=False); return f


def at(net, e, x):
    a, b = net.edges[e]; p, q = net.pos[a], net.pos[b]; return p[0] + x * (q[0] - p[0]), p[1] + x * (q[1] - p[1])


def net_map(net, q=None, det=(), true=(), phys=(), excess=None, title="", val_name="Leak probability"):
    f = go.Figure(); v = np.zeros(net.E) if q is None else np.asarray(q)
    import plotly.colors as pc
    for e in range(net.E):
        (x0, y0), (x1, y1) = at(net, e, 0), at(net, e, 1); c = pc.sample_colorscale(SEQ, [float(np.clip(v[e], 0, 1))])[0] if q is not None else "#8a94a0"
        f.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(width=4 + 14 * net.d[e], color=c), hoverinfo="skip", showlegend=False))
    m = [at(net, e, .5) for e in range(net.E)]
    f.add_trace(go.Scatter(x=[a for a, _ in m], y=[b for _, b in m], mode="markers", marker=dict(size=22, color=v, colorscale=SEQ, cmin=0, cmax=1, opacity=0.01, showscale=q is not None, colorbar=dict(title=val_name, thickness=12)), showlegend=False,
        text=[f"<b>{net.edge_name(e)}</b><br>{val_name}: {v[e]:.2f}<br>{net.L[e]:.0f} m, {net.d[e]*1e3:.0f} mm, {net.install[e]}" for e in range(net.E)], hoverinfo="text"))
    s = net.sensors; o = [n for n in range(net.N) if n not in s]
    f.add_trace(go.Scatter(x=[net.pos[n][0] for n in o], y=[net.pos[n][1] for n in o], mode="markers+text", text=[net.labels[n] for n in o], textposition="top right", marker=dict(size=9, color="#fff", line=dict(width=1.5, color=INK)), name="Junction or end", hoverinfo="skip"))
    f.add_trace(go.Scatter(x=[net.pos[n][0] for n in s], y=[net.pos[n][1] for n in s], mode="markers+text", text=[net.labels[n] for n in s], textposition="top right", marker=dict(symbol="diamond", size=13, color=BLUE, line=dict(width=1.5, color="#fff")), name="Sensor",
        hovertext=[f"Sensor at node {net.labels[n]}" + (f"<br>Strongest band: {excess[i].max():.1f} dB above noise" if excess is not None else "") for i, n in enumerate(s)], hoverinfo="text"))
    for name, P, sym, col, sz, op in (("ST-GAE location", det, "star", CRIT, 19, 1.5), ("Physics inversion", phys, "circle-open", ORANGE, 20, 2.5), ("True leak", true, "x-thin", INK, 11, 2.5)):
        if len(P):
            xy = [at(net, a, b) for a, b in P]
            f.add_trace(go.Scatter(x=[a for a, _ in xy], y=[b for _, b in xy], mode="markers", marker=dict(symbol=sym, size=sz, color=col, line=dict(width=op, color=col if "thin" in sym or "open" in sym else "#fff")), name=name,
                hovertext=[f"{name}<br>{net.edge_name(a)}, {b*net.L[a]:.0f} m from node {net.labels[net.edges[a,0]]}" for a, b in P], hoverinfo="text"))
    fig_base(f, 520, title=dict(text=title, font=dict(size=15))); f.update_layout(legend=dict(y=-.02, yanchor="top", x=0, xanchor="left")); f.update_xaxes(visible=False); f.update_yaxes(visible=False, scaleanchor="x"); return f


def status_box(s, sub):
    c = {"LEAK CONFIRMED": CRIT, "LEAK SUSPECTED": WARN, "NORMAL": GOOD}.get(s, WARN); ic = {"LEAK CONFIRMED": "■", "NORMAL": "●"}.get(s, "▲")
    st.markdown(f'<div class="status" style="--c:{c}"><b>{ic} {s}</b><br><span>{sub}</span></div>', unsafe_allow_html=True)


def explain(net, r):
    T = []
    for d in r["det"]:
        s = d["top_sensors"]; e = d["edge"]; ex = r["excess_db"]; k = int(np.argmax(ex.mean(1))); u, v = net.edges[e]
        T.append(f"**Segment {d['segment']}** has a calibrated leak probability of {d['prob']:.2f}, placed **{d['pos_m']:.0f} m from node {net.labels[u]}** ({net.L[e]-d['pos_m']:.0f} m from node {net.labels[v]}). "
                 f"The decision leans most on the sensors at nodes {', '.join(net.labels[net.sensors[i]] for i in s)}: masking them lowers the detection score most. "
                 + (f"The physics inversion, which uses no learning, puts a source {d['agree_m']:.0f} m away, so the two methods agree." if d["agree_m"] <= 50 else
                    "The physics inversion does not place a source within 50 m, so confirm on site before digging or isolating."))
    return T


def show_analysis(net, r, true=()):
    s, trace = X.fused_status(r); n = len(r["det"])
    status_box(s, {"LEAK CONFIRMED": "The network model and the physics inversion agree on the location.", "LEAK SUSPECTED": "Only one of the two methods supports a leak, or they disagree on where it is.",
                   "NORMAL": "No segment is above the threshold and the signals look like leak-free noise."}.get(s, "The signals differ from leak-free noise, but no segment stands out."))
    a, b = st.columns([3, 2])
    with a: st.plotly_chart(net_map(net, r["prob"], [(d["edge"], d["xi"]) for d in r["det"]], true, [p[:2] for p in r["phys"]], r["excess_db"], "Predicted leak probability by segment"), width="stretch", key="map")
    with b:
        st.subheader("Detected leaks")
        if n: st.dataframe(pd.DataFrame([{"Segment": d["segment"], "Probability": round(d["prob"], 3), "Position (m)": round(d["pos_m"], 1), "Gap to physics (m)": None if np.isinf(d["agree_m"]) else round(d["agree_m"], 1)} for d in r["det"]]), hide_index=True, width="stretch")
        else: st.write("None above the threshold.")
        if len(true):
            E = [min((net.dist(e, x, d["edge"], d["xi"]) for d in r["det"]), default=np.inf) for e, x in true]
            st.write("**Check against the simulated truth**"); st.dataframe(pd.DataFrame({"True segment": [net.edge_name(e) for e, _ in true], "True position (m)": [round(x * net.L[e], 1) for e, x in true], "Nearest detection (m)": [None if np.isinf(q) else round(q, 1) for q in E]}), hide_index=True, width="stretch")
        st.subheader("Decision rules")
        for i, t, v, w in trace: st.markdown(f"**{i} {'✔ Yes' if v else '✘ No'}** · {t} ({w})")
    st.subheader("Why the system says this")
    for t in explain(net, r) or ["All segment probabilities are below the detection threshold."]: st.markdown("- " + t)
    a, b = st.columns(2); lab = [net.labels[k] for k in net.sensors]
    with a:
        f = go.Figure(go.Heatmap(z=r["excess_db"], x=[f"{c/1e3:.0f}" for c in F_C], y=["Node " + l for l in lab], colorscale=[[0, "#f3f8fe"], [.5, "#519ced"], [1, "#0e3d7e"]], colorbar=dict(title="dB", thickness=12), hovertemplate="%{y}, %{x} kHz: %{z:.1f} dB<extra></extra>"))
        fig_base(f, 360, title="Band energy above leak-free noise"); f.update_xaxes(title="Band centre (kHz)"); st.plotly_chart(f, width="stretch", key="heat")
    with b:
        o = np.argsort(-r["q"])[:10]; hit = {d["edge"] for d in r["det"]}; f = go.Figure(go.Bar(y=[net.edge_name(e) for e in o][::-1], x=r["prob"][o][::-1], orientation="h", marker_color=[CRIT if e in hit else "#9dc8f7" for e in o][::-1], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig_base(f, 360, title="Ten most likely segments (red = reported)"); f.update_xaxes(range=[0, 1.02], title="Leak probability"); f.update_yaxes(type="category"); st.plotly_chart(f, width="stretch", key="bars")


# ================================================================ sidebar
with st.sidebar:
    st.markdown("## LeakXpert"); st.caption("Acoustic leak localization and maintenance planning")
    page = st.radio("Section", ["Simulate and predict", "Analyse recorded signals", "Maintenance planner", "Model performance"], label_visibility="collapsed")
    st.divider(); N = dict(networks())
    if "custom" in st.session_state: N["My network"] = st.session_state.custom
    nm = st.selectbox("Network", list(N), key="netname"); net = N[nm]
    p = st.slider("Line pressure (bar, absolute)", 5., 70., 40., .5); Tc = st.slider("Gas temperature (°C)", -3, 32, 15); TK = Tc + 273.15
    mdl = "stgae_multi"; m, meta = model(mdl)
    st.caption(f"{net.E} segments, {net.L.sum():,.0f} m, {net.S} sensors. Model: {meta['label']}.")
    st.warning("Trained on simulated signals only. Not validated on a live pipeline: use as decision support, never as the only safeguard.", icon=":material/warning:")

# ================================================================ pages
if page == "Simulate and predict":
    st.title("Simulate a leak and predict where it is"); st.write("Set up a scenario. The acoustic model creates the sensor signals, then the trained network sees only those signals and reports what it finds.")
    names = [net.edge_name(e) for e in range(net.E)]
    with st.form("scn"):
        k = st.columns([1, 1, 1, 1]); nl = k[0].selectbox("Number of leaks", [0, 1, 2, 3], index=2); snr = k[1].slider("Signal-to-noise ratio at the best sensor (dB)", -5, 25, 18)
        ev = k[2].selectbox("Interference", EVENTS, format_func=lambda s: s.capitalize()); seed = k[3].number_input("Random seed", 0, 9999, 7)
        df = pd.DataFrame(dict(Segment=[names[min(i, net.E - 1)] for i in (9, 13, 4)], Position_pct=[40, 55, 30], Orifice_mm=[2., 1.5, 1.], Relative_level_dB=[0., -3., -6.]))
        st.caption("Leak table: the first rows are used, up to the number of leaks chosen. Position is a percentage from the first node of the segment. The level is relative to the first leak.")
        ed = st.data_editor(df, hide_index=True, width="stretch", column_config={"Segment": st.column_config.SelectboxColumn(options=names, required=True), "Position_pct": st.column_config.NumberColumn("Position (%)", min_value=0, max_value=100, required=True),
            "Orifice_mm": st.column_config.NumberColumn("Orifice (mm)", min_value=.5, max_value=5., step=.1, required=True), "Relative_level_dB": st.column_config.NumberColumn("Relative level (dB)", min_value=-10., max_value=0., required=True)}, key="leaks_" + nm)
        go_ = st.form_submit_button("Run simulation and prediction", type="primary")
    if go_:
        rows = ed.iloc[:nl]
        if rows.Segment.duplicated().any(): st.error("Choose a different segment for each leak. The model assumes at most one leak per segment."); st.stop()
        L = [(names.index(r.Segment), r.Position_pct / 100, r.Orifice_mm, r.Relative_level_dB) for r in rows.itertuples()]
        with st.spinner("Solving the acoustic network and running the model"):
            o = X.run_scenario(net, p, TK, L, snr, ev, int(seed)); r = X.analyse(m, meta, net, p, TK, o["Eu"])
        st.session_state.last = dict(net=nm, r=r, true=[(a, b) for a, b, *_ in L], leaks=L, raw=o["x"].astype("f4"), p=p, T=TK, inputs=(snr, ev, int(seed)))
    z = st.session_state.get("last")
    if z and z["net"] == nm:
        if (z["p"], z["T"]) != (p, TK): st.info("Pressure or temperature changed since this run. Run again to update.")
        show_analysis(net, z["r"], z["true"])
        if z["leaks"]:
            st.subheader("Estimated gas release"); q = [X.orifice_rate(l[2], z["p"], z["T"]) for l in z["leaks"]]
            st.dataframe(pd.DataFrame({"Segment": [names[l[0]] for l in z["leaks"]], "Orifice (mm)": [l[2] for l in z["leaks"]], "Release (kg/h)": [round(a * 3600, 2) for a in q], "Methane lost per day (kg)": [round(a * 86400, 1) for a in q]}), hide_index=True, width="stretch")
            st.caption("From the entered orifice and pressure with the standard compressible orifice equation (discharge coefficient 0.8). The model does not estimate hole size from sound.")
        with st.expander("Raw simulated signals"):
            s = st.selectbox("Sensor", range(net.S), format_func=lambda i: "Node " + net.labels[net.sensors[i]]); y = z["raw"][s]; e = np.sqrt((y[: len(y) // 256 * 256].reshape(-1, 256) ** 2).mean(1))
            f = go.Figure(go.Scatter(x=np.arange(len(e)) * 256 / FS * 1e3, y=e, line=dict(color=BLUE, width=1.6))); fig_base(f, 280, title="Signal envelope (1.02 ms RMS, noise = 1)"); f.update_xaxes(title="Time (ms)"); f.update_yaxes(title="RMS", rangemode="tozero"); st.plotly_chart(f, width="stretch", key="env")
            b = io.StringIO(); pd.DataFrame(z["raw"].T, columns=["node_" + net.labels[k] for k in net.sensors]).to_csv(b, index=False, float_format="%.4f"); st.download_button("Download signals (CSV, usable on the next page)", b.getvalue(), "leakxpert_signals.csv", "text/csv")

elif page == "Analyse recorded signals":
    st.title("Analyse recorded signals")
    st.write(f"Upload one CSV with one column per sensor, sampled at 250 kHz, with at least {NREC:,} rows (262 ms). Columns must follow the sensor order of the network selected on the left.")
    st.dataframe(pd.DataFrame({"Column": range(1, net.S + 1), "Sensor at node": [net.labels[k] for k in net.sensors]}).astype(str).T, width="stretch")
    up = st.file_uploader("Signals (CSV)", type="csv"); rf = st.file_uploader("Leak-free reference recording (CSV, same layout, optional)", type="csv")
    st.caption("Without a reference, each channel is assumed to have a leak-free noise level of 1, which is right only for signals downloaded from the simulator.")
    if up:
        try: d = pd.read_csv(up).astype(float)
        except Exception as e: st.error(f"The file could not be read as numbers: {e}"); st.stop()
        if d.shape[1] != net.S: st.error(f"This network has {net.S} sensors, but the file has {d.shape[1]} columns."); st.stop()
        if len(d) < NREC: st.error(f"At least {NREC:,} rows are needed. The file has {len(d):,}."); st.stop()
        if not np.isfinite(d.values).all(): st.error("The file has empty or non-numeric cells."); st.stop()
        nr = np.ones(net.S)
        if rf:
            q = pd.read_csv(rf).astype(float)
            if q.shape[1] != net.S or len(q) < 1000: st.error("The reference file must have the same columns and at least 1,000 rows."); st.stop()
            nr = q.std().values
        dead = d.std().values < 1e-9; nr = np.where(nr < 1e-9, 1, nr)
        if dead.any(): st.warning("Flat channels were masked: node " + ", ".join(net.labels[net.sensors[i]] for i in np.where(dead)[0]))
        r = X.analyse(m, meta, net, p, TK, X.from_raw(d.values.T, nr), mask=~dead); st.session_state.last = dict(net=nm, r=r, true=[], leaks=[], raw=d.values.T[:, :NREC].astype("f4"), p=p, T=TK, inputs=None); show_analysis(net, r)
    st.divider(); st.subheader("Use your own network")
    st.write("Edit the pipe table and load it. It must be one connected network of steel pipe with at most 50 nodes, and segments near the 80–180 m used in training.")
    t0 = pd.DataFrame([(net.labels[a], net.labels[b], l, d * 1e3, t * 1e3, i) for (a, b), l, d, t, i in zip(net.edges, net.L, net.d, net.t, net.install)], columns=["From", "To", "Length_m", "Diameter_mm", "Wall_mm", "Installation"])
    te = st.data_editor(t0, num_rows="dynamic", width="stretch", key="ne_" + nm, column_config={"Installation": st.column_config.SelectboxColumn(options=["exposed", "coated"])}); sn = st.text_input("Sensor nodes (comma separated)", ", ".join(net.labels[k] for k in net.sensors))
    if st.button("Load this network"):
        import networkx as nx
        try:
            te = te.dropna(); lab = list(dict.fromkeys(list(te.From.astype(str)) + list(te.To.astype(str)))); ix = {l: i for i, l in enumerate(lab)}; sl = [s.strip() for s in sn.split(",") if s.strip()]
            G = nx.Graph([(ix[str(a)], ix[str(b)]) for a, b in zip(te.From, te.To)])
            assert len(lab) <= 50, "More than 50 nodes."; assert nx.is_connected(G), "The network is not connected."; assert G.number_of_edges() == len(te), "Two pipes join the same pair of nodes."; assert not any(a == b for a, b in G.edges), "A pipe starts and ends at the same node."
            assert all(s in ix for s in sl) and len(sl) >= 2, "Give at least two sensors at existing nodes."; assert (te[["Length_m", "Diameter_mm", "Wall_mm"]] > 0).all().all(), "Lengths, diameters and walls must be positive."
            P = nx.kamada_kawai_layout(G); st.session_state.custom = Network("My network", np.array([(ix[str(a)], ix[str(b)]) for a, b in zip(te.From, te.To)]), te.Length_m.values.astype(float), te.Diameter_mm.values / 1e3, te.Wall_mm.values / 1e3, list(te.Installation), np.array(sorted(ix[s] for s in sl)), {k: tuple(300 * np.array(v)) for k, v in P.items()}, lab)
            st.success("Loaded. Choose “My network” in the sidebar.")
        except AssertionError as e: st.error(str(e))

elif page == "Maintenance planner":
    st.title("Maintenance planner"); st.write("The planner joins the latest leak analysis with wall-loss data, ranks every segment by risk, and assigns jobs to crews by due date.")
    z = st.session_state.get("last"); r = z["r"] if z and z["net"] == nm else None
    if r is None: st.info("No leak analysis for this network yet, so the plan uses wall condition only. Run a simulation first to include leak evidence.")
    k = st.columns(5); start = k[0].date_input("Plan start", date.today()); crews = k[1].number_input("Crews", 1, 10, 2); hrs = k[2].number_input("Hours per day", 4, 12, 8); pm = k[3].number_input("Design pressure (bar)", 5., 150., 70.); we = k[4].checkbox("Work weekends")
    k = st.columns(5); d1 = k[0].number_input("Respond to leak within (days)", 1, 30, 1); d2 = k[1].number_input("Thin wall within (days)", 1, 180, 14); d3 = k[2].number_input("Wall survey within (days)", 1, 365, 60); smys = k[3].number_input("Steel yield strength (MPa)", 200., 700., 360.); rt = k[4].checkbox("Include routine inspections", True)
    st.caption("The wall readings, corrosion rates, consequence scores and repair hours below are example values. Replace them with your own records. Response times are planning defaults, not regulatory limits.")
    A = st.data_editor(X.default_assets(net), hide_index=True, width="stretch", disabled=["Segment", "Length_m", "OD_mm", "Nominal_wall_mm"], key="as_" + nm)
    if A.isna().any().any(): st.error("Fill every cell of the asset table."); st.stop()
    P = X.prioritise(X.health(A, pm, smys), r, (d1, d2, d3)); J = P if rt else P[P.Class != "P4"]
    k = st.columns(4); k[0].metric("Confirmed or suspected leaks", int(P.Detected.sum())); k[1].metric("Walls under 5 years of life", int((P.Remaining_life_yr < 5).sum())); k[2].metric("Highest risk score", f"{P.Risk.max():.0f} / 100")
    if len(J):
        S = X.schedule(J, start, int(crews), int(hrs), we); k[3].metric("Jobs that miss their due date", int((~S.On_time).sum()))
        a, b = st.columns(2)
        with a:
            f = go.Figure(); col = {"P1": CRIT, "P2": ORANGE, "P3": BLUE, "P4": "#9c9c9c"}
            for c in "P1 P2 P3 P4".split():
                q = P[P.Class == c]
                if len(q): f.add_trace(go.Scatter(x=q.Consequence_1to5, y=q.Likelihood, mode="markers", name=c, marker=dict(size=13, color=col[c], line=dict(color="#fff", width=2)), text=q.Segment + "<br>" + q.Action, hovertemplate="%{text}<br>Consequence %{x}, likelihood %{y:.2f}<extra></extra>"))
            fig_base(f, 400, title="Risk matrix"); f.update_xaxes(title="Consequence score", range=[.5, 5.5], dtick=1); f.update_yaxes(title="Likelihood index", range=[-.05, 1.08]); st.plotly_chart(f, width="stretch", key="risk")
        with b:
            q = P.sort_values("Remaining_life_yr"); f = go.Figure(go.Bar(x=q.Segment, y=q.Remaining_life_yr, marker_color=[CRIT if v < 1 else ORANGE if v < 5 else "#9dc8f7" for v in q.Remaining_life_yr], hovertemplate="%{x}: %{y:.1f} years<extra></extra>"))
            f.add_hline(y=5, line_dash="dash", line_color=INK, annotation_text="survey limit, 5 years"); fig_base(f, 400, title="Remaining wall life"); f.update_xaxes(type="category", tickangle=-60); f.update_yaxes(title="Years"); st.plotly_chart(f, width="stretch", key="life")
        g = st.selectbox("Wall-loss forecast for segment", P.sort_values("Remaining_life_yr").Segment); w = P[P.Segment == g].iloc[0]; yr = np.linspace(0, 30, 61)
        f = go.Figure(); f.add_trace(go.Scatter(x=yr, y=(w.Measured_wall_mm - w.Corrosion_mm_per_yr * yr).clip(0), name="Forecast wall", line=dict(color=BLUE, width=2)))
        for m_, d_ in ((.7, "Rate −30%"), (1.3, "Rate +30%")): f.add_trace(go.Scatter(x=yr, y=(w.Measured_wall_mm - m_ * w.Corrosion_mm_per_yr * yr).clip(0), name=d_, line=dict(color="#9dc8f7", width=1.5, dash="dot")))
        f.add_hline(y=w.Min_wall_mm, line_dash="dash", line_color=CRIT, annotation_text=f"minimum wall {w.Min_wall_mm:.2f} mm", annotation_position="bottom left"); fig_base(f, 330, title=f"Segment {g}: wall reaches the minimum in {w.Remaining_life_yr:.1f} years"); f.update_xaxes(title="Years from now"); f.update_yaxes(title="Wall (mm)"); st.plotly_chart(f, width="stretch", key="fc")
        f = go.Figure()
        for c in "P1 P2 P3 P4".split():
            q = S[S.Class == c]
            if len(q): f.add_trace(go.Bar(base=q.Start, x=(q.Finish - q.Start).dt.total_seconds() * 1e3, y=q.Segment, orientation="h", name=c, marker=dict(color=col[c], line=dict(color="#fff", width=2)), text=q.Crew, textposition="inside", customdata=np.stack([q.Action, q.Finish.dt.strftime("%d %b %H:%M"), q.Due.dt.strftime("%d %b")], -1), hovertemplate="<b>%{y}</b> %{customdata[0]}<br>Finish %{customdata[1]}, due %{customdata[2]}<extra></extra>"))
        fig_base(f, 120 + 26 * len(S), title="Work schedule", barmode="overlay"); f.update_xaxes(type="date"); f.update_yaxes(type="category", categoryorder="array", categoryarray=list(S.Segment)[::-1]); st.plotly_chart(f, width="stretch", key="gantt")
        V = S.assign(Start=S.Start.dt.strftime("%Y-%m-%d %H:%M"), Finish=S.Finish.dt.strftime("%Y-%m-%d %H:%M"), Due=(S.Due - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"), On_time=S.On_time.map({True: "Yes", False: "No"})); st.dataframe(V, hide_index=True, width="stretch")
        st.download_button("Download work plan (CSV)", V.to_csv(index=False), "work_plan.csv", "text/csv")
    else: k[3].metric("Jobs that miss their due date", 0); st.success("No jobs are due.")
    with st.expander("How priorities are set"):
        st.markdown("""1. **Minimum wall** comes from Barlow's formula with the yield strength you enter and a design factor of 0.5.
2. **Remaining life** is the spare wall divided by the corrosion rate.
3. **Likelihood index** joins the leak probability of detected segments with a wall-condition index. It is a screening index, not a calibrated failure probability.
4. **Risk** is likelihood × consequence, on a scale of 0 to 100.
5. **P1** covers detected leaks, **P2** walls with under 1 year of life, **P3** walls with under 5 years, **P4** routine work.
6. **Schedule**: earliest due date first, risk as the tie-break, next free crew. P1 jobs may run at weekends.""")

else:
    R = results(); st.title("Model performance"); st.write("Measured on simulated test data that played no part in training or threshold choice. Full analysis is in Chapter 4.")
    D = pd.DataFrame(R["table"]); st.dataframe(D, hide_index=True, width="stretch")
    f = go.Figure()
    for m_, c in zip(R["models"], (BLUE, ORANGE, "#00b894", "#9c9c9c", "#f2a600")):
        q = D[D.Model == m_]; f.add_trace(go.Bar(x=q["Test set"], y=q.F1, name=m_, marker=dict(color=c, line=dict(color="#fff", width=2))))
    fig_base(f, 420, title="Leak-level F1 by test set", barmode="group"); f.update_yaxes(range=[0, 1], title="F1"); st.plotly_chart(f, width="stretch", key="perf")
    st.subheader("Known limits")
    for t in R["limits"]: st.markdown("- " + t)
