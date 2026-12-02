"""VoiceIQ: Voice of Customer Intelligence platform (Streamlit)."""
import datetime as dt
import json
import pathlib
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import samples as SMP
import voc as V

st.set_page_config(page_title="VoiceIQ · Customer Intelligence", page_icon="🎙️", layout="wide", initial_sidebar_state="collapsed")
LOG = pathlib.Path("data/action_log.json")
ACC, GREEN, RED, GREY, NONE = "#7c3aed", "#16a34a", "#dc2626", "#94a3b8", "— none —"
SENT_COL = {"Positive": GREEN, "Neutral": GREY, "Negative": RED}

st.markdown("""<style>
[data-testid=stSidebar],[data-testid=collapsedControl],header[data-testid=stHeader],[data-testid=stToolbar]{display:none!important}
.block-container{padding-top:1.1rem;max-width:1320px}
.st-key-navbar{background:#fff;border:1px solid #e3dff3;border-radius:18px;padding:10px 18px;box-shadow:0 6px 24px rgba(60,30,120,.08);margin-bottom:10px}
.topbar{display:flex;align-items:center;gap:12px}
.logo{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,#7c3aed,#ec4899);color:#fff;display:grid;place-items:center;font-size:20px;flex:none}
.brand{font-weight:800;font-size:22px;letter-spacing:-.5px;line-height:1}
.brand small{display:block;font-size:10.5px;font-weight:600;color:#6b6585;letter-spacing:1px;text-transform:uppercase;margin-top:3px}
.dspill{display:inline-block;margin-left:6px;padding:3px 10px;border-radius:99px;background:#f1ebff;color:#7c3aed;font-size:12px;font-weight:600;max-width:190px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
[data-testid=stFileUploaderDropzone]{padding:6px 10px;min-height:0;border:1.5px dashed #c9b8f5;background:#faf7ff;border-radius:12px;align-items:center}
[data-testid=stFileUploaderDropzoneInstructions],[data-testid=stFileUploaderFile],[data-testid=stFileUploaderDeleteBtn]{display:none}
[data-testid=stFileUploaderDropzone] button{font-size:0;background:linear-gradient(135deg,#7c3aed,#ec4899);border:0;border-radius:10px;padding:8px 16px;width:100%}
[data-testid=stFileUploaderDropzone] button::after{content:"⬆  Upload dataset";font-size:14px;font-weight:600;color:#fff}
.hero{text-align:center;padding:44px 10px 18px}.hero h1{font-size:42px;letter-spacing:-1px;margin-bottom:6px}.hero p{color:#6b6585;max-width:700px;margin:auto}
.feat,.kpi,.card{background:#fff;border:1px solid #e3dff3;border-radius:14px;padding:16px;height:100%}
.kpi{padding:14px 16px}.kpi span{font-size:11.5px;color:#6b6585;text-transform:uppercase;letter-spacing:.6px}.kpi b{display:block;font-size:25px;letter-spacing:-.5px}
.alert{background:linear-gradient(135deg,#fff1f2,#fdf2f8);border:1px solid #fecdd3;border-left:5px solid #dc2626;border-radius:14px;padding:14px 18px;margin:10px 0}
.case{background:linear-gradient(135deg,#1b1340,#3b1a6e);color:#ede9fe;border-radius:18px;padding:22px 26px;margin:8px 0 14px}
.case h2{color:#fff;margin:0 0 4px}.case small{color:#c4b5fd}
.chip{display:inline-block;padding:3px 11px;border-radius:99px;font-size:12px;font-weight:600;background:#f1ebff;color:#7c3aed;margin:2px 4px 2px 0}
.quote{border-left:3px solid #7c3aed;background:#faf7ff;padding:9px 14px;border-radius:0 10px 10px 0;margin:8px 0;font-size:14px}
.stTabs [data-baseweb=tab-list]{gap:4px;border-bottom:1px solid #e3dff3;overflow-x:auto}
.stTabs [data-baseweb=tab]{font-weight:600;padding:10px 14px}
.pfoot{position:relative;overflow:hidden;margin-top:56px;border-radius:22px;padding:38px 40px 16px;color:#cdd5ea;background:radial-gradient(900px 300px at 85% -10%,rgba(236,72,153,.28),transparent 60%),radial-gradient(700px 300px at 0% 110%,rgba(124,58,237,.38),transparent 60%),linear-gradient(135deg,#0f0a24,#1c1342)}
.pfoot .grid{display:grid;grid-template-columns:1.6fr 1fr 1fr 1.2fr;gap:30px}
.pfoot h4{color:#fff;font-size:12px;letter-spacing:1.2px;text-transform:uppercase;margin:0 0 12px}
.pfoot .fb{display:flex;align-items:center;gap:10px;color:#fff;font-weight:800;font-size:20px}
.pfoot .fb i{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,#7c3aed,#ec4899);display:grid;place-items:center;font-style:normal;font-size:16px}
.pfoot p{font-size:13.5px;line-height:1.6;margin:12px 0 0;color:#a9a3c9}
.pfoot ul{list-style:none;margin:0;padding:0;font-size:13.5px;line-height:2.1}
.pfoot .tag{display:inline-block;margin:0 6px 8px 0;padding:4px 11px;border-radius:99px;font-size:11.5px;font-weight:600;color:#e9defd;border:1px solid rgba(255,255,255,.16);background:rgba(255,255,255,.06)}
.pfoot .bar{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-top:26px;padding-top:16px;border-top:1px solid rgba(255,255,255,.12);font-size:13px;color:#a9a3c9}
.pfoot .bar b{background:linear-gradient(90deg,#c4b5fd,#f9a8d4);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
@media(max-width:800px){.pfoot .grid{grid-template-columns:1fr 1fr}.pfoot{padding:28px 22px 14px}}
</style>""", unsafe_allow_html=True)


def footer():
    st.markdown(
        '<div class="pfoot"><div class="grid"><div><div class="fb"><i>🎙️</i>VoiceIQ</div>'
        '<p>Voice of Customer intelligence that turns reviews and feedback into detected issues, traced root causes and tracked business impact.</p></div>'
        '<div><h4>Platform</h4><ul><li>Sentiment &amp; aspect AI</li><li>Emerging issue detection</li><li>Investigation agent</li><li>Complaint routing</li></ul></div>'
        '<div><h4>Capabilities</h4><ul><li>Emotion &amp; intent</li><li>Journey analysis</li><li>Competitor benchmarking</li><li>Impact tracking</li></ul></div>'
        '<div><h4>Built with</h4><span class="tag">Python</span><span class="tag">Streamlit</span><span class="tag">Pandas</span><span class="tag">scikit-learn</span><span class="tag">Plotly</span></div></div>'
        f'<div class="bar"><span>© {dt.date.today().year} VoiceIQ · Voice of Customer Intelligence Platform</span>'
        '<span>Designed and Developed by <b>Mohamed Riyaz S</b></span></div></div>', unsafe_allow_html=True)


def kpi(l, v):
    return f'<div class="kpi"><span>{l}</span><b>{v}</b></div>'


def fig_fmt(f, h=330):
    f.update_layout(height=h, margin=dict(t=48, b=10, l=10, r=10), legend=dict(orientation="h", y=-.2))
    return f


def load_log():
    try:
        return json.loads(LOG.read_text())
    except Exception:
        return []


def save_log(rows):
    try:
        LOG.parent.mkdir(exist_ok=True)
        LOG.write_text(json.dumps(rows, indent=2, default=str))
    except Exception:
        pass


@st.cache_data(show_spinner="Analysing customer feedback…")
def run(df, mitems):
    return V.enrich(df, dict(mitems))


# ============================================================== premium navbar
ss = st.session_state
with st.container(key="navbar"):
    c1, c2, c3, c4 = st.columns([2.6, 1.7, 1.1, 1.7], vertical_alignment="center")
    brand = c1.empty()
    up = c2.file_uploader("Upload dataset", label_visibility="collapsed", type=["csv", "tsv", "txt", "json", "xlsx", "xls", "xlsm", "ods", "parquet"])
    if c3.button("Load sample", use_container_width=True):
        ss.raw, ss.name = SMP.sample_reviews(), "sample_reviews.csv"
    if up is not None and ss.get("sig") != (up.name, up.size):
        try:
            ss.raw, ss.name, ss.sig = V.load_file(up), up.name, (up.name, up.size)
        except Exception as e:
            st.error(f"Could not read that file: {e}")
    raw = ss.get("raw")
    brands = []
    if raw is not None:
        bc = ss.get("map_brand") if ss.get("mapsig") == ss.name else V.detect(raw)["brand"]
        if bc in raw.columns and raw[bc].nunique() > 1:
            brands = list(raw[bc].astype(str).value_counts().index)
        if brands:
            if ss.get("own") not in brands:
                ss.own = brands[0]
            c4.selectbox("Our brand", brands, key="own")
        else:
            c4.caption("Single-brand dataset")
    else:
        c4.caption("Our brand appears after upload")
pill = f'<span class="dspill">📄 {ss.name}</span>' if raw is not None else ""
brand.markdown(f'<div class="topbar"><div class="logo">🎙️</div><div class="brand">VoiceIQ<small>Customer Intelligence</small></div>{pill}</div>', unsafe_allow_html=True)

TABS = ["Overview", "Aspects & Emotions", "Topics & Trends", "Journey & Benchmark", "Investigation Agent", "Complaint Routing", "Customer Agent", "Action Tracker"]
if raw is None:
    tb = st.tabs(TABS)
    with tb[0]:
        st.markdown('<div class="hero"><h1>Hear every customer. Fix what matters first.</h1><p>Upload reviews, survey comments or support tickets in any format '
                    '(CSV, Excel, JSON, TSV, Parquet) using the navbar above. VoiceIQ detects sentiment, aspects, emotions and intent, spots emerging complaints and '
                    'investigates their root cause.</p></div>', unsafe_allow_html=True)
        for col, (t, d) in zip(st.columns(4), [("Aspect-based sentiment", "What customers feel about price, quality, delivery, support and more."),
                                               ("Emerging issue radar", "Statistical detection of complaints that are growing fast."),
                                               ("AI investigation agent", "Traces causes, affected products and builds the action plan."),
                                               ("Impact tracking", "Measure whether each fix reduced complaints.")]):
            col.markdown(f'<div class="feat"><b>{t}</b><br><span style="color:#6b6585">{d}</span></div>', unsafe_allow_html=True)
    for t in tb[1:]:
        t.info("Upload a dataset or click **Load sample** in the navbar to unlock this section.")
    footer()
    st.stop()

# ============================================================== mapping, filters, analysis
det = V.detect(raw)
if ss.get("mapsig") != ss.name:
    for k, v in det.items():
        ss[f"map_{k}"] = v if v in raw.columns else NONE
    ss.mapsig = ss.name
with st.expander("⚙️ Data mapping & filters", expanded=False):
    cols = [NONE] + list(raw.columns)
    mc = st.columns(7)
    for col, (k, lab) in zip(mc, [("text", "Review text"), ("date", "Date"), ("rating", "Rating"), ("product", "Product"), ("brand", "Brand"), ("channel", "Channel"), ("region", "Region")]):
        col.selectbox(lab, cols, key=f"map_{k}")
mapping = {k: (ss[f"map_{k}"] if ss[f"map_{k}"] != NONE else None) for k in det}
if not mapping["text"]:
    st.error("Select the column that contains the review or feedback text.")
    footer()
    st.stop()
rev_all, asp_all = run(raw, tuple(sorted(mapping.items())))
with st.expander("🔎 Filters"):
    fc = st.columns(3)
    mask = pd.Series(True, index=rev_all.index)
    if rev_all.Date.notna().any():
        lo, hi = rev_all.Date.min().date(), rev_all.Date.max().date()
        dr = fc[0].date_input("Date range", (lo, hi), min_value=lo, max_value=hi, key=f"dr_{ss.name}")
        if len(dr) == 2:
            mask &= rev_all.Date.between(pd.Timestamp(dr[0]), pd.Timestamp(dr[1]) + pd.Timedelta(days=1))
    for col, dim in zip(fc[1:], ["Channel", "Product"]):
        opts = sorted(rev_all[dim].unique())
        sel = col.multiselect(dim, opts, default=opts, key=f"f_{dim}_{ss.name}")
        mask &= rev_all[dim].isin(sel)
rev_f = rev_all[mask]
if len(rev_f) < 20:
    st.warning("Too few reviews after filtering. Widen the filters.")
    footer()
    st.stop()
asp_f = asp_all[asp_all.idx.isin(rev_f.index)]
own = ss.get("own") if brands else rev_f.Brand.iat[0]
rev = rev_f[rev_f.Brand == own] if brands else rev_f
asp = asp_f[asp_f.idx.isin(rev.index)]
if len(rev) < 20:
    st.warning("Too few reviews for the selected brand.")
    footer()
    st.stop()
em = V.emerging(rev, asp)
hot = em[em.Status.str.contains("Emerging")] if len(em) else em

tabs = st.tabs(TABS)

# ------------------------------------------------------------- Overview
with tabs[0]:
    pos, neg = (rev.Label == "Positive").mean() * 100, (rev.Label == "Negative").mean() * 100
    cards = [("Reviews", f"{len(rev):,}"), ("Avg rating", f"{rev.Rating.mean():.2f}" if rev.Rating.notna().any() else "–"), ("Sentiment index", f"{pos - neg:+.1f}"),
             ("Negative", f"{neg:.1f}%"), ("Churn-risk reviews", f"{(rev.Intent == 'Churn Risk').sum():,}"), ("Emerging issues", f"{len(hot)}")]
    for col, (l, v) in zip(st.columns(6), cards):
        col.markdown(kpi(l, v), unsafe_allow_html=True)
    if len(hot):
        t = hot.iloc[0]
        st.markdown(f'<div class="alert"><b>🚨 Emerging complaint detected: {t.Aspect}</b><br>Negative mentions rose to {t.Recent_per_100}/100 reviews from {t.Baseline_per_100}/100 '
                    f'({t.Change}×, z={t.Z}). Open the <b>Investigation Agent</b> tab to trace the cause and get an action plan.</div>', unsafe_allow_html=True)
    a, b = st.columns([1.6, 1])
    d = rev.dropna(subset=["Date"])
    if len(d):
        g = d.groupby(pd.Grouper(key="Date", freq="MS"))
        idx = g.Label.apply(lambda x: ((x == "Positive").mean() - (x == "Negative").mean()) * 100)
        f = go.Figure([go.Bar(x=idx.index, y=g.size(), name="Reviews", marker_color="#e4d9fb", yaxis="y2"), go.Scatter(x=idx.index, y=idx, name="Sentiment index", line=dict(color=ACC, width=3))])
        f.update_layout(title="Sentiment index and review volume", yaxis2=dict(overlaying="y", side="right", showgrid=False))
        a.plotly_chart(fig_fmt(f), use_container_width=True)
    f = px.pie(rev, names="Label", hole=.55, color="Label", color_discrete_map=SENT_COL, title="Sentiment mix")
    b.plotly_chart(fig_fmt(f), use_container_width=True)
    a, b = st.columns(2)
    ch = rev.groupby(["Channel", "Label"]).size().reset_index(name="n")
    a.plotly_chart(fig_fmt(px.bar(ch, x="Channel", y="n", color="Label", barmode="stack", color_discrete_map=SENT_COL, title="Feedback by channel")), use_container_width=True)
    with b.container(border=True):
        st.markdown("**Executive insights**")
        if len(asp):
            ag = asp.groupby("Aspect").Sentiment.mean().sort_values()
            st.markdown(f"- Strongest aspect: **{ag.index[-1]}** ({ag.iat[-1]:+.2f}). Weakest: **{ag.index[0]}** ({ag.iat[0]:+.2f}).")
        ne = rev[rev.Label == "Negative"].Emotion.value_counts()
        if len(ne):
            st.markdown(f"- Dominant emotion in negative feedback: **{ne.index[0]}** ({ne.iat[0] / ne.sum() * 100:.0f}%).")
        pr = rev.groupby("Product").agg(n=("Text", "size"), s=("Sentiment", "mean")).query("n>=5").sort_values("s")
        if len(pr):
            st.markdown(f"- Lowest-sentiment product: **{pr.index[0]}** ({pr.s.iat[0]:+.2f}, {int(pr.n.iat[0])} reviews).")
        p1 = (rev.Priority == "P1 Critical").sum()
        st.markdown(f"- **{p1}** critical (P1) complaints need immediate routing.")
        if brands and len(rev_f.Brand.unique()) > 1:
            bm = V.benchmark(rev_f, asp_f)
            st.markdown(f"- Benchmark rank: **#{list(bm.index).index(own) + 1} of {len(bm)}** brands by sentiment index.")
    c = st.columns([1, 1, 3])
    c[0].download_button("⬇ Enriched data (CSV)", rev_f.drop(columns=["Aspects"]).to_csv(index=False), "voiceiq_enriched.csv", "text/csv")
    with st.expander("Preview enriched data"):
        st.dataframe(rev.drop(columns=["Primary"]).head(300), use_container_width=True)

# ------------------------------------------------------------- Aspects & emotions
with tabs[1]:
    a, b = st.columns(2)
    if len(asp):
        ag = asp.groupby("Aspect").agg(Sentiment=("Sentiment", "mean"), Mentions=("idx", "size")).reset_index().sort_values("Sentiment")
        f = px.bar(ag, x="Sentiment", y="Aspect", orientation="h", color="Sentiment", color_continuous_scale=["#dc2626", "#e2e8f0", "#16a34a"], range_color=[-.8, .8], hover_data=["Mentions"], title="Aspect-based sentiment")
        a.plotly_chart(fig_fmt(f).update_coloraxes(showscale=False), use_container_width=True)
        hm = asp.pivot_table(index="Aspect", columns="Product", values="Sentiment", aggfunc="mean")
        f = px.imshow(hm, color_continuous_scale="RdYlGn", zmin=-.8, zmax=.8, text_auto=".2f", aspect="auto", title="Aspect × product sentiment")
        b.plotly_chart(fig_fmt(f), use_container_width=True)
    a, b, c = st.columns(3)
    e = rev.Emotion.value_counts().reset_index()
    a.plotly_chart(fig_fmt(px.bar(e, x="count", y="Emotion", orientation="h", title="Emotions", color_discrete_sequence=[ACC]), 300), use_container_width=True)
    i = rev.Intent.value_counts().reset_index()
    b.plotly_chart(fig_fmt(px.bar(i, x="count", y="Intent", orientation="h", title="Customer intent", color_discrete_sequence=["#ec4899"]), 300), use_container_width=True)
    ep = rev.groupby(["Product", "Emotion"]).size().reset_index(name="n")
    c.plotly_chart(fig_fmt(px.bar(ep, x="Product", y="n", color="Emotion", barmode="relative", title="Emotion by product"), 300), use_container_width=True)
    if len(asp):
        st.markdown("**Verbatims**")
        v = st.columns(3)
        sa = v[0].selectbox("Aspect", sorted(asp.Aspect.unique()))
        sl = v[1].selectbox("Tone", ["Negative", "Positive"])
        q = asp[(asp.Aspect == sa) & ((asp.Sentiment < -.15) if sl == "Negative" else (asp.Sentiment > .15))].sort_values("Sentiment", ascending=sl == "Negative").head(6)
        for s in q.Sentence:
            st.markdown(f'<div class="quote">“{s}”</div>', unsafe_allow_html=True)

# ------------------------------------------------------------- Topics & trends
with tabs[2]:
    st.markdown("#### Emerging complaint radar")
    st.caption("Compares the most recent window with the earlier baseline using a two-proportion z-test on negative aspect mentions.")
    if len(em):
        st.dataframe(em.rename(columns={"Recent_per_100": "Recent / 100 reviews", "Baseline_per_100": "Baseline / 100", "Recent_neg": "Recent negative mentions"}), use_container_width=True, hide_index=True)
        sel = st.selectbox("Trend for aspect", list(em.Aspect), key="trend_asp")
        w = V.weekly(rev, asp, sel)
        f = px.area(w, title=f"Weekly negative mentions of {sel} per 100 reviews", color_discrete_sequence=[RED])
        st.plotly_chart(fig_fmt(f).update_layout(showlegend=False, yaxis_title=None, xaxis_title=None), use_container_width=True)
    else:
        st.info("A date column is required for emerging-issue detection. Map one in Data mapping.")
    st.markdown("#### Discovered topics in negative feedback")
    tp = V.topics(rev)
    if len(tp):
        st.dataframe(tp.rename(columns={"Share": "Share %", "AvgSentiment": "Avg sentiment", "Top_product": "Top product"}), use_container_width=True, hide_index=True)
    else:
        st.info("Not enough text to discover topics.")

# ------------------------------------------------------------- Journey & benchmark
with tabs[3]:
    j = V.journey(rev, asp)
    a, b = st.columns(2)
    if len(j):
        f = px.bar(j.reset_index(), x="Stage", y="Sentiment", color="Sentiment", color_continuous_scale=["#dc2626", "#e2e8f0", "#16a34a"], range_color=[-.6, .6], hover_data=["Mentions", "NegShare"], title="Customer journey sentiment by stage")
        a.plotly_chart(fig_fmt(f).update_coloraxes(showscale=False), use_container_width=True)
        f = px.line(j.reset_index(), x="Stage", y="NegShare", markers=True, title="Share of negative mentions by stage", color_discrete_sequence=[RED])
        b.plotly_chart(fig_fmt(f), use_container_width=True)
        worst = j.Sentiment.idxmin()
        st.markdown(f'<div class="card">Biggest friction point: <b>{worst[2:]}</b> with sentiment {j.Sentiment.min():+.2f} across {int(j.loc[worst, "Mentions"])} mentions.</div>', unsafe_allow_html=True)
    st.markdown("#### Competitor sentiment benchmarking")
    if brands and rev_f.Brand.nunique() > 1:
        bm = V.benchmark(rev_f, asp_f)
        a, b = st.columns([1, 1.4])
        a.dataframe(bm.rename(columns={"Pos": "Positive %", "Neg": "Negative %", "Sentiment_Index": "Sentiment index"}), use_container_width=True)
        hm = asp_f.pivot_table(index="Aspect", columns="Brand", values="Sentiment", aggfunc="mean")
        b.plotly_chart(fig_fmt(px.imshow(hm, color_continuous_scale="RdYlGn", zmin=-.8, zmax=.8, text_auto=".2f", aspect="auto", title="Aspect sentiment by brand"), 360), use_container_width=True)
        comp = hm.drop(columns=[own], errors="ignore")
        if comp.shape[1]:
            gap = (hm[own] - comp.max(axis=1)).sort_values().rename("Gap vs best competitor").round(2).reset_index()
            st.markdown("**Where you trail or lead the best competitor**")
            st.dataframe(gap, use_container_width=True, hide_index=True)
    else:
        st.info("Add a brand or competitor column (mapped in Data mapping) to unlock benchmarking.")

# ------------------------------------------------------------- Investigation agent
with tabs[4]:
    st.markdown('<div class="case"><h2>🕵️ AI Investigation Agent</h2><small>Detects an emerging complaint, traces its causes, identifies affected products and drafts a resolution plan.</small></div>', unsafe_allow_html=True)
    if em.empty:
        st.info("Needs a date column and aspect mentions to run investigations.")
    else:
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        issue = a.selectbox("Issue to investigate", list(em.Aspect), format_func=lambda x: f"{x}   {em.set_index('Aspect').Status[x]}")
        go_btn = b.button("🚀 Launch investigation", type="primary", use_container_width=True)
        if go_btn:
            with st.status("Investigation in progress…", expanded=True) as stt:
                for s in ["Scanning feedback windows and confirming the spike", "Locating the onset date from weekly trends", "Mining phrases that grew with the complaint",
                          "Mapping affected products and segments", "Scoring severity and churn exposure", "Drafting the resolution plan"]:
                    st.write("✔ " + s)
                    time.sleep(.35)
                ss.case = (issue, ss.name, own, V.investigate(rev, asp, issue))
                stt.update(label="Investigation complete", state="complete", expanded=False)
        cs = ss.get("case")
        if cs and cs[1] == ss.name and cs[2] == own and cs[3]:
            asp_n, _, _, c = cs
            row = em.set_index("Aspect").loc[asp_n] if asp_n in set(em.Aspect) else None
            st.markdown(f'<div class="case"><h2>Case file: {asp_n} complaints</h2><small>Onset ≈ {c["onset"]:%d %b %Y} · window to {c["end"]:%d %b %Y}'
                        + (f' · {row.Status}' if row is not None else '') + '</small></div>', unsafe_allow_html=True)
            mult = c["recent_rate"] / c["base_rate"] if c["base_rate"] else float("inf")
            k = [("Complaint rate", f"{c['recent_rate']:.1f}/100"), ("Baseline", f"{c['base_rate']:.1f}/100"), ("Increase", f"{mult:.1f}×" if np.isfinite(mult) else "new"),
                 ("Affected customers", c["recent_neg"]), ("Churn-risk", c["churn"]), ("Rating change", f"{c['rating_drop']:+.2f}" if pd.notna(c["rating_drop"]) else "–")]
            for col, (l, v) in zip(st.columns(6), k):
                col.markdown(kpi(l, v), unsafe_allow_html=True)
            a, b = st.columns(2)
            f = px.area(c["wk"], title="1 · When it started: weekly negative mentions per 100 reviews", color_discrete_sequence=[RED])
            f.add_vline(x=c["onset"], line_dash="dash", line_color=ACC, annotation_text="onset")
            a.plotly_chart(fig_fmt(f).update_layout(showlegend=False, xaxis_title=None, yaxis_title=None), use_container_width=True)
            p = c["products"].head(6)
            f = go.Figure([go.Bar(x=p.Product, y=p.Baseline_rate, name="Baseline", marker_color="#cbd5e1"), go.Bar(x=p.Product, y=p.Recent_rate, name="Recent", marker_color=RED)])
            f.update_layout(barmode="group", title="2 · Who is affected: complaint rate by product")
            b.plotly_chart(fig_fmt(f), use_container_width=True)
            a, b = st.columns(2)
            with a.container(border=True):
                st.markdown("**3 · Why: phrases that surged with the complaint**")
                if c["cause"]:
                    st.dataframe(pd.DataFrame([(t, n, round(l, 1)) for t, n, l in c["cause"]], columns=["Phrase", "Mentions", "Lift vs baseline"]), hide_index=True, use_container_width=True)
                if c["trigger"]:
                    st.success("Suspected trigger: " + ", ".join(f"**{t}** ({n} mentions)" for t, n in c["trigger"][:3]))
                else:
                    st.caption("No release or batch trigger stood out in the text.")
            with b.container(border=True):
                st.markdown("**4 · Segments**")
                for dim, s in c["seg"].items():
                    st.markdown(f"**{dim}:** " + ", ".join(f"{k} ({v:.0f}%)" for k, v in s.items()))
                st.markdown("**Emotions:** " + ", ".join(f"{k} ({v})" for k, v in c["emotions"].head(4).items()))
                st.markdown("**Intent:** " + ", ".join(f"{k} ({v})" for k, v in c["intents"].head(4).items()))
            st.markdown("**5 · Customer evidence**")
            for r in c["quotes"].itertuples():
                st.markdown(f'<div class="quote">“{r.Text}”<br><small>{r.Product} · {r.Date:%d %b %Y}' + (f' · {r.Rating:.0f}★' if pd.notna(r.Rating) else '') + '</small></div>', unsafe_allow_html=True)
            st.markdown("**6 · Resolution plan**")
            st.dataframe(c["actions"], use_container_width=True, hide_index=True)
            proj = c["recent_rate"] * (1 - c["exp_red"] / 100)
            st.markdown(f'<div class="card">Executing the top actions is projected to cut the complaint rate from <b>{c["recent_rate"]:.1f}</b> to about <b>{proj:.1f}</b> per 100 reviews '
                        f'(≈ <b>{c["exp_red"]}%</b> reduction). These are model-based estimates; track the real outcome in the Action Tracker.</div>', unsafe_allow_html=True)
            if st.button("➕ Commit plan to Action Tracker"):
                lg = load_log()
                for r in c["actions"].itertuples():
                    lg.append(dict(Date=str(dt.date.today()), Issue=asp_n, Action=r.Action, Owner=r.Owner, Priority=r.Priority, Timeframe=r.Timeframe, Status="To do",
                                   Baseline=round(c["recent_rate"], 1), Target=round(proj, 1), Current=round(c["recent_rate"], 1), Brand=own))
                save_log(lg)
                st.success(f"{len(c['actions'])} actions added. Open the Action Tracker tab.")

# ------------------------------------------------------------- Complaint routing
with tabs[5]:
    n = rev[rev.Priority != ""]
    k = st.columns(4)
    for col, (l, v) in zip(k, [("Open complaints", f"{len(n):,}"), ("P1 critical", f"{(n.Priority == 'P1 Critical').sum()}"), ("P2 high", f"{(n.Priority == 'P2 High').sum()}"), ("Teams involved", n.Team.nunique())]):
        col.markdown(kpi(l, v), unsafe_allow_html=True)
    a, b = st.columns(2)
    g = n.groupby(["Team", "Priority"]).size().reset_index(name="n")
    a.plotly_chart(fig_fmt(px.bar(g, x="n", y="Team", color="Priority", orientation="h", title="Workload by team", color_discrete_map={"P1 Critical": RED, "P2 High": "#f59e0b", "P3 Normal": GREY})), use_container_width=True)
    g = n.groupby("Category").size().reset_index(name="n").sort_values("n")
    b.plotly_chart(fig_fmt(px.bar(g, x="n", y="Category", orientation="h", title="Complaint categories", color_discrete_sequence=[ACC])), use_container_width=True)
    f = st.columns(3)
    tm = f[0].multiselect("Team", sorted(n.Team.unique()))
    pr = f[1].multiselect("Priority", sorted(n.Priority.unique()))
    t = n[(n.Team.isin(tm) if tm else True) & (n.Priority.isin(pr) if pr else True)].sort_values("Severity", ascending=False)
    show = t[["Date", "Product", "Priority", "Category", "Team", "Emotion", "Intent", "Severity", "Text"]]
    st.dataframe(show.head(500), use_container_width=True, hide_index=True)
    st.download_button("⬇ Export routed tickets (CSV)", show.to_csv(index=False), "voiceiq_routed_tickets.csv", "text/csv")

# ------------------------------------------------------------- Customer agent
with tabs[6]:
    st.subheader("Conversational customer intelligence")
    st.caption("Ask about emerging issues, root causes, competitors, churn risk, emotions, routing, journey, a product or an aspect.")
    ss.setdefault("msgs", [])
    chips = ["What complaints are emerging?", "Why are complaints rising?", "How do we compare with competitors?", "Which customers may churn?", "Which product is worst?", "Recommend actions"]
    picked = None
    for col, ch in zip(st.columns(len(chips)), chips):
        if col.button(ch, use_container_width=True):
            picked = ch
    prompt = st.chat_input("Ask about your customers…") or picked
    if prompt:
        ss.msgs.append({"role": "user", "content": prompt})
        ss.msgs.append({"role": "assistant", "content": V.agent(prompt, dict(rev=rev, asp=asp, em=em, own=own))})
    if not ss.msgs:
        st.chat_message("assistant").markdown(f"Hi! I analysed **{len(rev):,}** reviews for **{own}**. What would you like to know?")
    for m in ss.msgs:
        st.chat_message(m["role"]).markdown(m["content"])

# ------------------------------------------------------------- Action tracker
with tabs[7]:
    st.subheader("Business actions & impact tracking")
    st.caption("Complaint rate is negative mentions per 100 reviews. Refresh pulls the latest rate from your data to show whether actions worked.")
    lg = pd.DataFrame(load_log())
    if lg.empty:
        st.info("No actions yet. Commit a plan from the Investigation Agent.")
    else:
        if st.button("🔄 Refresh current rates from data"):
            cur = em.set_index("Aspect").Recent_per_100.to_dict() if len(em) else {}
            lg["Current"] = [cur.get(i, c) for i, c in zip(lg.Issue, lg.Current)]
            save_log(lg.to_dict("records"))
        lg["Impact %"] = ((lg.Baseline - lg.Current) / lg.Baseline.replace(0, np.nan) * 100).round(1)
        ed = st.data_editor(lg, use_container_width=True, hide_index=True, disabled=["Date", "Issue", "Action", "Owner", "Priority", "Timeframe", "Baseline", "Target", "Brand", "Impact %"],
                            column_config={"Status": st.column_config.SelectboxColumn(options=["To do", "In progress", "Done"])})
        if st.button("Save changes"):
            save_log(ed.drop(columns=["Impact %"]).to_dict("records"))
            st.success("Saved.")
        done = ed[ed.Status == "Done"]
        st.markdown(f'<div class="card"><b>{len(done)}</b> of <b>{len(ed)}</b> actions completed · average complaint reduction so far: <b>{ed["Impact %"].mean():.1f}%</b></div>', unsafe_allow_html=True)

footer()
