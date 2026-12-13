"""NIDS alert console.

    streamlit run app/dashboard.py        (or: python demo.py)

Three tabs:
  * Live alert feed  - flows stream in and get scored automatically, from a
                       replay of the held-out test set, the bundled sample
                       PCAP, an uploaded CSV/PCAP, or the alerts file written
                       by `src/detect.py watch` / `src/detect.py live`
  * Flow inspector   - step through single test flows by index
  * How it works     - the pipeline, model results and caveats
"""
import sys
import os

# adds the src folder to python's search path so we can import from it even
# though this file lives inside the app folder, one level away from src
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

import altair as alt
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# reuses the same shape-normalizing helper defined in explain.py instead of
# duplicating that logic here, works because src/ was added to the path above
from explain import select_class_shap
from detect import DEFAULT_ALERTS, Detector, find_default_model, pcap_to_flows, test_split_for
from severity import SEVERITY_COLORS, SEVERITY_RANK, normalize_label, severity_for

SAMPLE_PCAP = os.path.join(ROOT, "samples", "demo_traffic.pcap")

SOURCE_REPLAY_TEST = "Replay CIC-IDS-2017 test traffic"
SOURCE_REPLAY_PCAP = "Replay sample PCAP"
SOURCE_ALERTS_FILE = "Live: detector output"
SOURCE_UPLOAD = "Upload CSV or PCAP"


@st.cache_resource
def load_detector(model_path: str):
    # loaded once per model path and reused across reruns. the shap explainer
    # is built here too, building it on every click would be slow
    det = Detector(model_path)
    explainer = shap.TreeExplainer(det.model)
    return det, explainer


@st.cache_resource
def load_test_split(test_path: str):
    return joblib.load(test_path)


@st.cache_data(show_spinner="Scoring replay traffic...")
def scored_test_replay(model_path: str, test_path: str, n_flows: int, attack_share: float,
                       seed: int = 7) -> pd.DataFrame:
    """A shuffled slice of the held-out test split, with attacks over-sampled
    a little so the feed is interesting to watch, already scored."""
    det, _ = load_detector(model_path)
    test = load_test_split(test_path)
    X, y = test["X_test"], test["y_test"]
    labels = np.array(det.classes)[y]
    rng = np.random.default_rng(seed)
    attack_idx = np.flatnonzero(labels != "BENIGN")
    benign_idx = np.flatnonzero(labels == "BENIGN")
    n_attack = min(len(attack_idx), int(n_flows * attack_share))
    # take attacks across every class, so rare ones like Heartbleed show up too
    picked = []
    classes = [c for c in np.unique(labels[attack_idx])]
    per_class = max(1, n_attack // max(1, len(classes)))
    for c in classes:
        idx = attack_idx[labels[attack_idx] == c]
        picked.extend(rng.choice(idx, min(len(idx), per_class), replace=False))
    n_benign = min(len(benign_idx), n_flows - len(picked))
    picked.extend(rng.choice(benign_idx, n_benign, replace=False))
    picked = rng.permutation(np.array(picked, dtype=int))
    flows = pd.DataFrame(X[picked], columns=det.feature_cols)
    flows["Label"] = labels[picked]
    results, _ = det.score(flows, source="CIC-IDS-2017 test split")
    return results


@st.cache_data(show_spinner="Extracting flows from the capture...")
def scored_pcap(model_path: str, pcap_path: str, _mtime: float) -> tuple[pd.DataFrame, dict]:
    det, _ = load_detector(model_path)
    results, stats = det.score(pcap_to_flows(pcap_path), source=os.path.basename(pcap_path))
    return results, stats


def read_alerts_file(path: str) -> pd.DataFrame:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def inject_css():
    # one block of custom css that turns the default streamlit theme into a
    # dark, monospace-leaning "SOC console" look. everything here is scoped to
    # streamlit's existing class names so no javascript is needed.
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: #0A0E12;
        }

        /* hides streamlit's own dev toolbar (Deploy button, hamburger menu,
           footer) so the page reads as a finished product, not a work-in-
           progress app still open in dev mode */
        #MainMenu, header[data-testid="stHeader"], footer {
            visibility: hidden;
            height: 0;
        }

        .block-container {
            padding-top: 2.5rem;
            max-width: 1200px;
        }

        section[data-testid="stSidebar"] {
            background: #0D1218;
            border-right: 1px solid #1C242D;
        }

        .sidebar-heading {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 700;
            color: #5B9DD9;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.9rem;
        }

        section[data-testid="stSidebar"] .stTextInput label,
        section[data-testid="stSidebar"] .stNumberInput label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: #8B95A1;
            letter-spacing: 0.02em;
        }

        section[data-testid="stSidebar"] input {
            font-family: 'JetBrains Mono', monospace;
            background: #12181F !important;
            color: #E6EAEF !important;
            border: 1px solid #1C242D !important;
            border-radius: 5px !important;
            box-shadow: none !important;
        }

        /* streamlit's default focus/active state paints inputs red, which
           reads as an error state next to our own severity red. swap it to
           the console's blue accent so focus looks intentional, not broken */
        section[data-testid="stSidebar"] input:focus {
            border: 1px solid #5B9DD9 !important;
            box-shadow: 0 0 0 1px #5B9DD9 !important;
        }

        section[data-testid="stSidebar"] div[data-baseweb="input"] {
            border-color: #1C242D !important;
        }

        section[data-testid="stSidebar"] div[data-baseweb="input"]:focus-within {
            border-color: #5B9DD9 !important;
            box-shadow: 0 0 0 1px #5B9DD9 !important;
        }

        /* number input +/- stepper buttons: default to a flat panel style
           that matches the rest of the console instead of unstyled boxes */
        section[data-testid="stSidebar"] button {
            background: #12181F !important;
            border: 1px solid #1C242D !important;
            color: #8B95A1 !important;
        }

        section[data-testid="stSidebar"] button:hover {
            border-color: #5B9DD9 !important;
            color: #5B9DD9 !important;
        }

        /* the "Model & data source" expander, styled as a quiet panel rather
           than default streamlit chrome */
        section[data-testid="stSidebar"] details {
            background: #0D1218;
            border: 1px solid #1C242D;
            border-radius: 6px;
        }

        section[data-testid="stSidebar"] summary {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: #8B95A1;
        }

        section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {
            font-family: 'JetBrains Mono', monospace;
            color: #5B6572 !important;
        }

        h1 {
            font-weight: 700;
            color: #E6EAEF;
            letter-spacing: -0.01em;
            font-size: 2.1rem;
        }

        .console-caption {
            font-family: 'JetBrains Mono', monospace;
            color: #5B6572;
            font-size: 0.85rem;
            margin-top: -0.6rem;
            margin-bottom: 2rem;
        }

        /* the alert summary card: a dark panel with a colored left edge that
           carries the severity color, styled like a real SOC alert row */
        .alert-card {
            background: #12181F;
            border: 1px solid #1C242D;
            border-left: 4px solid var(--sev-color);
            border-radius: 6px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.75rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1.5rem;
        }

        .alert-stat-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            color: #8B95A1;
            text-transform: none;
            margin-bottom: 0.2rem;
        }

        .alert-stat-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.6rem;
            font-weight: 700;
            color: #E6EAEF;
        }

        .severity-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.1rem;
            font-weight: 700;
            color: var(--sev-color);
        }

        .ground-truth-note {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
            color: #8B95A1;
            background: #12181F;
            border: 1px solid #1C242D;
            border-radius: 6px;
            padding: 0.7rem 1rem;
            margin-bottom: 1.5rem;
        }

        h3 {
            color: #E6EAEF;
            font-weight: 600;
            font-size: 1.05rem;
            margin-top: 0.5rem;
            margin-bottom: 1.25rem;
        }

        .stDataFrame {
            font-family: 'JetBrains Mono', monospace;
        }

        /* adds breathing room around the matplotlib chart so it doesn't sit
           flush against the heading and table above/below it */
        div[data-testid="stImage"], div[data-testid="stPyplotGlobalUseWarning"] {
            margin-bottom: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_alert_card(pred_label, proba, severity):
    # renders the predicted/confidence/severity summary as one bordered card
    # instead of three separate st.metric boxes, so it reads as a single alert
    color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["Unknown"])
    conf_text = f"{proba:.1%}" if proba is not None else "n/a"
    st.markdown(
        f"""
        <div class="alert-card" style="--sev-color: {color};">
            <div>
                <div class="alert-stat-label">predicted</div>
                <div class="alert-stat-value">{pred_label}</div>
            </div>
            <div>
                <div class="alert-stat-label">confidence</div>
                <div class="alert-stat-value">{conf_text}</div>
            </div>
            <div>
                <div class="alert-stat-label">severity</div>
                <div class="severity-pill" style="color: {color};">{severity}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )




def inject_extra_css():
    # styles for the pieces added with the alert feed: kpi tiles, the
    # pipeline strip on the "how it works" tab, tabs and buttons
    st.markdown(
        """
        <style>
        .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.9rem; margin-bottom: 1.4rem; }
        .kpi {
            background: #12181F; border: 1px solid #1C242D; border-radius: 6px;
            padding: 0.9rem 1.1rem; border-top: 3px solid var(--kpi-color, #1C242D);
        }
        .kpi-label { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #8B95A1; }
        .kpi-value { font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; font-weight: 700; color: #E6EAEF; }
        .kpi-sub { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #5B6572; }

        .status-line {
            font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #8B95A1;
            margin: -0.4rem 0 1rem 0;
        }
        .live-dot {
            display: inline-block; width: 8px; height: 8px; border-radius: 50%;
            background: #3DD68C; margin-right: 6px; box-shadow: 0 0 8px #3DD68C;
            animation: pulse 1.4s infinite;
        }
        .paused-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
            background: #5B6572; margin-right: 6px; }
        @keyframes pulse { 0% {opacity: 1} 50% {opacity: 0.35} 100% {opacity: 1} }

        .pipeline { display: grid; grid-template-columns: repeat(6, 1fr); gap: 0.6rem; margin: 0.5rem 0 1.5rem 0; }
        .pipe-step {
            background: #12181F; border: 1px solid #1C242D; border-radius: 6px;
            padding: 0.8rem 0.9rem;
        }
        .pipe-step b { font-family: 'JetBrains Mono', monospace; color: #5B9DD9; font-size: 0.8rem; }
        .pipe-step div { color: #8B95A1; font-size: 0.8rem; margin-top: 0.3rem; line-height: 1.35; }

        button[data-baseweb="tab"] { font-family: 'JetBrains Mono', monospace; }
        div[data-testid="stMainBlockContainer"] .stButton button {
            background: #12181F; border: 1px solid #1C242D; color: #E6EAEF;
            font-family: 'JetBrains Mono', monospace;
        }
        div[data-testid="stMainBlockContainer"] .stButton button:hover { border-color: #5B9DD9; color: #5B9DD9; }
        p, li { color: #B4BCC6; }
        h5 { color: #E6EAEF; font-weight: 600; font-size: 0.95rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi(label, value, sub="", color="#1C242D"):
    return (f'<div class="kpi" style="--kpi-color:{color}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def render_kpis(view: pd.DataFrame, total: int):
    attacks = view[view["Prediction"] != "BENIGN"]
    urgent = attacks[attacks["Severity"].isin(["Critical", "High"])]
    top = attacks["Prediction"].value_counts()
    top_text = top.index[0] if len(top) else "—"
    has_truth = "True Label" in view and view["True Label"].fillna("").astype(str).str.len().gt(0).any()
    if has_truth and len(view):
        acc = (view["Prediction"] == view["True Label"].astype(str)).mean()
        fourth = kpi("model agreement", f"{acc:.1%}", "vs. ground-truth labels", "#3DD68C")
    else:
        fourth = kpi("top threat", top_text, f"{int(top.iloc[0]) if len(top) else 0} flows", "#5B9DD9")
    st.markdown(
        '<div class="kpi-row">'
        + kpi("flows analysed", f"{len(view):,}", f"of {total:,} in source" if total else "")
        + kpi("attacks detected", f"{len(attacks):,}",
              f"{len(attacks) / len(view):.1%} of traffic" if len(view) else "", "#F2994A")
        + kpi("critical / high", f"{len(urgent):,}", "need a look first", "#E5484D")
        + fourth
        + "</div>",
        unsafe_allow_html=True,
    )


def dark_chart(chart):
    return (chart.configure(background="#0A0E12")
            .configure_view(stroke=None)
            .configure_axis(labelColor="#8B95A1", titleColor="#8B95A1", gridColor="#1C242D",
                            domainColor="#1C242D", tickColor="#1C242D", labelFont="JetBrains Mono",
                            titleFont="JetBrains Mono", labelLimit=220)
            .configure_legend(labelColor="#8B95A1", titleColor="#8B95A1", labelFont="JetBrains Mono"))


def render_charts(view: pd.DataFrame):
    left, right = st.columns([3, 2])
    sev_domain = list(SEVERITY_COLORS.keys())
    sev_range = list(SEVERITY_COLORS.values())

    with left:
        st.markdown("##### Traffic over time")
        bucket = max(5, len(view) // 30)
        tl = view.assign(step=np.arange(len(view)) // bucket * bucket,
                         kind=np.where(view["Prediction"] == "BENIGN", "benign", "attack"))
        tl = tl.groupby(["step", "kind"]).size().reset_index(name="flows")
        chart = alt.Chart(tl).mark_bar(opacity=0.9).encode(
            x=alt.X("step:Q", title="flows processed", bin=alt.Bin(step=bucket)),
            y=alt.Y("sum(flows):Q", stack=True, title=f"flows per {bucket}"),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["benign", "attack"],
                                                      range=["#2A3440", "#E5484D"]), title=None,
                            legend=alt.Legend(orient="top", columnPadding=18)),
            order=alt.Order("kind:N", sort="descending"),
        ).properties(height=230)
        st.altair_chart(dark_chart(chart), width="stretch")

    with right:
        st.markdown("##### Attack mix")
        attacks = view[view["Prediction"] != "BENIGN"]
        if attacks.empty:
            st.caption("No attacks detected yet.")
        else:
            mix = attacks.groupby(["Prediction", "Severity"]).size().reset_index(name="flows")
            chart = alt.Chart(mix).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("flows:Q", title=None),
                y=alt.Y("Prediction:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=200, minExtent=170)),
                color=alt.Color("Severity:N", scale=alt.Scale(domain=sev_domain, range=sev_range),
                                legend=None),
                tooltip=["Prediction", "Severity", "flows"],
            ).properties(height=230)
            st.altair_chart(dark_chart(chart), width="stretch")


def alert_table(view: pd.DataFrame, attacks_only: bool) -> pd.DataFrame:
    cols = ["id", "Severity", "Prediction", "Confidence", "Source IP", "Destination IP",
            "Destination Port", "True Label"]
    table = view[view["Prediction"] != "BENIGN"] if attacks_only else view
    table = table.iloc[::-1]  # newest first
    table = table[[c for c in cols if c in table.columns]]
    if "True Label" in table and not table["True Label"].fillna("").astype(str).str.len().gt(0).any():
        table = table.drop(columns="True Label")
    return table.head(200)


def style_severity(table: pd.DataFrame):
    def color(v):
        return f"color: {SEVERITY_COLORS.get(v, SEVERITY_COLORS['Unknown'])}; font-weight: 700"
    return table.style.map(color, subset=["Severity"])


def render_explanation(det: Detector, explainer, features: np.ndarray, pred_label: str,
                       proba, true_label=None, top_n: int = 10):
    """Alert card + top SHAP contributions for one flow."""
    severity = severity_for(pred_label)
    render_alert_card(pred_label, proba, severity)
    if true_label and normalize_label(true_label) != pred_label:
        st.markdown(
            f'<div class="ground-truth-note">ground truth for this flow: {normalize_label(true_label)}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("Why the model flagged this flow")
    row_df = pd.DataFrame(features.reshape(1, -1), columns=det.feature_cols)
    pred_idx = det.classes.index(pred_label)
    class_shap = select_class_shap(explainer.shap_values(row_df), pred_idx)
    contrib = pd.DataFrame({
        "feature": det.feature_cols,
        "value": features,
        "shap_contribution": class_shap,
    })
    contrib["abs_impact"] = contrib["shap_contribution"].abs()
    contrib = contrib.sort_values("abs_impact", ascending=False).head(top_n)
    contrib_display = contrib.sort_values("shap_contribution", ascending=True)

    # red bars push toward the predicted class, blue bars push away from it
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("#0A0E12")
    ax.set_facecolor("#0A0E12")
    bar_colors = ["#E5484D" if v >= 0 else "#5B9DD9" for v in contrib_display["shap_contribution"]]
    ax.barh(contrib_display["feature"], contrib_display["shap_contribution"], color=bar_colors)
    ax.axvline(0, color="#3A4552", linewidth=0.8)
    ax.tick_params(colors="#8B95A1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#1C242D")
    ax.set_xlabel(f"SHAP contribution toward '{pred_label}'", color="#8B95A1", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(contrib.drop(columns="abs_impact"), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- #
# live alert feed
# --------------------------------------------------------------------------- #

def feed_source(det: Detector, model_path: str, source: str):
    """Returns (scored flows in arrival order, is_replay, note)."""
    if source == SOURCE_REPLAY_TEST:
        test_path = test_split_for(model_path)
        if not os.path.exists(test_path):
            return None, True, f"Test split not found at `{test_path}`. Run `python src/train.py` first."
        n = st.session_state.get("replay_size", 1500)
        return scored_test_replay(model_path, test_path, n, 0.3), True, \
            "Held-out CIC-IDS-2017 flows the model never trained on, replayed as live traffic."
    if source == SOURCE_REPLAY_PCAP:
        if not os.path.exists(SAMPLE_PCAP):
            return None, True, "samples/demo_traffic.pcap is missing. Run `python scripts/make_demo_pcap.py`."
        results, stats = scored_pcap(model_path, SAMPLE_PCAP, os.path.getmtime(SAMPLE_PCAP))
        cov = stats["feature_coverage"]
        return results, True, (
            f"Packets → flows with cicflowmeter → model. {stats['flows']} flows, "
            f"{cov['found']}/{cov['expected']} features matched. Synthetic capture, "
            f"so verdicts demo the pipeline, not model accuracy.")
    if source == SOURCE_ALERTS_FILE:
        path = os.path.join(ROOT, DEFAULT_ALERTS)
        df = read_alerts_file(path)
        if df.empty:
            return None, False, (
                f"Waiting for `{DEFAULT_ALERTS}`. Start the detector in a terminal:\n\n"
                "`python src/detect.py watch --dir inbox/` (drop CSV/PCAP files into inbox/)\n\n"
                "`sudo python src/detect.py live --iface <interface>` (live capture)")
        # keep the feed responsive after hours of capture
        return df.tail(20000), False, f"Tailing `{DEFAULT_ALERTS}`, written by `src/detect.py watch` / `live`."
    # upload
    up = st.session_state.get("upload_result")
    if up is None:
        return None, False, "Upload a CICFlowMeter CSV or a .pcap file in the sidebar."
    return up, False, "Uploaded file, scored in one pass."


def feed_view(det, explainer, model_path, source):
    data, is_replay, note = feed_source(det, model_path, source)
    if data is None:
        st.info(note)
        return
    data = data.reset_index(drop=True)
    data["id"] = np.arange(len(data))

    key = f"cursor::{source}::{model_path}"
    if key not in st.session_state:
        st.session_state[key] = 0 if is_replay else len(data)
    playing = st.session_state.get("playing", True)
    if is_replay:
        if playing and st.session_state[key] < len(data):
            st.session_state[key] = min(len(data), st.session_state[key] + st.session_state.get("speed", 20))
    else:
        st.session_state[key] = len(data)
    cursor = st.session_state[key]
    view = data.iloc[:cursor]

    live = is_replay and playing and cursor < len(data)
    dot = '<span class="live-dot"></span>' if (live or source == SOURCE_ALERTS_FILE) else '<span class="paused-dot"></span>'
    state = ("streaming" if live else "replay finished" if is_replay and cursor >= len(data)
             else "paused" if is_replay else "watching file" if source == SOURCE_ALERTS_FILE else "loaded")
    st.markdown(f'<div class="status-line">{dot}{state} · {note}</div>', unsafe_allow_html=True)

    render_kpis(view, len(data))
    if view.empty:
        return
    render_charts(view)

    st.markdown("##### Alerts")
    attacks_only = st.toggle("Attacks only", value=True, key="attacks_only")
    st.dataframe(
        style_severity(alert_table(view, attacks_only)),
        hide_index=True, width="stretch", height=280,
        column_config={
            "id": st.column_config.NumberColumn("flow #", width="small"),
            "Destination Port": st.column_config.NumberColumn("dst port", format="%d"),
            "Confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1,
                                                          format="percent"),
        },
    )

    attacks = view[view["Prediction"] != "BENIGN"]
    pool = attacks if len(attacks) else view
    options = ["latest"] + pool["id"].iloc[::-1].head(300).tolist()

    def fmt(o):
        if o == "latest":
            return "Follow the latest alert"
        r = data.loc[o]
        where = f" · {r['Source IP']} → {r['Destination IP']}" if "Source IP" in r and pd.notna(r.get("Source IP")) else ""
        return f"#{o} · {r['Prediction']} ({r['Severity']}){where}"

    st.markdown("##### Investigate")
    choice = st.selectbox("Alert", options, format_func=fmt, key=f"pick::{source}",
                          label_visibility="collapsed")
    row = data.loc[pool["id"].iloc[-1] if choice == "latest" else choice]
    features = row[det.feature_cols].to_numpy(dtype=float)
    true_label = row.get("True Label")
    true_label = true_label if isinstance(true_label, str) and true_label else None
    render_explanation(det, explainer, features, row["Prediction"],
                       row["Confidence"] if pd.notna(row["Confidence"]) else None, true_label)


def sidebar_feed_controls(det: Detector):
    st.sidebar.markdown('<div class="sidebar-heading">Traffic source</div>', unsafe_allow_html=True)
    source = st.sidebar.radio(
        "Source", [SOURCE_REPLAY_TEST, SOURCE_REPLAY_PCAP, SOURCE_ALERTS_FILE, SOURCE_UPLOAD],
        label_visibility="collapsed", key="source")

    if source in (SOURCE_REPLAY_TEST, SOURCE_REPLAY_PCAP):
        c1, c2 = st.sidebar.columns(2)
        playing = st.session_state.get("playing", True)
        if c1.button("⏸ Pause" if playing else "▶ Play", width="stretch"):
            st.session_state["playing"] = not playing
            st.rerun()
        if c2.button("↺ Restart", width="stretch"):
            for k in [k for k in st.session_state if str(k).startswith("cursor::")]:
                del st.session_state[k]
            st.session_state["playing"] = True
            st.rerun()
        st.sidebar.slider("Flows per second", 5, 200, 20, step=5, key="speed")
        if source == SOURCE_REPLAY_TEST:
            st.sidebar.select_slider("Replay length", [500, 1500, 5000, 20000], value=1500,
                                     key="replay_size")
    elif source == SOURCE_UPLOAD:
        up = st.sidebar.file_uploader("CSV or PCAP", type=["csv", "pcap", "pcapng"])
        if up is not None and st.session_state.get("upload_name") != up.name:
            import tempfile
            suffix = os.path.splitext(up.name)[1]
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(up.getbuffer())
            try:
                with st.spinner("Scoring upload..."):
                    if suffix.lower() == ".csv":
                        flows = pd.read_csv(tmp.name, low_memory=False, encoding="latin1")
                    else:
                        flows = pcap_to_flows(tmp.name)
                    results, stats = det.score(flows, source=up.name)
                st.session_state["upload_result"] = results
                st.session_state["upload_name"] = up.name
                cov = stats["feature_coverage"]
                st.sidebar.caption(f"{stats['flows']:,} flows scored in {stats['seconds'] * 1000:.0f} ms · "
                                   f"{cov['found']}/{cov['expected']} features matched")
            finally:
                os.unlink(tmp.name)
    return source


# --------------------------------------------------------------------------- #
# other tabs
# --------------------------------------------------------------------------- #

def inspector_tab(det: Detector, explainer, model_path: str):
    test_path = test_split_for(model_path)
    if not os.path.exists(test_path):
        st.info(f"Test split not found at `{test_path}`. Run `python src/train.py` first.")
        return
    test = load_test_split(test_path)
    X_test, y_test = test["X_test"], test["y_test"]
    idx = st.number_input("Flow index", min_value=0, max_value=len(X_test) - 1, value=0, step=1,
                          help=f"0 to {len(X_test) - 1}, one flow from the held-out test set")
    st.caption(f"{len(X_test):,} flows in this test split")
    row = X_test[idx].astype(float)
    proba = det.model.predict_proba(row.reshape(1, -1))[0] if hasattr(det.model, "predict_proba") else None
    pred_idx = int(np.argmax(proba)) if proba is not None else int(det.model.predict(row.reshape(1, -1))[0])
    render_explanation(det, explainer, row, det.classes[pred_idx],
                       proba[pred_idx] if proba is not None else None, det.classes[y_test[idx]])


def how_it_works_tab(det: Detector, model_path: str):
    st.markdown("#### Pipeline")
    steps = [
        ("capture", "live interface, PCAP file, or CICFlowMeter CSV"),
        ("flows", "packets grouped into bidirectional flows, 78 CICFlowMeter features each"),
        ("align", "columns renamed and units converted to match the training data"),
        ("classify", f"{type(det.model).__name__} trained on CIC-IDS-2017, {len(det.classes)} classes"),
        ("triage", "severity per attack type, worst first"),
        ("explain", "SHAP shows which features drove each verdict"),
    ]
    html = '<div class="pipeline">'
    for i, (title, text) in enumerate(steps):
        html += f'<div class="pipe-step"><b>{i + 1}. {title}</b><div>{text}</div></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)

    st.markdown("#### Model results on the held-out test split")
    st.markdown(
        "| Model | Target | Macro F1 | Macro ROC-AUC |\n|---|---|---|---|\n"
        "| Random Forest | Multiclass | 0.88 | 0.9999 |\n"
        "| XGBoost | Multiclass | **0.92** | 0.9999 |\n\n"
        "Accuracy is not the headline number: about 80% of flows are benign, so a model that "
        "never raises an alert would already score ~80%. Macro F1 weights every attack class equally."
    )
    st.markdown("#### Running it")
    st.code(
        "python demo.py                                   # dashboard (this page)\n"
        "python src/detect.py score --input capture.pcap  # one file -> alerts/alerts.csv\n"
        "python src/detect.py watch --dir inbox/          # score every file dropped in inbox/\n"
        "sudo python src/detect.py live --iface eth0      # live capture, needs root/admin",
        language="bash",
    )
    st.markdown("#### Known limits")
    st.markdown(
        "* Live and PCAP flows come from the Python port of CICFlowMeter. A few features are "
        "computed slightly differently from the Java tool that built the dataset, so expect lower "
        "accuracy on real traffic than on the test split.\n"
        "* The model learned from a 2017 lab network. New networks and new attack tools drift away "
        "from that, so periodic retraining matters.\n"
        "* A flow is only scored once it ends or goes idle (15 s by default in live mode)."
    )
    st.caption(f"Model: {os.path.relpath(model_path, ROOT)}")


def main():
    st.set_page_config(page_title="NIDS Alert Console", layout="wide", menu_items={})
    inject_css()
    inject_extra_css()

    st.sidebar.markdown('<div class="sidebar-heading">NIDS console</div>', unsafe_allow_html=True)
    default_model = find_default_model(ROOT) or os.path.join(ROOT, "models", "xgb_multiclass.joblib")
    with st.sidebar.expander("Model", expanded=False):
        model_path = st.text_input("Model path", default_model)
    if not os.path.exists(model_path):
        st.title("Network Intrusion Detection — Alert Console")
        st.warning(
            "No trained model found. Run `python src/train.py --model xgb` first "
            "(see README), or set the model path in the sidebar."
        )
        return
    det, explainer = load_detector(model_path)

    st.title("Network Intrusion Detection — Alert Console")
    st.markdown(
        f'<div class="console-caption">CIC-IDS-2017 · {type(det.model).__name__} · '
        f'{len(det.classes)} classes · SHAP explanations</div>',
        unsafe_allow_html=True,
    )

    source = sidebar_feed_controls(det)
    feed_tab, inspect_tab, about_tab = st.tabs(["Live alert feed", "Flow inspector", "How it works"])

    with feed_tab:
        # the feed re-runs on its own every second while a replay is streaming
        # or the detector's output file is being watched; nothing else reruns
        ticking = source == SOURCE_ALERTS_FILE or (
            source in (SOURCE_REPLAY_TEST, SOURCE_REPLAY_PCAP) and st.session_state.get("playing", True))
        st.fragment(run_every=1.0 if ticking else None)(feed_view)(det, explainer, model_path, source)
    with inspect_tab:
        inspector_tab(det, explainer, model_path)
    with about_tab:
        how_it_works_tab(det, model_path)


if __name__ == "__main__":
    main()
