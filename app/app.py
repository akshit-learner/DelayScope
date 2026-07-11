"""
Flight Delay Predictor — Local Dashboard (pro edition)
========================================================
Run locally with:
    streamlit run app.py

No API, no Docker, no cloud. Everything runs on your machine.
"""

import json
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Flight Delay Predictor", page_icon="🛫", layout="wide")

# ------------------------------------------------------------------ theme
COL_BG = "#0B1220"
COL_PANEL = "#121B2E"
COL_PANEL_ALT = "#0F1728"
COL_BORDER = "#223049"
COL_TEXT = "#E8EDF7"
COL_MUTED = "#8B96AC"
COL_AMBER = "#F5A623"
COL_TEAL = "#2EC4B6"
COL_CORAL = "#FF6B6B"
COL_BLUE = "#4C8DFF"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"]  {{ font-family: 'Inter', sans-serif; }}
    .stApp {{ background: {COL_BG}; }}

    h1, h2, h3 {{
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.01em;
        color: {COL_TEXT} !important;
    }}

    .board-header {{
        background: linear-gradient(180deg, {COL_PANEL} 0%, {COL_PANEL_ALT} 100%);
        border: 1px solid {COL_BORDER};
        border-left: 4px solid {COL_AMBER};
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 6px;
    }}
    .board-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.6rem;
        color: {COL_TEXT};
        margin: 0;
        display: flex; align-items: center; gap: 10px;
    }}
    .board-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.08em;
        color: {COL_AMBER};
        background: #F5A62318;
        border: 1px solid #F5A62340;
        border-radius: 5px;
        padding: 2px 8px;
        text-transform: uppercase;
    }}
    .board-sub {{ color: {COL_MUTED}; font-size: 0.88rem; margin-top: 6px; }}

    .kpi-card {{
        background: {COL_PANEL};
        border: 1px solid {COL_BORDER};
        border-radius: 10px;
        padding: 14px 16px 12px 16px;
        text-align: left;
        border-top: 2px solid {COL_BLUE};
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem; font-weight: 700; margin: 0;
        color: {COL_TEXT};
    }}
    .kpi-label {{
        font-size: 0.7rem; color: {COL_MUTED}; margin: 2px 0 0 0;
        text-transform: uppercase; letter-spacing: 0.06em;
    }}
    .kpi-sub {{ font-size: 0.72rem; color: {COL_MUTED}; opacity: 0.8; margin-top: 4px; }}

    .status-card {{
        border-radius: 12px;
        padding: 20px 22px;
        border: 1px solid {COL_BORDER};
        font-family: 'JetBrains Mono', monospace;
    }}
    .status-delayed {{ background: #2A1418; border-left: 4px solid {COL_CORAL}; }}
    .status-ontime  {{ background: #10241F; border-left: 4px solid {COL_TEAL}; }}
    .status-label {{ font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: {COL_MUTED}; font-family: 'Inter', sans-serif; }}
    .status-value {{ font-size: 1.9rem; font-weight: 700; margin: 2px 0 8px 0; }}
    .status-delayed .status-value {{ color: {COL_CORAL}; }}
    .status-ontime .status-value {{ color: {COL_TEAL}; }}
    .status-prob {{ font-size: 0.95rem; color: {COL_TEXT}; }}

    div[data-testid="stMetricValue"] {{ font-family: 'JetBrains Mono', monospace; font-size: 1.5rem; }}
    button[data-baseweb="tab"] {{ font-family: 'Space Grotesk', sans-serif; font-weight: 600; }}
    section[data-testid="stSidebar"] {{ background: {COL_PANEL_ALT}; border-right: 1px solid {COL_BORDER}; }}
    #MainMenu, footer, header {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

PLOT_TEMPLATE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color=COL_TEXT),
    xaxis=dict(gridcolor=COL_BORDER, zerolinecolor=COL_BORDER),
    yaxis=dict(gridcolor=COL_BORDER, zerolinecolor=COL_BORDER),
)


@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("dv.pkl", "rb") as f:
        dv = pickle.load(f)
    with open("options.pkl", "rb") as f:
        options = pickle.load(f)
    with open("metrics.json", "r") as f:
        metrics = json.load(f)
    importance = pd.read_csv("feature_importance.csv")
    return model, dv, options, metrics, importance


@st.cache_data
def load_reference():
    return pd.read_csv("reference_sample.csv")


def time_to_minutes(hhmm: int) -> int:
    s = str(int(hhmm)).zfill(4)
    return int(s[:-2]) * 60 + int(s[-2:])


def build_features(airline, origin, dest, day_of_month, day_of_week,
                    dep_time_hhmm, arr_time_hhmm, elapsed_time):
    dep_min = time_to_minutes(dep_time_hhmm)
    arr_min = time_to_minutes(arr_time_hhmm)
    return {
        "AIRLINE": airline, "ORIGIN": origin, "DEST": dest,
        "CRS_ELAPSED_TIME": elapsed_time,
        "DAY_OF_MONTH_SIN": np.sin(2 * np.pi * day_of_month / 31),
        "DAY_OF_MONTH_COS": np.cos(2 * np.pi * day_of_month / 31),
        "DAY_OF_WEEK_SIN": np.sin(2 * np.pi * day_of_week / 7),
        "DAY_OF_WEEK_COS": np.cos(2 * np.pi * day_of_week / 7),
        "CRS_DEP_TIME_MINUTES_SIN": np.sin(2 * np.pi * dep_min / 1440),
        "CRS_DEP_TIME_MINUTES_COS": np.cos(2 * np.pi * dep_min / 1440),
        "CRS_ARR_TIME_MINUTES_SIN": np.sin(2 * np.pi * arr_min / 1440),
        "CRS_ARR_TIME_MINUTES_COS": np.cos(2 * np.pi * arr_min / 1440),
    }


def kpi_card(col, label, value, sub=""):
    col.markdown(
        f"""<div class="kpi-card"><p class="kpi-value">{value}</p>
        <p class="kpi-label">{label}</p>
        <p class="kpi-sub">{sub}</p></div>""",
        unsafe_allow_html=True,
    )


model, dv, options, metrics, importance = load_artifacts()
ref = load_reference()
feature_names = dv.get_feature_names_out().tolist()

with st.sidebar:
    st.markdown("### 🛫 Status Board")
    st.caption("Model snapshot")
    xgb_snapshot = pd.DataFrame(metrics["model_comparison"])
    xgb_snapshot = xgb_snapshot[xgb_snapshot["name"] == "XGBoost (this model)"].iloc[0]
    st.markdown(
        f"""
        <div class="kpi-card" style="margin-bottom:10px;">
            <p class="kpi-value">{xgb_snapshot['roc_auc']:.3f}</p>
            <p class="kpi-label">ROC AUC</p>
        </div>
        <div class="kpi-card" style="margin-bottom:10px;">
            <p class="kpi-value">{xgb_snapshot['recall_delayed']:.0%}</p>
            <p class="kpi-label">Recall on delays</p>
        </div>
        <div class="kpi-card">
            <p class="kpi-value">{metrics['train_rows']:,}</p>
            <p class="kpi-label">Training flights</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("""
<div class="board-header">
    <p class="board-title">🛫 Flight Delay Predictor</p>
</div>
""", unsafe_allow_html=True)
st.write("")

tab_predict, tab_perf, tab_explore, tab_about = st.tabs(
    ["🔮 Predict", "📈 Model Performance", "📊 Data Explorer", "ℹ️ Methodology"]
)

# =========================================================== Predict
with tab_predict:
    col1, col2, col3 = st.columns(3)
    with col1:
        airline = st.selectbox("Airline", options["airlines"])
        origin = st.selectbox("Origin airport", options["airports"], index=0)
        dest = st.selectbox("Destination airport", options["airports"], index=1)
    with col2:
        day_of_month = st.slider("Day of month", 1, 31, 15)
        day_of_week = st.selectbox(
            "Day of week", list(range(1, 8)),
            format_func=lambda d: ["Monday", "Tuesday", "Wednesday", "Thursday",
                                    "Friday", "Saturday", "Sunday"][d - 1],
        )
        elapsed_time = st.number_input("Scheduled flight time (minutes)", 20, 800, 180)
    with col3:
        dep_time = st.time_input("Scheduled departure time")
        arr_time = st.time_input("Scheduled arrival time")

    if st.button("Predict delay risk", type="primary", use_container_width=True):
        if origin == dest:
            st.warning("Origin and destination should be different airports.")
        else:
            dep_hhmm = dep_time.hour * 100 + dep_time.minute
            arr_hhmm = arr_time.hour * 100 + arr_time.minute
            feats = build_features(airline, origin, dest, day_of_month, day_of_week,
                                    dep_hhmm, arr_hhmm, elapsed_time)
            X = dv.transform([feats])
            dmat = xgb.DMatrix(X, feature_names=feature_names)
            prob = float(model.predict(dmat)[0])

            st.write("")
            c1, c2 = st.columns([1, 2])
            with c1:
                is_delayed = prob >= 0.5
                css_class = "status-delayed" if is_delayed else "status-ontime"
                status_text = "DELAYED" if is_delayed else "ON TIME"
                icon = "⚠️" if is_delayed else "✅"
                st.markdown(f"""
                <div class="status-card {css_class}">
                    <div class="status-label">{origin} → {dest} · {icon} PREDICTED STATUS</div>
                    <div class="status-value">{status_text}</div>
                    <div class="status-prob">{prob:.1%} probability of a 15+ min delay</div>
                </div>
                """, unsafe_allow_html=True)
                st.caption(
                    "This model prioritizes *catching* delays (recall) over raw accuracy — "
                    "see the Model Performance tab for why that trade-off was made on purpose."
                )
            with c2:
                fig = go.Figure(go.Bar(
                    x=[1 - prob, prob], y=["On time", "Delayed"], orientation="h",
                    marker_color=[COL_TEAL, COL_CORAL], text=[f"{1-prob:.1%}", f"{prob:.1%}"],
                    textposition="outside",
                ))
                fig.update_layout(**PLOT_TEMPLATE, showlegend=False, xaxis_range=[0, 1],
                                   height=220, margin=dict(t=10, l=10))
                st.plotly_chart(fig, use_container_width=True)

            # Per-prediction explanation via SHAP-style contributions
            st.subheader("Why this prediction?")
            contribs = model.predict(dmat, pred_contribs=True)[0]
            contrib_df = pd.DataFrame({
                "feature": feature_names + ["base_value"],
                "contribution": contribs,
            })
            contrib_df = contrib_df[contrib_df["feature"] != "base_value"]
            contrib_df["abs"] = contrib_df["contribution"].abs()
            top = contrib_df.sort_values("abs", ascending=False).head(8).sort_values("contribution")

            fig_shap = px.bar(
                top, x="contribution", y="feature", orientation="h",
                color=top["contribution"] > 0,
                color_discrete_map={True: COL_CORAL, False: COL_TEAL},
                labels={"contribution": "Push toward Delayed →  ← Push toward On time", "feature": ""},
            )
            fig_shap.update_layout(**PLOT_TEMPLATE, showlegend=False, height=340, margin=dict(t=10))
            st.plotly_chart(fig_shap, use_container_width=True)
            st.caption(
                "Feature contributions (SHAP values) for this specific prediction — "
                "red pushes the prediction toward 'Delayed', green toward 'On time'."
            )

# =========================================================== Model Performance
with tab_perf:
    st.subheader("How good is this model, really?")
    st.write(
        "It's easy to report accuracy and call it a day. Here's the honest picture, "
        "including what a model that does *nothing* would score."
    )

    comp = pd.DataFrame(metrics["model_comparison"])
    xgb_row = comp[comp["name"] == "XGBoost (this model)"].iloc[0]
    base_row = comp[comp["name"] == "Majority-class baseline"].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_card(k1, "ROC AUC", f"{xgb_row['roc_auc']:.3f}", "0.5 = random, 1.0 = perfect")
    kpi_card(k2, "Accuracy", f"{xgb_row['accuracy']:.1%}", f"baseline: {base_row['accuracy']:.1%}")
    kpi_card(k3, "Precision (Delayed)", f"{xgb_row['precision_delayed']:.1%}", "of flagged flights, % truly delayed")
    kpi_card(k4, "Recall (Delayed)", f"{xgb_row['recall_delayed']:.1%}", "of real delays, % caught")
    kpi_card(k5, "F1 (Delayed)", f"{xgb_row['f1_delayed']:.3f}", "precision/recall balance")

    st.info(
        f"**Why accuracy alone is misleading here:** only "
        f"{metrics['class_balance']['pct_delayed_val']:.1%} of validation flights were actually "
        f"delayed, so a model that always predicts \"on time\" gets "
        f"{base_row['accuracy']:.1%} accuracy while catching **zero** delays "
        f"(0% recall). This model trades some accuracy for recall — using "
        f"`scale_pos_weight={metrics['scale_pos_weight']}` to correct for the class "
        f"imbalance — because for a delay predictor, catching real delays matters more "
        f"than a high accuracy score."
    )

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Model comparison**")
        st.dataframe(
            comp.set_index("name")[["accuracy", "precision_delayed", "recall_delayed", "f1_delayed", "roc_auc"]],
            use_container_width=True,
        )

        st.markdown("**Confusion matrix (XGBoost, threshold = 0.5)**")
        cm = np.array(metrics["confusion_matrix"]["matrix"])
        labels = metrics["confusion_matrix"]["labels"]
        fig_cm = px.imshow(
            cm, text_auto=True, x=labels, y=labels,
            color_continuous_scale=[[0, COL_PANEL], [1, COL_BLUE]],
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig_cm.update_layout(**PLOT_TEMPLATE, height=340, margin=dict(t=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        st.markdown("**ROC curve**")
        roc = pd.DataFrame(metrics["roc_curve"], columns=["fpr", "tpr"])
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], name="XGBoost",
                                      line=dict(color=COL_AMBER, width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random",
                                      line=dict(dash="dash", color=COL_MUTED)))
        fig_roc.update_layout(
            **PLOT_TEMPLATE,
            xaxis_title="False positive rate", yaxis_title="True positive rate",
            height=340, margin=dict(t=10), legend=dict(x=0.6, y=0.1),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

        st.markdown("**Top 15 features by importance (gain)**")
        fig_imp = px.bar(
            importance.head(15).sort_values("gain"), x="gain", y="feature", orientation="h",
            labels={"gain": "Avg. gain", "feature": ""},
        )
        fig_imp.update_traces(marker_color=COL_BLUE)
        fig_imp.update_layout(**PLOT_TEMPLATE, height=340, margin=dict(t=10))
        st.plotly_chart(fig_imp, use_container_width=True)

    st.caption(
        f"Trained on {metrics['train_rows']:,} flights, validated on {metrics['val_rows']:,} "
        f"held-out flights from the following month — no data leakage between train/validation."
    )

# =========================================================== Data Explorer
with tab_explore:
    st.subheader("Delay rate by airline")
    by_airline = (ref.groupby("AIRLINE")["ARR_DEL15"].mean().sort_values(ascending=False).head(15) * 100)
    fig1 = px.bar(by_airline, orientation="h", labels={"value": "Delay rate (%)", "AIRLINE": ""})
    fig1.update_traces(marker_color=COL_AMBER)
    fig1.update_layout(**PLOT_TEMPLATE, showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Delay rate by day of week")
        dow_map = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
        by_dow = ref.assign(DOW=ref["DAY_OF_WEEK"].map(dow_map)).groupby("DOW")["ARR_DEL15"].mean() * 100
        by_dow = by_dow.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        fig2 = px.bar(by_dow, labels={"value": "Delay rate (%)", "DOW": ""})
        fig2.update_traces(marker_color=COL_BLUE)
        fig2.update_layout(**PLOT_TEMPLATE, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.subheader("Delay rate by scheduled departure hour")
        hour = (ref["CRS_DEP_TIME"] // 100).clip(0, 23)
        by_hour = ref.assign(HOUR=hour).groupby("HOUR")["ARR_DEL15"].mean() * 100
        fig3 = px.line(by_hour, labels={"value": "Delay rate (%)", "HOUR": "Hour of day"}, markers=True)
        fig3.update_traces(line_color=COL_CORAL)
        fig3.update_layout(**PLOT_TEMPLATE, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Top 15 busiest origin airports (in sample)")
    top_airports = ref["ORIGIN"].value_counts().head(15)
    fig4 = px.bar(top_airports, labels={"value": "Flights", "ORIGIN": ""})
    fig4.update_traces(marker_color=COL_TEAL)
    fig4.update_layout(**PLOT_TEMPLATE, showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)

    with st.expander("Raw sample data"):
        st.dataframe(ref.head(200), use_container_width=True)

# =========================================================== About
with tab_about:
    st.subheader("Methodology & known limitations")
    st.markdown(f"""
**Data:** BTS Reporting Carrier On-Time Performance dataset — trained on
{metrics['trained_on']}.

**Target:** `ARR_DEL15` — whether a flight arrived 15+ minutes late (binary classification).

**Features used:** airline, origin, destination, scheduled elapsed time, and
cyclically-encoded (sin/cos) day-of-month, day-of-week, scheduled departure
time, and scheduled arrival time. Categorical features are one-hot encoded
via `DictVectorizer`.

**Model:** XGBoost (`binary:logistic`), with `scale_pos_weight` set to the
train-set negative/positive ratio to correct for class imbalance
(~{metrics['class_balance']['pct_delayed_train']:.0%} of flights are delayed).

**What's deliberately *not* in the model** (and why the ceiling on accuracy
is what it is):
- **Weather** — the single biggest real-world driver of delays isn't in this dataset at all.
- **Upstream aircraft status** — a delay earlier in the day for the same aircraft strongly predicts a delay later in the day; not available here.
- **Distance** — dropped because it's highly correlated with scheduled elapsed time (multicollinearity), and elapsed time is easier for a user to reason about.
- **Historical airport/route congestion** — not engineered as a feature in this version.

**Why recall matters more than accuracy for this model:** a "just predict
on time" model would score {base_row['accuracy']:.1%} accuracy purely because
delays are the minority class — while being useless in practice. This model
trades some accuracy for the ability to actually catch delayed flights.

**Honest bottom line:** ROC AUC of {xgb_row['roc_auc']:.2f} means the model
has real, moderate signal — clearly better than random (0.5) — but it is not
a production-grade delay predictor. The features here (schedule + airline +
route) explain part of delay risk; weather and cascading aircraft delays
explain a lot more, and aren't included.
""")
