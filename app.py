from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="GradPredict | Placement Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "student_package_model.pkl"
IST = "Asia/Kolkata"


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 0%, rgba(37, 99, 235, .13), transparent 30%),
            #0b1220;
        color: #e5e7eb;
    }

    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid #24334b;
    }

    .hero {
        padding: 2rem 2.2rem;
        border: 1px solid rgba(96, 165, 250, .28);
        border-radius: 22px;
        background: linear-gradient(115deg, #142944 0%, #172554 58%, #1e3a8a 100%);
        box-shadow: 0 18px 50px rgba(0, 0, 0, .18);
        margin-bottom: 1.4rem;
    }

    .hero h1 {
        color: #fff;
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 800;
        letter-spacing: -.04em;
        margin: 0 0 .45rem 0;
    }

    .hero p {
        color: #cbd5e1;
        margin: .25rem 0;
        line-height: 1.6;
    }

    .eyebrow {
        color: #93c5fd;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }

    .section-title {
        color: #f8fafc;
        font-size: 1.35rem;
        font-weight: 750;
        margin: 1.8rem 0 .35rem 0;
    }

    .section-subtitle {
        color: #94a3b8;
        font-size: .92rem;
        margin-bottom: 1rem;
    }

    .info-card {
        background: linear-gradient(145deg, #142238, #111c2e);
        border: 1px solid #293b55;
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        min-height: 112px;
    }

    .info-card-label {
        color: #94a3b8;
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .info-card-value {
        color: #f8fafc;
        font-size: 1.55rem;
        font-weight: 800;
        margin-top: .55rem;
    }

    .result-card {
        border: 1px solid rgba(45, 212, 191, .55);
        background: linear-gradient(135deg, rgba(13, 72, 73, .95), rgba(15, 45, 62, .98));
        border-radius: 20px;
        padding: 1.6rem;
        text-align: center;
        margin: .8rem 0 1rem 0;
    }

    .result-label {
        color: #99f6e4;
        font-size: .8rem;
        font-weight: 750;
        letter-spacing: .13em;
        text-transform: uppercase;
    }

    .result-value {
        color: #fff;
        font-size: clamp(2.3rem, 5vw, 3.3rem);
        font-weight: 850;
        letter-spacing: -.04em;
        margin: .3rem 0;
    }

    .result-note {
        color: #cbd5e1;
        font-size: .88rem;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2563eb, #4f46e5);
        color: white;
        border: 0;
        border-radius: 11px;
        min-height: 2.9rem;
        font-weight: 750;
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #1d4ed8, #4338ca);
        border: 0;
        color: white;
    }

    div[data-testid="stMetric"] {
        background: #142238;
        border: 1px solid #293b55;
        border-radius: 14px;
        padding: 1rem;
    }

    .footer {
        color: #94a3b8;
        text-align: center;
        padding: 1.5rem 0 .5rem 0;
        font-size: .85rem;
        line-height: 1.7;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------
@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Place `student_package_model.pkl` in the same "
        "folder as `app.py`."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}")
    st.stop()


# ---------------------------------------------------------------------
# Session state and helpers
# ---------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


def history_dataframe() -> pd.DataFrame:
    """Return a display-ready copy of the prediction history."""
    if not st.session_state.history:
        return pd.DataFrame()

    df = pd.DataFrame(st.session_state.history)
    df["Timestamp"] = (
        pd.to_datetime(df["Timestamp"], utc=True)
        .dt.tz_convert(IST)
        .dt.strftime("%d %b %Y, %I:%M:%S %p IST")
    )
    return df


def make_scatter_chart(df: pd.DataFrame, x_column: str, x_label: str):
    """Create a styled interactive scatter plot."""
    fig = px.scatter(
        df,
        x=x_column,
        y="Package",
        hover_data={
            "IQ": ":.0f",
            "CGPA": ":.2f",
            "Package": ":.2f",
            "Timestamp": True,
        },
        labels={
            x_column: x_label,
            "Package": "Predicted package (LPA)",
        },
        template="plotly_dark",
    )

    fig.update_traces(
        marker=dict(
            size=13,
            opacity=0.88,
            line=dict(width=1.5, color="#dbeafe"),
        ),
        hovertemplate=(
            f"{x_label}: %{{x}}<br>"
            "Predicted package: %{y:.2f} LPA"
            "<extra></extra>"
        ),
    )

    fig.update_layout(
        height=390,
        margin=dict(l=18, r=18, t=28, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, .35)",
        font=dict(color="#dbeafe", size=12),
        title=dict(
            text=f"{x_label} vs predicted package",
            x=0.02,
            xanchor="left",
            font=dict(size=16, color="#f8fafc"),
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, .13)",
            zeroline=False,
            title_font=dict(color="#cbd5e1"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, .13)",
            zeroline=False,
            title_font=dict(color="#cbd5e1"),
        ),
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor="#475569",
            font=dict(color="#f8fafc"),
        ),
    )
    return fig


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 GradPredict")
    st.caption("PLACEMENT INTELLIGENCE")
    st.divider()

    st.markdown("### Model overview")
    st.success("Model loaded", icon="✅")
    st.write("**Algorithm**")
    st.write("Multiple Linear Regression")
    st.write("**Input features**")
    st.write("IQ score · CGPA")
    st.write("**Prediction target**")
    st.write("Placement package (LPA)")

    st.divider()
    st.markdown("### Session statistics")
    total_predictions = len(st.session_state.history)
    st.metric("Total predictions", total_predictions)

    if total_predictions:
        packages = [row["Package"] for row in st.session_state.history]
        st.metric("Average predicted package", f"{sum(packages) / len(packages):.2f} LPA")
        st.metric("Highest predicted package", f"{max(packages):.2f} LPA")

    st.divider()
    if st.button("🗑️ Clear prediction history", use_container_width=True):
        st.session_state.history = []
        st.session_state.latest_result = None
        st.rerun()

    st.caption("GradPredict · Educational project")


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <section class="hero">
        <div class="eyebrow">Student outcome estimation</div>
        <h1>GradPredict 🎓</h1>
        <p><strong>Understand potential placement outcomes through machine learning.</strong></p>
        <p>
            Enter a student's IQ score and CGPA to generate an estimated placement
            package using a Multiple Linear Regression model.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# At-a-glance cards
# ---------------------------------------------------------------------
top1, top2, top3 = st.columns(3)
for column, label, value in [
    (top1, "Machine learning task", "Regression"),
    (top2, "Input features", "02"),
    (top3, "Output unit", "INR · LPA"),
]:
    with column:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-label">{label}</div>
                <div class="info-card-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------
# Prediction form
# ---------------------------------------------------------------------
st.markdown(
    '<div class="section-title">👨‍🎓 Student profile</div>',
    unsafe_allow_html=True
)

st.markdown(
    "<div class='section-subtitle'>Provide the student's details to estimate a package.</div>",
    unsafe_allow_html=True
)

with st.container(border=True):
    input_col1, input_col2 = st.columns(2)

    with input_col1:
        iq = st.number_input(
            "🧠 Intelligence Quotient (IQ)",
            min_value=50,
            max_value=200,
            value=120,
            step=1,
            help="Enter an IQ score between 50 and 200.",
        )
        st.caption("Accepted range: 50–200")

    with input_col2:
        cgpa = st.number_input(
            "📚 Academic CGPA",
            min_value=0.0,
            max_value=10.0,
            value=8.0,
            step=0.1,
            format="%.2f",
            help="Enter CGPA on a 10-point scale.",
        )
        st.caption("Accepted range: 0.00–10.00")

    predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])
    with predict_col2:
        predict_button = st.button(
            "🚀 Predict placement package",
            type="primary",
            use_container_width=True,
        )

if predict_button:
    student_input = pd.DataFrame({"IQ": [iq], "CGPA": [cgpa]})

    try:
        prediction = float(model.predict(student_input)[0])
        predicted_at = datetime.now(timezone.utc)

        result = {
            "Timestamp": predicted_at.isoformat(),
            "IQ": int(iq),
            "CGPA": float(cgpa),
            "Package": round(prediction, 2),
        }

        st.session_state.latest_result = result
        st.session_state.history.append(result)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")


# ---------------------------------------------------------------------
# Latest prediction
# ---------------------------------------------------------------------
if st.session_state.latest_result is not None:
    result = st.session_state.latest_result

    st.markdown('<div class="section-title">✨ Prediction result</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Estimated placement package</div>
            <div class="result-value">{result["Package"]:.2f} LPA</div>
            <div class="result-note">
                Estimate generated from the entered student profile
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    detail1, detail2, detail3 = st.columns(3)
    detail1.metric("Student IQ", f'{result["IQ"]}')
    detail2.metric("Student CGPA", f'{result["CGPA"]:.2f} / 10')
    detail3.metric(
        "Prediction time (IST)",
        pd.to_datetime(result["Timestamp"], utc=True)
        .tz_convert(IST)
        .strftime("%I:%M %p"),
    )


# ---------------------------------------------------------------------
# Prediction history and visual analytics
# ---------------------------------------------------------------------
st.markdown('<div class="section-title">📈 Prediction analytics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Review previous predictions and explore how the input features relate to the model outputs.</div>',
    unsafe_allow_html=True,
)

if st.session_state.history:
    history_df = history_dataframe()

    hist_col1, hist_col2, hist_col3 = st.columns(3)
    packages = [row["Package"] for row in st.session_state.history]
    hist_col1.metric("Predictions recorded", len(packages))
    hist_col2.metric("Average estimate", f"{sum(packages) / len(packages):.2f} LPA")
    hist_col3.metric("Highest estimate", f"{max(packages):.2f} LPA")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            make_scatter_chart(history_df, "IQ", "IQ score"),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with chart_col2:
        st.plotly_chart(
            make_scatter_chart(history_df, "CGPA", "CGPA"),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with st.expander("View prediction records", expanded=True):
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Timestamp": st.column_config.TextColumn("Timestamp (IST)"),
                "IQ": st.column_config.NumberColumn("IQ", format="%d"),
                "CGPA": st.column_config.NumberColumn("CGPA", format="%.2f"),
                "Package": st.column_config.NumberColumn("Predicted package (LPA)", format="%.2f"),
            },
        )

    csv_data = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download prediction history (CSV)",
        data=csv_data,
        file_name="gradpredict_history.csv",
        mime="text/csv",
    )
else:
    st.info("No predictions yet. Enter a student's details and select **Predict placement package** to get started.")


# ---------------------------------------------------------------------
# Footer and model limitations
# ---------------------------------------------------------------------
st.divider()
st.markdown(
    """
    <div class="footer">
        <strong style="color:#cbd5e1;">GradPredict 🎓</strong><br>
        Built with Python · Pandas · Scikit-learn · Streamlit · Plotly<br>
        Educational machine-learning project. Predictions are estimates,
        not actual placement guarantees.
    </div>
    """,
    unsafe_allow_html=True,
)
