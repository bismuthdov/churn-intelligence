"""Shared layout and project reference pages."""
from html import escape
import re

import streamlit as st

from inference import ROOT, REPORT

PAGES = ["Home", "Upload & Predict", "Customer Explanations",
         "Power BI Dashboards", "About the Project"]


def navigate(page: str) -> None:
    st.session_state.page = page


def feature_name(field: str) -> str:
    """Format a model field for display, preserving acronyms such as TV."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", field).title().replace(" Tv", " TV")


def feature_value(field: str, value: object) -> str:
    """Keep formatting separate from the values used for scoring."""
    if field == "tenure":
        return f"{int(value):,} {'month' if value == 1 else 'months'}"
    if field in {"MonthlyCharges", "TotalCharges"}:
        return f"${value:,.2f}"
    if field == "SeniorCitizen":
        return "Yes" if value == 1 else "No"
    return str(value)


def sidebar(threshold: float) -> str:
    """Navigation and session status shared across all pages."""
    st.html("""
    <style>
    .stMainBlockContainer {padding-top: 4.75rem; padding-bottom: 2rem}
    .stMain h1, .stMain h2, .stMain h3 {scroll-margin-top: 5rem; line-height:1.22; padding: .2rem 0}
    .stMain h1 {font-size: clamp(1.75rem, 4vw, 2.4rem); letter-spacing: -.035em}
    .stMain h2 {font-size: 1.35rem; letter-spacing: -.02em; padding-top:.45rem}
    .stMain h3 {font-size: 1.06rem}
    .stMain [data-testid="stVerticalBlock"], [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.7rem}
    .stMain [data-testid="stVerticalBlockBorderWrapper"],
    .stMain [data-testid="stVerticalBlock"][style*="border: 1px"] {background: white}
    [data-testid="stSidebar"] [role="radiogroup"] {gap: .18rem}
    [data-testid="stSidebar"] hr {margin:.25rem 0}
    [data-testid="stSidebar"] [role="radiogroup"] label {
      padding: .43rem .5rem; width: 100%; border-radius: .5rem; margin: 0}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
      background: #28496b; box-shadow: inset 3px 0 #9ACDEF}
    .brand {font-size: 1.35rem; font-weight: 750; letter-spacing: -.04em}
    .brand small {display:block; color:#bed6eb; font-size:.82rem; letter-spacing:0; font-weight:400}
    .eyebrow {font-size:.75rem; font-weight: 700; letter-spacing: .12em; color:#36688F}
    .metrics {container-type:inline-size}
    .kpis, .tile-grid {display:grid; gap:.65rem; grid-template-columns: repeat(auto-fit,minmax(min(100%,145px),1fr))}
    .kpi, .tile {background:white; border:1px solid #d7e0ec; border-radius:.7rem; padding:.8rem .95rem; min-width:0}
    .kpi {display:flex; flex-direction:column; justify-content:space-between}
    .kpi span {color:#51637b; font-size: .85rem; font-weight: 500}
    .kpi strong {font-size:clamp(1.12rem,2vw,1.65rem); letter-spacing:-.025em; margin-top:.16rem; line-height:1.25}
    .kpi.recall {background:#f0fdf4; border-color:#86c99c}
    .recall strong {color:#15803D}
    .risk strong, .tile .risk {color:#DC2626}
    .low strong, .tile .low {color:#36688F}
    .tile-grid {grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr))}
    .tile {font-size:.94rem; overflow-wrap:anywhere}
    .tile .detail {color:#51637b; font-size:.88rem}
    .tile .line {display:flex; align-items:baseline; justify-content:space-between; flex-wrap:wrap; gap:.15rem .55rem}
    .tile .line + .line {border-top:1px solid #edf1f7; margin-top:.32rem; padding-top:.32rem}
    .tile .change {white-space:nowrap; font-weight:600; font-variant-numeric:tabular-nums}
    .tile .body {margin-top:.3rem}
    .historical {grid-template-columns:repeat(7,minmax(0,1fr))}
    @container (max-width: 1100px) {
      .historical {grid-template-columns:repeat(12,minmax(0,1fr))}
      .historical .kpi {grid-column:span 3}
      .historical .kpi:nth-child(n+5) {grid-column:span 4}
    }
    @container (max-width: 610px) {
      .historical {grid-template-columns:repeat(2,minmax(0,1fr))}
      .historical .kpi:nth-child(n) {grid-column:span 1}
      .historical .kpi.recall {grid-column:1/-1; grid-row:1}
      .kpi {padding:.65rem}
    }
    @media (max-width:640px) {
      .stMainBlockContainer {padding-inline:1rem}
      .matrix {font-size:.82rem}
      .stMain .matrix td {padding:.45rem .2rem}
    }
    .matrix {width:100%; text-align:center; border-spacing:5px; border-collapse:separate}
    .matrix th {font-size:.85rem; font-weight:500}
    .matrix td {border-radius:.45rem; padding:.75rem; font-weight:700; font-size:1.3rem}
    .matrix small {display:block; font-size:.78rem; font-weight:500}
    .correct {background:#e1eff8; color:#214e73}
    .miss {background:#fff1ee; color:#962424}
    </style>""")
    with st.sidebar:
        st.html('<div class="brand">Churn Intelligence<small>Customer retention system</small></div>')
        st.divider()
        page = st.radio("Workspace", PAGES, key="page")
        st.divider()
        st.markdown(f"**Random Forest** · {threshold:.0%} cutoff")
    return page


def session_status() -> None:
    """Render after the active page has processed this run's input."""
    with st.sidebar:
        if "scores" in st.session_state:
            st.success(f"{len(st.session_state.scores):,} customers scored")
        elif "dataset" in st.session_state:
            st.write("Dataset loaded")
        else:
            st.write("No active dataset")
        st.caption("Use sample or de-identified records. Data stays in this session.")


def heading(section: str, title: str, description: str) -> None:
    st.html(f'<div class="eyebrow">{escape(section.upper())}</div>')
    st.title(title)
    st.write(description)


def kpis(items: dict[str, str], tones: dict[str, str] | None = None, *, historical: bool = False) -> None:
    """Render responsive label/value pairs with escaped text."""
    tones = tones or {}
    cards = "".join(f'<div class="kpi {escape(tones.get(label, ""))}"><span>{escape(label)}</span>'
                    f'<strong>{escape(value)}</strong></div>' for label, value in items.items())
    layout = "kpis historical" if historical else "kpis"
    st.html(f'<div class="metrics"><div class="{layout}">{cards}</div></div>')


def home(threshold: float) -> None:
    heading("Predictive customer retention system", "Churn Intelligence",
            "Which customers are most likely to leave, and where could a retention team help? "
            "Rank accounts by churn risk and review the reasons behind each score.")
    st.button("Start an analysis", icon=":material/arrow_forward:", type="primary",
              on_click=navigate, args=(PAGES[1],))
    for column, title, body in zip(st.columns(3), ["01   Prepare", "02   Prioritize", "03   Explain"],
            ["Try the IBM Telco sample or upload a file. Review missing fields and excluded records.",
             "A fitted Random Forest scores each valid profile. An optimized cutoff flags accounts for review.",
             "Explore individual SHAP contributions and consider personalized retention suggestions."], strict=True):
        with column.container(border=True):
            st.subheader(title)
            st.write(body)
    st.header("Historical test performance")
    st.caption("Held-out IBM Telco customers · Fixed evaluation results, independent of your uploads.")
    kpis({"Test customers": "1,409", "Accuracy": "73.88%", "Precision": "50.50%",
          "Recall": "81.82%", "F1 score": "62.45%", "ROC-AUC": "0.8423",
          "Decision threshold": f"{threshold:.0%}"}, {"Recall": "recall"}, historical=True)
    with st.container(border=True):
        left, right = st.columns([1.45, 1], gap="large")
        left.subheader("Confusion matrix")
        left.html("""
        <table class="matrix">
        <tr><th>Actual outcome</th><th>Below cutoff</th><th>Flagged</th></tr>
        <tr><th>Stayed</th><td class="correct">735<small>True negatives</small></td>
        <td class="miss">300<small>False positives</small></td></tr>
        <tr><th>Left</th><td class="miss">68<small>False negatives</small></td>
        <td class="correct">306<small>True positives</small></td></tr></table>""")
        right.subheader("What the cutoff means")
        right.write("The model flagged **306 of the 374 customers who left**. It also flagged "
                    "300 customers who stayed. Teams should weigh the cost of outreach against "
                    "the cost of missing an at-risk account.")


def dashboards() -> None:
    heading("Historical reporting", "Power BI Dashboards",
            "These two report pages use the original project data. Session uploads do not update them.")
    if REPORT.is_file():
        st.download_button("Download Power BI report", REPORT.read_bytes(), REPORT.name,
                           "application/octet-stream", type="primary", on_click="ignore")
    else:
        st.warning("The original PBIX file is unavailable. Restore it in the project folder.")
    titles = ["Customer Overview", "Predictive Analytics"]
    for title, tab in zip(titles, st.tabs(titles), strict=True):
        with tab:
            path = ROOT / "assets" / (title.lower().replace(" ", "_") + ".png")
            if path.is_file():
                st.image(str(path), width="stretch")
            else:
                st.info(f"Open the downloaded file in Power BI Desktop and select **{title}** "
                        "to interact with this report.")
                st.caption(f"Preview unavailable. To enable a static preview, save a screenshot as assets/{path.name}.")


def about() -> None:
    heading("Project background", "About the Project",
            "Churn Intelligence helps retention teams prioritize outreach and understand individual risk scores.")
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container():
                st.caption("PROJECT AUTHOR")
                st.subheader("Dov Bismuth")
                st.write("B.Sc. Data Science Student · Tel Aviv University")
            st.link_button("LinkedIn", "https://www.linkedin.com/in/dov-bismuth", type="primary")
            st.link_button("GitHub", "https://github.com/bismuthdov")
    st.header("Methodology and technology stack")
    steps = [
        ("01   Explore the data", "Python · Pandas · NumPy · SQL · MySQL",
         "Examine how contracts, billing and service use vary across the IBM Telco sample."),
        ("02   Evaluate the model", "Scikit-learn · Random Forest",
         "Compare models, tune the forest and choose a cutoff. Measure performance on held-out customers."),
        ("03   Report historical results", "Power BI · DAX",
         "Connect customer segments and churn patterns with the model’s historical performance."),
        ("04   Review individual scores", "Streamlit · Plotly · SHAP",
         "Validate profiles, rank customers and use feature contributions to guide retention suggestions."),
    ]
    tiles = "".join(f'<div class="tile"><strong>{title}</strong><div class="detail">{tools}</div>'
                    f'<div class="body">{body}</div></div>' for title, tools, body in steps)
    st.html(f'<div class="tile-grid">{tiles}</div>')
    st.caption("GitHub supports version control and project sharing.")
    st.header("Scope and limitations")
    st.write("The model requires a compatible IBM Telco schema. Performance may differ across "
             "companies and industries. Scores are not necessarily calibrated probabilities. "
             "SHAP explains model behavior and cannot establish causality. Business teams must "
             "validate retention suggestions and conduct external and prospective validation "
             "before production use.")
    st.subheader("AI-assisted development")
    st.write("AI tools supported work throughout the project, including data analysis, "
             "application development, interface design, code review and testing.")
