"""Session-scoped inputs, ranked predictions and on-demand customer reviews."""
from functools import partial
from html import escape

import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from charts import distribution, waterfall
from explanations import build_explainer, explain
from inference import DEMO, predict
from reports import csv_text, report_bytes
from retention import recommend
from ui import PAGES, feature_name, feature_value, heading, kpis, navigate
from validation import Dataset, InputError, categories, read_table, validate

STATE_KEYS = ["dataset", "scores", "source", "input_error", "selected_id",
              "customer_search", "status_filter", "score_range", "pending"]


def change_source(source: str = "") -> None:
    """Invalidate previous results immediately, including on failed replacements."""
    state = st.session_state
    for key in STATE_KEYS:
        state.pop(key, None)
    if source != "Upload":
        state.uploader_version = state.get("uploader_version", 0) + 1
    if source:
        state.pending = source


def _load_pending(file, model: Pipeline, required: list[str]) -> None:
    state = st.session_state
    source = state.pop("pending", None)
    if not source or (source == "Upload" and file is None):
        return
    with st.spinner("Checking columns, customer IDs and values…"):
        try:
            if source == "Upload":
                data = read_table(file.name, file.getvalue())
            else:
                data = read_table(DEMO.name, DEMO.read_bytes())
            state.dataset = validate(data, required, model.named_steps["preprocessing"])
            state.source = source
        except InputError as error:
            state.input_error = str(error)
        except Exception:
            state.input_error = "Unable to validate this dataset. Check the file and model schema."


def upload(model: Pipeline, meta: dict) -> None:
    state = st.session_state
    required = meta["required_features"]
    threshold = meta["decision_threshold"]
    heading("Batch analysis", "Upload & Predict",
            "The IBM Telco demonstration uses historical sample data containing both training and test records. "
            "Loading another dataset replaces the current analysis.")
    with st.container(border=True):
        left, right = st.columns([1.4, 1], gap="large")
        file = left.file_uploader("Customer dataset", type=["csv", "xlsx"],
                                  key=f"upload_{state.get('uploader_version', 0)}",
                                  on_change=change_source, args=("Upload",))
        right.markdown("**Try the sample or prepare your file**")
        right.button("Load demonstration data", icon=":material/database:",
                     on_click=change_source, args=("IBM Telco demonstration",), width="stretch")
        right.download_button("Download input template", ",".join(["customerID", *required]) + "\n",
                              "customer_template.csv", "text/csv", on_click="ignore", width="stretch")
        with st.expander("Input requirements and accepted categories"):
            st.write("Use UTF-8 CSV or the first sheet of an XLSX workbook. Include the template headers. "
                     "Omit customerID to generate row IDs, or provide a unique nonblank ID per row. "
                     "Use nonnegative numbers for charges, whole months for tenure and 0 or 1 for SeniorCitizen. "
                     "Blank TotalCharges is set to zero only for customers with zero months of tenure. "
                     "Other missing or invalid values are excluded. "
                     "Headers and categories are case-sensitive. Surrounding spaces are trimmed.")
            st.dataframe(pd.DataFrame([{"Feature": col, "Allowed values": " · ".join(values)}
                                       for col, values in categories(model.named_steps["preprocessing"]).items()]),
                         hide_index=True)
    _load_pending(file, model, required)
    if "input_error" in state:
        st.error(state.input_error)
    if "dataset" not in state:
        if "input_error" not in state:
            st.info("Load the sample or upload a file to preview the data and check eligibility.")
        return
    dataset = state.dataset
    left, right = st.columns([3, 1])
    left.header(f"Validation · {state.source}")
    right.button("Clear session data", on_click=change_source)
    _validation_summary(dataset)
    if dataset.features.empty:
        st.error("No valid customers to score. Correct the rows listed above and upload again.")
        return
    if st.button("Run Prediction", type="primary", icon=":material/play_arrow:"):
        with st.spinner("Scoring valid customers…"):
            state.pop("scores", None)
            try:
                state.scores = predict(model, dataset.features, threshold)
            except Exception:
                st.error("Prediction failed. Check the model environment and numeric ranges.")
    if "scores" in state:
        _results(state.scores, threshold)


def _validation_summary(dataset: Dataset) -> None:
    n, bad = len(dataset.features), len(dataset.excluded)
    kpis({"Total customers": f"{n+bad:,}", "Valid rows": f"{n:,}", "Excluded rows": f"{bad:,}"})
    with st.expander("Dataset preview · first 10 records", expanded="scores" not in st.session_state):
        # The table toolbar also offers CSV downloads, including extra columns.
        preview = dataset.preview.map(csv_text)
        preview.columns = [f"{i}. {name}" if csv_text(name) != name else name
                           for i, name in enumerate(preview.columns, 1)]
        if preview.columns.has_duplicates:
            preview.columns = [f"{i}. {name}" for i, name in enumerate(dataset.preview.columns, 1)]
        st.dataframe(preview, hide_index=True)
    if dataset.generated_ids:
        st.info("Generated customer IDs using the original record order.")
    if dataset.extras:
        st.caption(f"{len(dataset.extras)} additional column(s) ignored. Only model features are used.")
        with st.expander("Ignored columns"):
            st.text(", ".join(dataset.extras))
    if dataset.corrected_records:
        st.info(f"{dataset.corrected_records:,} valid records automatically corrected: "
                "blank TotalCharges set to 0 for customers with zero months of tenure.")
    if bad:
        st.warning(f"{bad:,} records excluded. Missing or invalid values are not repaired except "
                   "for blank TotalCharges at zero tenure. All occurrences of duplicate IDs are excluded.")
        with st.expander("Review excluded records"):
            st.dataframe(dataset.excluded.assign(customerID=dataset.excluded.customerID.map(csv_text)),
                         hide_index=True)
            st.download_button("Download excluded rows", report_bytes(dataset.excluded),
                               "excluded_rows.csv", "text/csv", on_click="ignore")
    else:
        st.success("All records passed validation.")


def _results(scores: pd.DataFrame, threshold: float) -> None:
    st.divider()
    st.header("Prediction results")
    count = len(scores)
    flagged = int(scores.Classification.eq("Flagged").sum())
    kpis({"Evaluated": f"{count:,}", "Flagged": f"{flagged:,}", "Below threshold": f"{count-flagged:,}",
          "Flagged share": f"{flagged/count:.1%}", "Average score": f"{scores.ChurnProbability.mean():.2%}"},
         {"Flagged": "risk", "Below threshold": "low", "Flagged share": "risk"})
    st.caption("Flagged share measures how many customers were selected for review. "
               "It does not estimate the actual churn rate.")
    with st.container(border=True):
        st.subheader("Risk distribution")
        st.plotly_chart(distribution(scores.ChurnProbability, threshold), theme=None, width="stretch")
        st.caption(f"Below {threshold:.0%} in blue · Flagged in red. Operational bands start at "
                   f"{threshold:.0%} (moderate), 50% (high) and 75% (very high). "
                   "The extra bands have not been independently optimized or calibrated.")
    st.header("Customer ranking")
    search, status, slider = st.columns(3)
    query = search.text_input("Customer ID", key="customer_search", placeholder="Search by ID")
    choice = status.selectbox("Classification", ["All", "Flagged", "Below Threshold"], key="status_filter")
    low, high = slider.slider("Score range (%)", 0, 100, (0, 100), key="score_range")
    mask = scores.ChurnProbability.between(low/100, high/100)
    if choice != "All":
        mask &= scores.Classification.eq(choice)
    filtered = scores.loc[mask & scores.index.str.contains(query.strip(), case=False, regex=False)].reset_index()
    st.caption(f"Showing {len(filtered):,} of {count:,} customers. Filters affect the table and downloads only.")
    if filtered.empty:
        st.info("No matches. Widen the score range or clear your search.")
    else:
        display = filtered.assign(
            customerID=filtered.customerID.map(csv_text),
            ChurnProbability=filtered.ChurnProbability * 100,
            Classification=filtered.Classification.map(
                {"Flagged": "🔴 Flagged", "Below Threshold": "🔵 Below Threshold"}))
        st.dataframe(display, hide_index=True,
                     column_config={"ChurnProbability": st.column_config.ProgressColumn(
                         "Churn score", format="%.2f%%", min_value=0, max_value=100),
                         "customerID": "Customer ID", "RiskBand": "Risk band"})
        csv, xlsx = st.columns(2)
        csv.download_button("Download CSV", partial(report_bytes, filtered), "churn_predictions.csv",
                            "text/csv", on_click="ignore", width="stretch")
        xlsx.download_button("Download Excel", partial(report_bytes, filtered, True), "churn_predictions.xlsx",
                             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                             on_click="ignore", width="stretch")
    st.button("Explore individual predictions", type="primary", on_click=navigate, args=(PAGES[2],))


@st.cache_resource(show_spinner=False)
def _explainer(_model: Pipeline):
    """Cache the trusted tree structure only."""
    return build_explainer(_model)


def _factor_line(field: str, value: object, effect: float) -> str:
    """One escaped feature, profile value and signed contribution."""
    tone = "risk" if effect > 0 else "low"
    return (f'<div class="line"><span><b>{escape(feature_name(field))}</b> '
            f'<span class="detail">· {escape(feature_value(field, value))}</span></span>'
            f'<span class="change {tone}">{effect*100:+.2f} pp</span></div>')


def _top_factors(effects: pd.Series, values: pd.Series) -> None:
    panels = []
    for title, subset in [("Top increases", effects[effects > 0]),
                          ("Top decreases", effects[effects < 0])]:
        rows = "".join(_factor_line(f, values[f], v) for f, v in subset.head(4).items())
        panels.append(f'<div class="tile"><h3>{title}</h3>{rows or "No factors in this direction."}</div>')
    st.html(f'<div class="tile-grid">{"".join(panels)}</div>')


def customer(model: Pipeline) -> None:
    state = st.session_state
    heading("Individual review", "Customer Explanations",
            "See how the fitted model combined this customer's features. SHAP explains model behavior, "
            "not cause and effect.")
    if "scores" not in state:
        st.info("Run a prediction first to enable customer search and explanations.")
        st.button("Go to Upload & Predict", on_click=navigate, args=(PAGES[1],))
        return
    scores = state.scores
    selected = st.selectbox("Search or select a customer ID", scores.index.tolist(), key="selected_id")
    profile = state.dataset.features.loc[[selected]]
    row = scores.loc[selected]
    score = row.ChurnProbability
    values = profile.iloc[0]
    details = {"Churn probability": f"{score:.2%}", "Classification": row.Classification,
               "Risk band": row.RiskBand}
    kpis(details, dict.fromkeys(details, "risk" if row.Classification == "Flagged" else "low"))
    formatted = pd.DataFrame([{"Feature": feature_name(f), "Profile value": feature_value(f, v)}
                              for f, v in values.items()], index=values.index)
    with st.expander("Original customer profile"):
        st.dataframe(formatted, hide_index=True)
    with st.spinner("Calculating and verifying this customer's SHAP values…"):
        try:
            result = explain(model, _explainer(model), profile, score)
        except Exception:
            st.error("Could not verify the explanation. Check the installed SHAP and model versions.")
            return
    effects = result.contributions.sort_values(key=abs, ascending=False)
    st.header("What shaped this score?")
    with st.container(border=True):
        st.subheader("Grouped SHAP waterfall")
        st.caption(f"Base {result.base:.2%} → prediction {score:.2%}. Red increases the score. "
                   "Blue decreases it. Changes are shown in percentage points (pp).")
        st.plotly_chart(waterfall(result, score), theme=None, width="stretch",
                        config={"responsive": True, "displayModeBar": False})
    _top_factors(effects, values)
    st.header("Retention opportunities")
    st.caption("Business suggestions requiring validation. Rules consider only positive contributions "
               "and actionable profile values. Results are not guaranteed.")
    suggestions = recommend(values, effects)
    if not suggestions:
        st.info("No positive contributions match the current business rules.")
    else:
        cards = "".join(f'<div class="tile">{_factor_line(f, values[f], effects[f])}'
                        f'<div class="body">{escape(action)}</div></div>' for f, action in suggestions)
        st.html(f'<div class="tile-grid">{cards}</div>')
    with st.expander("All feature contributions"):
        table = formatted.loc[effects.index].copy()
        table["Contribution (pp)"] = effects * 100
        st.dataframe(table, hide_index=True, column_config={
            "Contribution (pp)": st.column_config.NumberColumn(format="%+.4f")})
        st.caption(f"Verified before rounding · {result.base:.6%} plus "
                   f"{effects.sum()*100:+.6f} pp = {score:.6%}")
