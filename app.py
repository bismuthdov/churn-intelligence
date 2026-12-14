"""Streamlit entry point for Churn Intelligence."""
import streamlit as st

from inference import load_metadata, load_model
from ui import PAGES, about, dashboards, home, session_status, sidebar
from workspace import customer, upload

st.set_page_config(page_title="Churn Intelligence", page_icon=":material/insights:", layout="wide")


@st.cache_resource(show_spinner="Loading the fitted Random Forest…")
def resources():
    """Share the immutable model and its matching schema across sessions."""
    metadata = load_metadata()
    return load_model(metadata), metadata


def main() -> None:
    try:
        model, metadata = resources()
    except Exception:
        st.error("The fitted model could not be loaded. Check both files in models/ "
                 "and install the versions listed in requirements.txt.")
        return
    threshold = metadata["decision_threshold"]
    page = sidebar(threshold)
    if page == PAGES[0]:
        home(threshold)
    elif page == PAGES[1]:
        upload(model, metadata)
    elif page == PAGES[2]:
        customer(model)
    elif page == PAGES[3]:
        dashboards()
    else:
        about()
    session_status()


if __name__ == "__main__":
    main()
