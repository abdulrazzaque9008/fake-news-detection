"""
Streamlit web application for the Fake News Detection project.

Run from the project folder (after training the models):
    python src/train_all_models.py
    streamlit run app.py

The user interface lives in the ui/ package:
    ui/theme.py       colours + global CSS
    ui/components.py  reusable cards, headers, result panel
    ui/charts.py      Plotly charts
    ui/data.py        cached access to results/ and the trained models (calls src/)
    ui/views/         one module per page
The machine-learning code in src/ is used unchanged.
"""

import streamlit as st

st.set_page_config(
    page_title="Fake News Detection · AI Analytics",
    page_icon=":material/newspaper:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui import components as ui  # noqa: E402
from ui.data import models_ready  # noqa: E402
from ui.navigation import register  # noqa: E402
from ui.theme import highlight_active_page, inject_css  # noqa: E402
from ui.views import about, comparison, cross_dataset, explainability, overview, prediction  # noqa: E402

inject_css()

# (key, page function, title, icon, url path, sidebar section)
PAGE_SPECS = [
    ("overview", overview.render, "Overview", ":material/space_dashboard:", "overview", "Dashboard"),
    ("comparison", comparison.render, "Model Comparison", ":material/leaderboard:", "comparison", "Dashboard"),
    ("prediction", prediction.render, "Fake News Prediction", ":material/fact_check:", "predict", "Analysis"),
    ("explainability", explainability.render, "Explainability", ":material/psychology:", "explainability", "Analysis"),
    ("cross_dataset", cross_dataset.render, "Cross-Dataset Evaluation", ":material/public:", "cross-dataset", "Research"),
    ("about", about.render, "About Project", ":material/menu_book:", "about", "Research"),
]

pages = []
for key, func, title, page_icon, url_path, _ in PAGE_SPECS:
    page = st.Page(func, title=title, icon=page_icon, url_path=url_path, default=(key == "overview"))
    register(key, page)
    pages.append(page)

# The built-in navigation is hidden; the sidebar below draws a custom, styled menu
current = st.navigation(pages, position="hidden")

with st.sidebar:
    ui.render_sidebar_brand()
    section = None
    for (key, _, title, page_icon, _, page_section), page in zip(PAGE_SPECS, pages):
        if page_section != section:
            ui.render_nav_label(page_section)
            section = page_section
        st.page_link(page, label=title, icon=page_icon)
    ui.render_sidebar_footer(models_ready())

highlight_active_page(current.url_path)
current.run()
