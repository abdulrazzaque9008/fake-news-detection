"""
navigation.py - shared registry of app pages.

app.py creates the pages once per run and stores them here, so any page can
link to another one (e.g. the "Analyze an Article" button on the Overview).
"""

import streamlit as st

PAGES = {}


def register(key, page):
    PAGES[key] = page


def go_to(key):
    """Switch to another page (used by call-to-action buttons)."""
    st.switch_page(PAGES[key])


def link(key, label=None, icon=None):
    """A styled link to another page."""
    st.page_link(PAGES[key], label=label, icon=icon)
