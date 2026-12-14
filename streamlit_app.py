"""Entry point for Streamlit, here because Streamlit Community Cloud looks for it here.

The page itself is `fresh/dashboard.py`. Keeping this file thin means the dashboard is
an importable module that tests can exercise, rather than a script.
"""

from __future__ import annotations

from fresh.dashboard import main

main()
