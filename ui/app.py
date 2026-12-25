"""Pure UI helper facade (no Streamlit, no rendering).

This module exists so the legacy pure helpers (upload validation, config
building, run reading, downloads) stay importable under `ui.app` for tests and
for the new FastAPI backend. All Streamlit rendering was removed when the UI
moved off Streamlit (see ui_server/). The interactive UI is now a single
static HTML page served by ui_server/server.py.
"""

from __future__ import annotations

from .data_utils import (  # noqa: F401
    ALLOWED_EXT,
    MAX_SENSITIVE_CARDINALITY,
    MAX_UPLOAD_MB,
    MIN_GROUP_N,
    available_metrics,
    build_config,
    collect_config,
    column_stats,
    dataset_summary,
    infer_positive_label,
    suggest_schema,
    validate_roles,
    validate_upload,
)
from .engine import (  # noqa: F401
    compute_gap_map,
    generate_explanation,
    metric_label,
    template_explanation,
)
from .runs import (  # noqa: F401
    build_order,
    list_runs,
    load_demo_results,
    load_run_results,
    package_downloads,
    read_log,
    run_elapsed,
    summarize_stages,
    to_html,
)