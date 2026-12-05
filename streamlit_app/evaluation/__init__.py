"""
Evaluation harness for the EMR face-recognition pipeline.

This package holds the offline measurement tooling that backs the
accuracy evidence for SPEC §4 NFR-01 (true-accept rate), NFR-02 (zero
misidentifications), NFR-03 (multi-frame aggregation) and NFR-09
(anti-spoofing rejection), plus the "real-time" half of acceptance
criterion O1.

The entry point is :mod:`evaluation.evaluate`, a runnable CLI::

    python streamlit_app/evaluation/evaluate.py --synthetic
    python streamlit_app/evaluation/evaluate.py \\
        --dataset /path/to/dataset --backend backend/db/emr.db

See ``evaluation/README.md`` for the dataset layout and the meaning of
every metric.
"""

from __future__ import annotations

__all__ = ["evaluate"]
