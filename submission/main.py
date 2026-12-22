"""Submission entry point: answer(question, corpus_dir, model_id) -> str.

The evaluator imports this file and calls answer() once per question, in one process.
Everything is built on the first call and reused; the system itself is in dsqa/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsqa.pipeline import answer  # noqa: E402,F401
