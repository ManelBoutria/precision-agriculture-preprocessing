"""Leakage tests: one pytest case per check of src/leakage_checks.py.   Run: python -m pytest tests -v"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import leakage_checks as lc  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "data/data_clean.csv").exists() or not (ROOT / "results/splits").exists(),
                                reason="run phase1_data_prep.py and make_splits.py first")


@pytest.mark.parametrize("name,scope,fn", lc.CHECKS, ids=[c[0] for c in lc.CHECKS])
def test_check(name, scope, fn):
    ok, evidence = fn()
    assert ok, evidence
