"""M7-D12 (D-298): the ``selfcorr.annotation.costs`` <-> ``selfcorr.contracts.compute`` circular import.

Before M7, importing ``selfcorr.annotation.costs`` first in a fresh interpreter raised ``ImportError: cannot import
name 'CostEntry' from partially initialized module``; the shared definitions now live in the dependency-free leaf
``selfcorr.contracts.cost_entry`` and both modules re-export the SAME class. Every import order is checked in a fresh
interpreter (a module already imported by the test process would hide the cycle).
"""

from __future__ import annotations

import itertools
import subprocess
import sys

import pytest

MODULES = ("selfcorr.annotation.costs", "selfcorr.contracts.compute", "selfcorr.contracts.cost_entry",
           "selfcorr.annotation", "selfcorr.contracts")


@pytest.mark.parametrize("order", list(itertools.permutations(MODULES[:3])) + [(m,) for m in MODULES])
def test_fresh_interpreter_import_orders(order):
    code = "\n".join([f"import {m}" for m in order] + [
        "from selfcorr.annotation.costs import CostEntry as A, Quantity as QA",
        "from selfcorr.contracts.compute import CostEntry as B, Quantity as QB",
        "from selfcorr.contracts.cost_entry import CostEntry as C",
        "assert A is B is C and QA == QB",
        "print('ok')"])
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_leaf_has_no_package_dependencies_and_keeps_validation():
    import ast
    import inspect

    from selfcorr.contracts import cost_entry

    tree = ast.parse(inspect.getsource(cost_entry))
    rel = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level}
    assert rel == {"base"}, rel                              # only the contract base class: no cycle is possible
    from selfcorr.annotation.costs import CostEntry
    with pytest.raises(ValueError):
        CostEntry(kind="measured", amount=None, currency="USD", price_source="x")
