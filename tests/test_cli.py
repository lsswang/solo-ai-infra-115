"""CLI and module-level helper tests."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction

from traction_roller import analyze, shares_for, RetirementCore


NODE = 1_200_000


def row(uid, km, status, region="A", model="M1"):
    return dict(part_code=uid, recall_code=f"R-{uid}", region=region,
                model=model, km=km, status=status)


def test_module_level_analyze():
    rows = [
        row("F1", 100, "剥落故障拆下"),
        row("S1", 1_300_000, "在途装车"),
    ]
    sh = analyze(rows, "A", "M1", NODE, exact=True)
    assert sh.failure == Fraction(1, 2)
    assert shares_for(rows, "A", "M1", NODE, exact=True).failure == Fraction(1, 2)


def test_cli_segment_invariance(tmp_path):
    rows = [
        row("F1", 100, "剥落故障拆下"),
        row("R1", 200, "修程计划替换"),
        row("S1", 1_300_000, "在途装车"),
        row("S2", 1_300_000, "在途装车"),
    ]
    path = tmp_path / "ledger.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                    encoding="utf-8")

    def run(*extra):
        out = subprocess.run(
            [sys.executable, "-m", "traction_roller.cli", str(path),
             "--region", "A", "--model", "M1", "--node", str(NODE), *extra],
            capture_output=True, text=True,
            env={"PYTHONPATH": __import__("os").path.dirname(
                __import__("os").path.dirname(__import__("os").path.abspath(__file__))),
                "PATH": __import__("os").environ.get("PATH", "")},
        )
        assert out.returncode == 0, out.stderr
        return json.loads(out.stdout)

    base = run()
    seg = run("--segments", "3")
    assert base == seg
    assert base["failure_share"] == "1/4"
    assert base["replacement_share"] == "1/4"
    assert base["in_service_share"] == "1/2"
