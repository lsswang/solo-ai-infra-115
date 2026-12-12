"""Pressure / performance tests (路线三：压测红线).

These assert the hard budgets from the spec:
  * 150,000 ledger rows (with retransmissions and delayed inspection-recall
    follow-ups) ingest in under 2 s;
  * a single recall update is under 1 ms;
  * the analysed working set stays within 128 MiB.

The memory assertion is guarded: it measures the analyser's own resident set
in a fresh subprocess so pytest's own footprint does not count against it.
"""

from __future__ import annotations

import random
import subprocess
import sys
import textwrap

import pytest

from traction_roller import RetirementCore


REGIONS = ["京局", "沪局", "广局", "成局", "武局", "西局"]
MODELS = ["CR400AF", "CR400BF", "CRH380A", "CRH380B", "CRH5A"]


def _make_rows(n_spine=127_500, total=150_000, seed=2024):
    """Build a realistic ledger with retransmissions and recall follow-ups."""
    rng = random.Random(seed)
    rows = []
    for i in range(n_spine):
        reg = rng.choice(REGIONS)
        mod = rng.choice(MODELS)
        u = rng.random()
        status = "在途装车" if u < 0.55 else (
            "剥落故障拆下" if u < 0.85 else "修程计划替换"
        )
        km = rng.randrange(0, 1_400_000)
        rows.append(dict(part_code=f"{reg}-{mod}-{i}", recall_code=f"R-1-{i}",
                         region=reg, model=mod, km=km, status=status))
    # retransmissions (exact duplicates)
    while len(rows) < n_spine + (total - n_spine) // 2:
        rows.append(rows[rng.randrange(n_spine)].copy())
    # delayed inspection-recall follow-ups (new code, updated km/status)
    while len(rows) < total:
        r = rows[rng.randrange(n_spine)].copy()
        r["recall_code"] = r["recall_code"] + "-9"
        r["km"] = r["km"] + rng.randrange(0, 50_000)
        rows.append(r)
    rng.shuffle(rows)
    return rows


def test_ingest_150k_under_two_seconds():
    rows = _make_rows()
    assert len(rows) == 150_000
    import time

    core = RetirementCore()
    t0 = time.perf_counter()
    core.ingest(rows)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f"ingest took {dt:.3f}s"


def test_single_recall_update_under_1ms():
    import time

    core = RetirementCore().ingest(_make_rows(total=20_000))
    lat = []
    for i in range(3000):
        r = dict(part_code="HOT", recall_code=f"R-HOT-{i + 2}", region="京局",
                 model="CR400AF", km=900_000 + i, status="在途装车")
        t0 = time.perf_counter()
        core.update_recall(r)
        lat.append(time.perf_counter() - t0)
    lat.sort()
    p99 = lat[int(len(lat) * 0.99)]
    assert p99 < 1e-3, f"p99 update {p99 * 1e3:.3f}ms"
    assert lat[-1] < 5e-3, f"max update {lat[-1] * 1e3:.3f}ms"


_MEMORY_SCRIPT = textwrap.dedent(
    """
    import random, resource, gc, sys
    sys.path.insert(0, {root!r})
    from traction_roller import RetirementCore

    def rss_mb():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    REGIONS = {regions!r}
    MODELS = {models!r}
    rng = random.Random(2024)
    def gen(n):
        for i in range(n):
            reg = rng.choice(REGIONS); mod = rng.choice(MODELS)
            u = rng.random()
            status = "在途装车" if u < 0.55 else ("剥落故障拆下" if u < 0.85 else "修程计划替换")
            yield dict(part_code=f"{{reg}}-{{mod}}-{{i}}", recall_code=f"R-{{i}}",
                       region=reg, model=mod, km=rng.randrange(0, 1_400_000), status=status)

    core = RetirementCore()
    core.ingest(gen(150000))
    # build every cohort curve and query the assessment node
    for reg in REGIONS:
        for mod in MODELS:
            core.shares_at(reg, mod, 1_200_000)
    gc.collect()
    print(rss_mb())
    """
)


def test_working_set_under_128_mib():
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = _MEMORY_SCRIPT.format(root=root, regions=REGIONS, models=MODELS)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    peak = float(out.stdout.strip().splitlines()[-1])
    assert peak < 128.0, f"working set {peak:.1f} MiB exceeds 128 MiB"
