"""Tests for the traction-roller cumulative-retirement core (路线一：核心算数)."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from traction_roller import (
    FAILURE,
    IN_SERVICE,
    REPLACEMENT,
    RetirementCore,
    legacy_failure_share,
    mixed_legacy_failure_share,
)
from traction_roller.model import LedgerRow, parse_status


NODE = 1_200_000


def row(uid, region="A", model="M1", km=0, status="在途装车", recall=None):
    return dict(
        part_code=uid,
        recall_code=recall if recall is not None else f"R-{uid}",
        region=region,
        model=model,
        km=km,
        status=status,
    )


# ---------------------------------------------------------------------------
# status parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value,code",
    [
        ("在途装车", IN_SERVICE),
        ("剥落故障拆下", FAILURE),
        ("修程计划替换", REPLACEMENT),
        ("in_service", IN_SERVICE),
        ("failure", FAILURE),
        ("replacement", REPLACEMENT),
        ("FAIL", FAILURE),
        (0, IN_SERVICE),
        (1, FAILURE),
        (2, REPLACEMENT),
    ],
)
def test_parse_status(value, code):
    assert parse_status(value) == code


def test_parse_status_rejects_garbage():
    with pytest.raises(ValueError):
        parse_status("完蛋了")


def test_ledger_row_accepts_positional():
    r = LedgerRow.coerce(("P1", "R-1", "京局", "CR400AF", 500000, "在途装车"))
    assert r.part_code == "P1"
    assert r.region == "京局"
    assert r.km == 500000
    assert r.status == IN_SERVICE


def test_ledger_row_chinese_keys():
    r = LedgerRow.coerce(
        {"部件唯一码": "P9", "探伤追记号": "R-3", "局段": "沪局", "车型": "CRH",
         "走行公里": 123, "状态归类": "剥落故障拆下"}
    )
    assert r.part_uid == "P9"
    assert r.status == FAILURE


# ---------------------------------------------------------------------------
# retransmission / superseded-code removal
# ---------------------------------------------------------------------------
def test_retransmission_dropped():
    rows = [
        row("P1", km=100, status="在途装车"),
        row("P1", km=100, status="在途装车"),  # exact retransmission
    ]
    core = RetirementCore().ingest(rows)
    assert core.part_count("A", "M1") == 1
    assert core.duplicates_dropped == 1


def test_superseded_old_period_code_dropped():
    # the same physical part reported under an old recall code then a new one
    rows = [
        row("P1", km=200, status="在途装车", recall="R-2"),
        row("P1", km=200, status="在途装车", recall="R-10"),  # newer period
        row("P1", km=100, status="在途装车", recall="R-1"),   # stale, ignored
    ]
    core = RetirementCore().ingest(rows)
    assert core.part_count("A", "M1") == 1
    # the stored record must be the one from R-10
    rec = core._records[("A", "M1")]["P1"]
    assert rec[2] == 10


def test_duplicate_and_superseded_dont_change_result():
    base = [
        row("P1", km=100, status="剥落故障拆下"),
        row("P2", km=200, status="在途装车"),
        row("P3", km=300, status="修程计划替换"),
    ]
    noisy = base + [
        base[0],  # retransmission
        row("P1", km=100, status="剥落故障拆下", recall="R-1-x"),  # older period
    ]
    a = RetirementCore().ingest(base).shares_at("A", "M1", NODE)
    b = RetirementCore().ingest(noisy).shares_at("A", "M1", NODE)
    assert a.as_fractions() == b.as_fractions()


# ---------------------------------------------------------------------------
# three shares sum to one, monotonicity
# ---------------------------------------------------------------------------
def _random_cohort(seed, n=400):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        u = rng.random()
        status = (
            "在途装车" if u < 0.55 else ("剥落故障拆下" if u < 0.82 else "修程计划替换")
        )
        km = rng.randrange(0, 1_500_000)
        if status == "在途装车" and rng.random() < 0.6:
            km = rng.randrange(0, 1_400_000)
        out.append(row(f"P{i}", km=km, status=status, recall=f"R-{i}"))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_three_shares_sum_to_one(seed):
    core = RetirementCore().ingest(_random_cohort(seed))
    for node in range(0, 1_500_001, 50_000):
        for exact in (True, False):
            sh = core.shares_at("A", "M1", node, exact=exact)
            total = sh.failure + sh.replacement + sh.in_service
            assert total == 1, (seed, node, exact, total)


@pytest.mark.parametrize("seed", range(12))
def test_monotonic_no_reversal(seed):
    core = RetirementCore().ingest(_random_cohort(seed))
    prev_f = prev_r = Fraction(-1)
    prev_s = Fraction(2)
    for node in range(0, 1_500_001, 25_000):
        sh = core.shares_at("A", "M1", node, exact=True)
        assert sh.failure >= prev_f, (seed, node)
        assert sh.replacement >= prev_r, (seed, node)
        assert sh.in_service <= prev_s, (seed, node)
        prev_f, prev_r, prev_s = sh.failure, sh.replacement, sh.in_service


def test_monotonic_float_no_reversal():
    core = RetirementCore().ingest(_random_cohort(99, n=5000))
    prev_f = prev_r = -1.0
    prev_s = 2.0
    for node in range(0, 1_500_001, 20_000):
        sh = core.shares_at("A", "M1", node, exact=False)
        assert sh.failure >= prev_f
        assert sh.replacement >= prev_r
        assert sh.in_service <= prev_s
        prev_f, prev_r, prev_s = sh.failure, sh.replacement, sh.in_service


# ---------------------------------------------------------------------------
# degeneracy: no mid-stream censor, no replacement -> fails / total
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_fail,total", [(7, 20), (0, 10), (13, 13), (1, 1000)])
def test_degeneracy_exact(n_fail, total):
    rows = []
    for i in range(n_fail):
        rows.append(row(f"F{i}", km=500_000 + i, status="剥落故障拆下"))
    for i in range(total - n_fail):
        rows.append(row(f"S{i}", km=1_300_000 + i, status="在途装车"))
    core = RetirementCore().ingest(rows)
    for exact in (True, False, None):
        sh = core.shares_at("A", "M1", NODE, exact=exact)
        assert sh.failure == Fraction(n_fail, total), (exact, sh.failure)
        assert sh.replacement == 0
        assert sh.failure + sh.replacement + sh.in_service == 1


def test_degeneracy_large_cohort():
    rng = random.Random(4)
    rows = [
        row(f"F{i}", km=rng.randrange(1, NODE), status="剥落故障拆下")
        for i in range(3000)
    ]
    rows += [row(f"S{i}", km=1_300_000, status="在途装车") for i in range(27000)]
    core = RetirementCore().ingest(rows)
    sh = core.shares_at("A", "M1", NODE, exact=False)
    assert sh.failure == Fraction(3000, 30000)


# ---------------------------------------------------------------------------
# order / slice invariance
# ---------------------------------------------------------------------------
def test_order_invariance():
    rows = _random_cohort(7, n=800)
    a = RetirementCore().ingest(rows)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    b = RetirementCore().ingest(shuffled)
    for node in (100_000, 700_000, NODE, 1_400_000):
        assert a.shares_at("A", "M1", node, exact=True).as_fractions() == \
               b.shares_at("A", "M1", node, exact=True).as_fractions()


def test_slice_invariance():
    rows = _random_cohort(8, n=900)
    a = RetirementCore().ingest(rows)
    b = RetirementCore()
    for chunk in (rows[:100], rows[100:400], rows[400:401], rows[401:]):
        b.ingest(chunk)
    for node in (0, 300_000, NODE):
        assert a.shares_at("A", "M1", node, exact=True).as_fractions() == \
               b.shares_at("A", "M1", node, exact=True).as_fractions()


# ---------------------------------------------------------------------------
# exact rational arithmetic ("分数精确算例")
# ---------------------------------------------------------------------------
def test_exact_fraction_values():
    rows = [
        row("F1", km=100, status="剥落故障拆下"),
        row("R1", km=200, status="修程计划替换"),
        row("S1", km=1_300_000, status="在途装车"),
        row("S2", km=1_300_000, status="在途装车"),
    ]
    core = RetirementCore().ingest(rows)
    sh = core.shares_at("A", "M1", NODE, exact=True)
    assert isinstance(sh.failure, Fraction)
    # risk sets: t=100 n=4 -> c1=1/4, S=3/4; t=200 n=3 -> c2=3/4*1/3=1/4, S=1/2
    assert sh.failure == Fraction(1, 4)
    assert sh.replacement == Fraction(1, 4)
    assert sh.in_service == Fraction(1, 2)


def test_exact_and_float_agree():
    rows = _random_cohort(15, n=500)
    core = RetirementCore().ingest(rows)
    for node in range(0, 1_500_001, 100_000):
        ex = core.shares_at("A", "M1", node, exact=True).as_floats()
        fl = core.shares_at("A", "M1", node, exact=False).as_floats()
        for a, b in zip(ex, fl):
            assert abs(a - b) < 1e-9


# ---------------------------------------------------------------------------
# legacy bug reproduction
# ---------------------------------------------------------------------------
def _inflation_fixture():
    """A cohort where the legacy program inflates the peeling share > 50 %."""
    rows = []
    # many good planned replacements early
    for i in range(200):
        rows.append(row(f"R{i}", km=300_000 + i, status="修程计划替换"))
    # failures
    for i in range(40):
        rows.append(row(f"F{i}", km=600_000 + i, status="剥落故障拆下"))
    # in-transit / survivors
    for i in range(300):
        rows.append(row(f"S{i}", km=1_300_000 + i, status="在途装车"))
    return rows


def test_legacy_replacement_as_censor_inflates_over_half():
    rows = _inflation_fixture()
    core = RetirementCore().ingest(rows)
    correct = core.shares_at("A", "M1", NODE, exact=True).failure
    legacy = legacy_failure_share(rows, NODE, mode="replacement_as_censor")
    assert correct > 0
    assert legacy > correct
    inflation = Fraction(legacy) / Fraction(correct) - 1
    assert inflation > Fraction(1, 2), inflation


def test_legacy_drop_in_transit_differs_from_correct():
    rows = _inflation_fixture()
    # add genuinely in-transit in-service parts below the node; the buggy
    # shortcut discards them instead of censoring them, which changes the
    # answer relative to the competing-risks estimate.
    for i in range(300):
        rows.append(row(f"T{i}", km=400_000 + i, status="在途装车"))
    core = RetirementCore().ingest(rows)
    correct = core.shares_at("A", "M1", NODE, exact=True).failure
    legacy = legacy_failure_share(rows, NODE, mode="drop_in_transit")
    assert legacy != correct


def test_mixed_legacy_inflates():
    rows = _inflation_fixture()
    core = RetirementCore().ingest(rows)
    correct = core.shares_at("A", "M1", NODE, exact=True).failure
    mixed = mixed_legacy_failure_share(rows, NODE)
    assert mixed > correct


# ---------------------------------------------------------------------------
# single recall update is cheap and behaves
# ---------------------------------------------------------------------------
def test_update_recall_latest_wins():
    core = RetirementCore().ingest([row("P1", km=100, status="在途装车", recall="R-1")])
    changed = core.update_recall(row("P1", km=900, status="剥落故障拆下", recall="R-2"))
    assert changed is True
    rec = core._records[("A", "M1")]["P1"]
    assert rec[0] == 900 and rec[1] == FAILURE
    # an older code must not change state
    changed = core.update_recall(row("P1", km=50, status="在途装车", recall="R-0"))
    assert changed is False
    rec = core._records[("A", "M1")]["P1"]
    assert rec[0] == 900 and rec[1] == FAILURE


def test_update_recall_invalidates_curve_cache():
    core = RetirementCore().ingest(_random_cohort(3, n=100))
    before = core.shares_at("A", "M1", NODE, exact=True).failure
    # flip an in-service part into a failure
    target = None
    for uid, rec in core._records[("A", "M1")].items():
        if rec[1] == IN_SERVICE and rec[0] < NODE:
            target = uid
            break
    if target is not None:
        core.update_recall(row(target, km=550_000, status="剥落故障拆下", recall="R-999"))
        after = core.shares_at("A", "M1", NODE, exact=True).failure
        assert after >= before


def test_empty_group_is_trivial():
    core = RetirementCore()
    sh = core.shares_at("none", "none", NODE)
    assert (float(sh.failure), float(sh.replacement), float(sh.in_service)) == (0.0, 0.0, 1.0)
