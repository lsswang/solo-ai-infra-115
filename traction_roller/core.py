"""Cumulative-retirement analysis core (牵引滚柱累积退服研判核心).

Ingests ledger rows, removes retransmissions and superseded (old-period)
codes, and answers -- for any ``(region, model)`` cohort and any odometer node
``T`` -- the three competing shares required by the spec:

* ``failure``     -- 剥落退服占比, peeling-failure cumulative incidence.
* ``replacement`` -- 修程替换占比, planned-replacement cumulative incidence.
* ``in_service``  -- 完好在役占比, still-in-service survival share.

Estimator
---------
Aalen-Johansen cumulative incidence for a competing-risks model with two event
types (failure, replacement) and right censoring (a component still fitted at
its current odometer reading).  With ``S`` the overall event-free survival and
``n(t)`` the risk set at ``t``,

    C_fail(T)  = sum_{t<=T} S(t-) * d_fail(t) / n(t)
    C_repl(T)  = sum_{t<=T} S(t-) * d_repl(t) / n(t)
    S_all(T)   = prod_{t<=T} (n(t) - d(t)) / n(t)   = in-service share

so the three shares sum to one exactly, both cumulative-incidence curves are
non-decreasing, and the in-service share is non-increasing.

Why the legacy numbers were inflated
------------------------------------
The old program either (1) discarded in-service rows whose odometer had not
reached ``T`` (``drop_in_transit``), or (2) treated a planned replacement as a
loss to follow-up (``replacement_as_censor``).  Both shrink the risk set
without crediting parts that left service *intact*, so the failure count is
divided by too small a denominator.  ``legacy_failure_share`` reproduces this.

Performance route
-----------------
Route 2 from the spec: only the current record per component is stored (one
small list per component).  A recall follow-up is an O(1) dict rewrite, well
under 1 ms.  Curves are built on demand.

Numerical policy
----------------
* Small cohorts (at/below ``EXACT_COHORT_LIMIT`` parts) are answered with exact
  ``Fraction`` arithmetic by default -- the "分数精确算例".
* Large cohorts use a float curve whose ``in_service`` share is stored as the
  bit-exact complement ``1 - (c1 + c2)``; the triple then sums to exactly
  ``1.0`` and stays monotone.
* Cohorts with **neither mid-stream censoring nor planned replacement** at the
  queried node always degenerate to ``#failures / #parts`` exactly, at any
  size (spec requirement).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from fractions import Fraction
from math import inf
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .model import (
    FAILURE,
    IN_SERVICE,
    REPLACEMENT,
    LedgerRow,
)

#: Default assessment node: 1.2 million kilometres (百廿万公里).
DEFAULT_NODE = 1_200_000

#: Cohorts at/below this size (parts) get exact answers by default -- the
#: "分数精确算例".  Larger cohorts default to the float curve for speed; exact
#: values remain available via ``exact=True``.
EXACT_COHORT_LIMIT = 2000


# ---------------------------------------------------------------------------
# Result objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Shares:
    """The three competing shares at a single odometer node.

    The triple sums exactly to one.  Values are ``Fraction`` when ``exact`` is
    true and ``float`` otherwise (a degeneracy answer is always exact).
    """

    failure: Any
    replacement: Any
    in_service: Any
    node: int
    exact: bool = False

    @property
    def failure_share(self) -> Any:
        return self.failure

    @property
    def replacement_share(self) -> Any:
        return self.replacement

    @property
    def in_service_share(self) -> Any:
        return self.in_service

    @property
    def peeling_share(self) -> Any:
        return self.failure

    def as_floats(self) -> Tuple[float, float, float]:
        return (float(self.failure), float(self.replacement), float(self.in_service))

    def as_fractions(self) -> Tuple[Fraction, Fraction, Fraction]:
        if self.exact:
            return (self.failure, self.replacement, self.in_service)
        return (Fraction(self.failure), Fraction(self.replacement), Fraction(self.in_service))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "failure": self.failure,
            "replacement": self.replacement,
            "in_service": self.in_service,
            "node": self.node,
            "exact": self.exact,
        }

    def snapshot(self) -> "Shares":
        """Return this triple as an exact rational snapshot (for vouchers)."""
        if self.exact:
            return self
        f, r, s = self.as_fractions()
        return Shares(f, r, s, self.node, True)

    def __iter__(self):
        return iter((self.failure, self.replacement, self.in_service))


@dataclass(frozen=True)
class Publication:
    """A share snapshot published by the core for the allocation desk."""

    region: str
    model: str
    node: int
    failure: Any
    code: int


# ---------------------------------------------------------------------------
# Per-group cumulative-incidence curve
# ---------------------------------------------------------------------------
class _GroupCurve:
    """Cumulative-incidence arrays for one cohort, queryable at any node."""

    __slots__ = (
        "n_total",
        "all_km",
        "ev_times",
        "ev_c1",
        "ev_c2",
        "ev_s",
        "d1",
        "d2",
        "n_at_list",
        "cum_fail",
        "censor_min",
        "repl_min",
        "has_replacement",
        "_exact_done",
        "_ex_c1",
        "_ex_c2",
        "_ex_s",
    )

    def __init__(self, n_total: int) -> None:
        self.n_total = n_total
        self.all_km: List[int] = []
        self.ev_times: List[int] = []
        self.ev_c1: List[float] = []
        self.ev_c2: List[float] = []
        self.ev_s: List[float] = []
        self.d1: List[int] = []
        self.d2: List[int] = []
        self.n_at_list: List[int] = []
        self.cum_fail: List[int] = []
        self.censor_min: int = inf  # min km among in-service parts
        self.repl_min: int = inf    # min km among replacement events
        self.has_replacement: bool = False
        # incremental exact prefix state (j events consumed so far)
        self._exact_done: int = 0
        self._ex_c1: List[Fraction] = []
        self._ex_c2: List[Fraction] = []
        self._ex_s: List[Fraction] = []

    # -- helpers -------------------------------------------------------
    def _event_index(self, node: int) -> int:
        return bisect.bisect_right(self.ev_times, node) - 1

    def _degenerate(self, node: int) -> bool:
        """True when no mid-stream censor and no replacement at/below node."""
        return self.censor_min >= node and self.repl_min > node

    # -- public queries ------------------------------------------------
    def shares_at(self, node: int, exact: bool) -> Shares:
        if not self.ev_times:
            return _trivial(node, exact)
        if self._degenerate(node):
            return self._degenerate_shares(node)
        idx = self._event_index(node)
        if idx < 0:
            return _trivial(node, exact)
        if exact:
            return self._exact_shares(node, idx)
        return Shares(self.ev_c1[idx], self.ev_c2[idx], self.ev_s[idx], node, False)

    def _degenerate_shares(self, node: int) -> Shares:
        # Only failures up to node, no rival events / censoring before them:
        # failure share == cumulative failures / total parts, exactly.
        idx = self._event_index(node)
        fails = self.cum_fail[idx] if idx >= 0 else 0
        fail = Fraction(fails, self.n_total) if self.n_total else Fraction(0)
        return Shares(fail, Fraction(0), Fraction(1) - fail, node, True)

    def _exact_shares(self, node: int, idx: int) -> Shares:
        done = self._exact_done
        ex_c1 = self._ex_c1
        ex_c2 = self._ex_c2
        ex_s = self._ex_s
        if idx >= done:
            s = ex_s[-1] if ex_s else Fraction(1)
            c1 = ex_c1[-1] if ex_c1 else Fraction(0)
            c2 = ex_c2[-1] if ex_c2 else Fraction(0)
            d1 = self.d1
            d2 = self.d2
            n_at_list = self.n_at_list
            for j in range(done, idx + 1):
                n_at = n_at_list[j]
                d1j = d1[j]
                d2j = d2[j]
                c1 += s * Fraction(d1j, n_at)
                c2 += s * Fraction(d2j, n_at)
                s *= Fraction(n_at - d1j - d2j, n_at)
                ex_c1.append(c1)
                ex_c2.append(c2)
                ex_s.append(s)
            self._exact_done = idx + 1
        return Shares(ex_c1[idx], ex_c2[idx], ex_s[idx], node, True)


def _trivial(node: int, exact: bool) -> Shares:
    return Shares(Fraction(0), Fraction(0), Fraction(1), node, True) if exact else Shares(
        0.0, 0.0, 1.0, node, False
    )


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------
class RetirementCore:
    """In-memory ledger store plus the cumulative-retirement estimator."""

    def __init__(self, exact: Optional[bool] = None) -> None:
        # group -> {uid: [km, status, vkey, recall_code_tail]}
        self._records: Dict[Tuple[str, str], Dict[str, list]] = {}
        self._version = 0
        self._curve_cache: Dict[Tuple[str, str], Tuple[int, _GroupCurve]] = {}
        self._pub_code: Dict[Tuple[str, str], int] = {}
        self._code_seq = 0
        self._exact_default = exact

        self.rows_ingested = 0
        self.duplicates_dropped = 0
        self.superseded_dropped = 0

    # ------------------------------------------------------------------
    # ingest
    # ------------------------------------------------------------------
    @staticmethod
    def _record_of(row: LedgerRow) -> list:
        vkey, tail = row.version_key
        return [row.km, row.status, vkey, tail]

    @staticmethod
    def _is_newer(candidate: list, existing: list) -> bool:
        """Deterministic total order deciding the latest valid record."""
        if candidate[2] != existing[2]:
            return candidate[2] > existing[2]
        if candidate[3] != existing[3]:
            return candidate[3] > existing[3]
        if candidate[0] != existing[0]:
            return candidate[0] > existing[0]
        return candidate[1] > existing[1]

    def _add_row(self, row: LedgerRow) -> None:
        self.rows_ingested += 1
        group = row.group
        bucket = self._records.get(group)
        if bucket is None:
            bucket = {}
            self._records[group] = bucket
        uid = row.part_uid
        candidate = self._record_of(row)
        existing = bucket.get(uid)
        if existing is None:
            bucket[uid] = candidate
        elif existing == candidate:
            self.duplicates_dropped += 1
        elif self._is_newer(candidate, existing):
            bucket[uid] = candidate
            self.superseded_dropped += 1
        else:
            self.superseded_dropped += 1

    def ingest(self, rows: Iterable[Any]) -> "RetirementCore":
        """Ingest an iterable of ledger rows (mapping, tuple or ``LedgerRow``)."""
        add = self._add_row
        changed = False
        for raw in rows:
            add(LedgerRow.coerce(raw))
            changed = True
        if changed:
            self._version += 1
        return self

    def add(self, row: Any) -> "RetirementCore":
        """Ingest a single row (convenience wrapper)."""
        self._add_row(LedgerRow.coerce(row))
        self._version += 1
        return self

    def update_recall(self, row: Any) -> bool:
        """Apply one inspection-recall follow-up (探伤追记).

        Returns ``True`` if the stored state changed.  O(1); no cohort
        recomputation, so a single follow-up is far under the 1 ms budget.
        """
        parsed = LedgerRow.coerce(row)
        group = parsed.group
        bucket = self._records.get(group)
        uid = parsed.part_uid
        candidate = self._record_of(parsed)
        if bucket is None:
            self._records[group] = {uid: candidate}
            self.rows_ingested += 1
            self._version += 1
            return True
        existing = bucket.get(uid)
        if existing == candidate:
            self.duplicates_dropped += 1
            return False
        if existing is None or self._is_newer(candidate, existing):
            bucket[uid] = candidate
            if existing is not None:
                self.superseded_dropped += 1
            else:
                self.rows_ingested += 1
            self._version += 1
            return True
        # older code than we already hold -> ignore, leave state untouched
        self.superseded_dropped += 1
        return False

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def groups(self) -> List[Tuple[str, str]]:
        return list(self._records.keys())

    def part_count(self, region: str, model: str) -> int:
        return len(self._records.get((region, model), ()))

    def status_counts(self, region: str, model: str) -> Dict[str, int]:
        counts = {"in_service": 0, "failure": 0, "replacement": 0}
        for rec in self._records.get((region, model), {}).values():
            status = rec[1]
            if status == FAILURE:
                counts["failure"] += 1
            elif status == REPLACEMENT:
                counts["replacement"] += 1
            else:
                counts["in_service"] += 1
        return counts

    # ------------------------------------------------------------------
    # curve construction
    # ------------------------------------------------------------------
    def _build_curve(self, region: str, model: str) -> _GroupCurve:
        bucket = self._records.get((region, model))
        curve = _GroupCurve(len(bucket) if bucket else 0)
        if not bucket:
            return curve
        n_total = curve.n_total

        all_km: List[int] = []
        ev: Dict[int, List[int]] = {}
        censor_min = inf
        repl_min = inf
        has_repl = False
        for rec in bucket.values():
            km = rec[0]
            status = rec[1]
            all_km.append(km)
            if status == IN_SERVICE:
                if km < censor_min:
                    censor_min = km
            elif status == FAILURE:
                slot = ev.get(km)
                if slot is None:
                    ev[km] = [1, 0]
                else:
                    slot[0] += 1
            else:  # REPLACEMENT
                has_repl = True
                if km < repl_min:
                    repl_min = km
                slot = ev.get(km)
                if slot is None:
                    ev[km] = [0, 1]
                else:
                    slot[1] += 1
        curve.censor_min = censor_min
        curve.repl_min = repl_min
        curve.has_replacement = has_repl

        all_km.sort()
        curve.all_km = all_km
        ev_sorted = sorted(ev.items())

        cum = 0
        s = 1.0
        c1 = 0.0
        c2 = 0.0
        for t, (d1, d2) in ev_sorted:
            n_at = n_total - bisect.bisect_left(all_km, t)
            if n_at <= 0:
                cum += d1
                continue
            d = d1 + d2
            c1 += s * (d1 / n_at)
            c2 += s * (d2 / n_at)
            curve.ev_times.append(t)
            curve.ev_c1.append(c1)
            curve.ev_c2.append(c2)
            curve.ev_s.append(1.0 - (c1 + c2))  # bit-exact complement
            curve.d1.append(d1)
            curve.d2.append(d2)
            curve.n_at_list.append(n_at)
            cum += d1
            curve.cum_fail.append(cum)
            s *= 1.0 - d / n_at
        return curve

    # ------------------------------------------------------------------
    # query
    # ------------------------------------------------------------------
    def curve(self, region: str, model: str) -> _GroupCurve:
        group = (region, model)
        cached = self._curve_cache.get(group)
        if cached is not None and cached[0] == self._version:
            return cached[1]
        curve = self._build_curve(region, model)
        self._curve_cache[group] = (self._version, curve)
        return curve

    def _resolve_exact(self, exact: Optional[bool], curve: _GroupCurve) -> bool:
        if exact is not None:
            return exact
        if self._exact_default is not None:
            return self._exact_default
        return curve.n_total <= EXACT_COHORT_LIMIT

    def shares_at(
        self,
        region: str,
        model: str,
        node: int = DEFAULT_NODE,
        exact: Optional[bool] = None,
    ) -> Shares:
        """Return the three competing shares at ``node`` km.

        ``exact=None`` (default) auto-selects exact rational arithmetic for
        small cohorts and floats for large ones; degeneracy answers are exact
        at any size.  The triple always sums exactly to one.
        """
        if node < 0:
            raise ValueError("node must be non-negative")
        curve = self.curve(region, model)
        return curve.shares_at(node, self._resolve_exact(exact, curve))

    # aliases --------------------------------------------------------------
    ingest_rows = ingest
    add_rows = ingest
    feed = ingest

    def analyze(self, region: str, model: str, node: int = DEFAULT_NODE,
                exact: Optional[bool] = None) -> Shares:
        return self.shares_at(region, model, node, exact)

    shares = shares_at
    query = shares_at

    def failure_share(self, region: str, model: str, node: int = DEFAULT_NODE,
                      exact: Optional[bool] = None) -> Any:
        return self.shares_at(region, model, node, exact).failure

    def curve_points(self, region: str, model: str, nodes: Iterable[int],
                     exact: Optional[bool] = None) -> List[Shares]:
        curve = self.curve(region, model)
        use_exact = self._resolve_exact(exact, curve)
        return [curve.shares_at(n, use_exact) for n in nodes]

    # ------------------------------------------------------------------
    # publication to the allocation desk
    # ------------------------------------------------------------------
    def publish(self, region: str, model: str, node: int = DEFAULT_NODE) -> Publication:
        """Publish the current peeling share at ``node`` with a fresh code."""
        shares = self.shares_at(region, model, node)
        self._code_seq += 1
        code = self._code_seq
        self._pub_code[(region, model)] = code
        return Publication(
            region=region,
            model=model,
            node=node,
            failure=shares.failure,
            code=code,
        )


# ---------------------------------------------------------------------------
# Legacy (buggy) estimators, kept so the inflation can be reproduced
# ---------------------------------------------------------------------------
def legacy_failure_share(
    rows: Iterable[Any],
    node: int = DEFAULT_NODE,
    mode: str = "drop_in_transit",
) -> Fraction:
    """Reproduce the old program's inflated peeling share.

    ``mode='drop_in_transit'``
        Discard in-service rows below ``node`` instead of censoring them.
    ``mode='replacement_as_censor'``
        Treat planned replacements as loss to follow-up in a plain
        Kaplan-Meier failure curve (fails are events, everything else is
        censoring).
    """
    parts = [LedgerRow.coerce(r) for r in rows]
    if not parts:
        return Fraction(0)
    if mode == "drop_in_transit":
        matured = [p for p in parts if p.status != IN_SERVICE or p.km >= node]
        fails = sum(1 for p in matured if p.status == FAILURE and p.km <= node)
        if not matured:
            return Fraction(0)
        return Fraction(fails, len(matured))
    if mode == "replacement_as_censor":
        all_km = sorted(p.km for p in parts)
        fail_at: Dict[int, int] = {}
        for p in parts:
            if p.status == FAILURE and p.km <= node:
                fail_at[p.km] = fail_at.get(p.km, 0) + 1
        n_total = len(all_km)
        s = Fraction(1)
        for t in sorted(fail_at):
            n_at = n_total - bisect.bisect_left(all_km, t)
            if n_at <= 0:
                continue
            d = fail_at[t]
            s *= Fraction(n_at - d, n_at)
        return 1 - s
    raise ValueError(f"unknown legacy mode: {mode!r}")


def mixed_legacy_failure_share(rows: Iterable[Any], node: int = DEFAULT_NODE) -> Fraction:
    """Worst case of both legacy bugs combined."""
    parts = [
        p for p in (LedgerRow.coerce(r) for r in rows)
        if p.status != IN_SERVICE or p.km >= node
    ]
    return legacy_failure_share(parts, node, mode="replacement_as_censor")


# ---------------------------------------------------------------------------
# Module-level convenience helpers
# ---------------------------------------------------------------------------
def analyze(
    rows: Iterable[Any],
    region: str,
    model: str,
    node: int = DEFAULT_NODE,
    exact: Optional[bool] = None,
) -> Shares:
    """One-shot ingest + query for a single ``(region, model)`` cohort."""
    return RetirementCore().ingest(rows).shares_at(region, model, node, exact)


def shares_for(
    rows: Iterable[Any],
    region: str,
    model: str,
    node: int = DEFAULT_NODE,
    exact: Optional[bool] = None,
) -> Shares:
    """Alias of :func:`analyze`."""
    return analyze(rows, region, model, node, exact)
