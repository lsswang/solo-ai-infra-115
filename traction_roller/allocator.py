"""Spare-parts allocation desk (备件调配台).

The desk consumes the peeling-share *publications* emitted by
:class:`traction_roller.core.RetirementCore` and decides what procurement
action to sign.  It owns two gates of its own:

* ``blocked``      -- 跨局调运封锁开关 (cross-bureau transfer blockade).
* ``bonded_stock`` -- 保税仓现货余量 (bonded-warehouse spot stock, in sets).

Decision rules
--------------
For a ``(region, model)`` cohort whose published 1.2M-km peeling share is
``p``:

* ``p <= 0.12``  -> ``常规留底`` (baseline reserve; no extra procurement).
* ``p >  0.12``  -> the cohort has crossed the red line:
    - if the cross-bureau transfer is *blocked* -> ``调运封锁搁置``
      (blocked hold),
    - else if bonded spot stock is below the 16-set safety level ->
      ``保税仓告急待调`` (bonded emergency, awaiting transfer),
    - else -> ``批量增补`` (bulk replenishment).

Gate precedence when both blockade and stock shortage apply is
``blockade > stock shortage > replenish``.

Other guarantees
----------------
* A publication carrying a **stale calculation code** changes nothing
  ("错用旧代号滞留原态"): the state is left exactly as it was.
* Every signed decision is written to an **immutable receipt** keyed by a
  voucher number (凭单号).  Re-checking a voucher returns the *same* share
  snapshot and approval conclusion it held the instant it was issued; it can
  never be rewritten ("旧凭据只读防改").
* Each region is evaluated independently, so a neighbouring region that is
  neither blocked nor short of stock still signs ``批量增补`` normally when it
  is over the line.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from .core import Shares

# ---------------------------------------------------------------------------
# Decision vocabulary
# ---------------------------------------------------------------------------
BASELINE = "常规留底"
REPLENISH = "批量增补"
BLOCKED = "调运封锁搁置"
BONDED_SHORT = "保税仓告急待调"

DECISION_NAMES = {
    "baseline": BASELINE,
    "replenish": REPLENISH,
    "blocked": BLOCKED,
    "bonded_short": BONDED_SHORT,
}

#: Default red line: 12 % (百分之十二).
DEFAULT_RED_LINE = Fraction(12, 100)
#: Default bonded-warehouse safety level: 16 sets (十六套).
DEFAULT_SAFETY_STOCK = 16
#: Default assessment node.
DEFAULT_NODE = 1_200_000


@dataclass(frozen=True)
class Receipt:
    """An immutable allocation voucher (调配凭据)."""

    voucher_no: int
    region: str
    model: str
    code: int
    node: int
    #: Share snapshot frozen at the instant of issue.
    failure_share: Any
    replacement_share: Any
    in_service_share: Any
    #: Which line was crossed / what triggered the decision.
    over_line: bool
    blocked: bool
    bonded_stock: int
    #: The signed conclusion.
    decision: str
    decision_name: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "voucher_no": self.voucher_no,
            "region": self.region,
            "model": self.model,
            "code": self.code,
            "node": self.node,
            "failure_share": self.failure_share,
            "replacement_share": self.replacement_share,
            "in_service_share": self.in_service_share,
            "over_line": self.over_line,
            "blocked": self.blocked,
            "bonded_stock": self.bonded_stock,
            "decision": self.decision,
            "decision_name": self.decision_name,
        }


@dataclass
class _RegionState:
    blocked: bool = False
    bonded_stock: int = DEFAULT_SAFETY_STOCK
    last_code: int = -1
    last_share: Optional[Any] = None
    last_node: int = DEFAULT_NODE
    current: Optional[Receipt] = None


def _as_fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        return Fraction(value)
    return Fraction(value)


class AllocationDesk:
    """Procurement allocation desk backed by core publications."""

    def __init__(
        self,
        red_line: Any = DEFAULT_RED_LINE,
        safety_stock: int = DEFAULT_SAFETY_STOCK,
        node: int = DEFAULT_NODE,
    ) -> None:
        self.red_line = _as_fraction(red_line)
        if safety_stock < 0:
            raise ValueError("safety_stock must be non-negative")
        self.safety_stock = int(safety_stock)
        self.node = int(node)

        self._regions: Dict[Tuple[str, str], _RegionState] = {}
        self._receipts: Dict[int, Receipt] = {}
        self._seq = itertools.count(1)

    # ------------------------------------------------------------------
    # gate configuration
    # ------------------------------------------------------------------
    def _state(self, region: str, model: str) -> _RegionState:
        key = (region, model)
        st = self._regions.get(key)
        if st is None:
            st = _RegionState(bonded_stock=self.safety_stock, last_node=self.node)
            self._regions[key] = st
        return st

    def set_blockade(self, region: str, model: str, blocked: bool = True) -> None:
        """Toggle the cross-bureau transfer blockade for a cohort."""
        self._state(region, model).blocked = bool(blocked)

    def set_bonded_stock(self, region: str, model: str, sets: int) -> None:
        """Set the bonded-warehouse spot stock for a cohort."""
        if sets < 0:
            raise ValueError("bonded stock cannot be negative")
        self._state(region, model).bonded_stock = int(sets)

    def get_blockade(self, region: str, model: str) -> bool:
        return self._state(region, model).blocked

    def get_bonded_stock(self, region: str, model: str) -> int:
        return self._state(region, model).bonded_stock

    # ------------------------------------------------------------------
    # decision rule
    # ------------------------------------------------------------------
    def _decide(self, over_line: bool, blocked: bool, stock: int) -> str:
        if not over_line:
            return "baseline"
        if blocked:
            return "blocked"
        if stock < self.safety_stock:
            return "bonded_short"
        return "replenish"

    def _make_receipt(
        self,
        region: str,
        model: str,
        code: int,
        share: Any,
        over_line: bool,
        blocked: bool,
        stock: int,
        replacement_share: Any = None,
        in_service_share: Any = None,
        node: Optional[int] = None,
    ) -> Receipt:
        decision = self._decide(over_line, blocked, stock)
        # Freeze the share triple exactly as it stood at issue time.
        if isinstance(share, Shares):
            fail_s, repl_s, ins_s = share.failure, share.replacement, share.in_service
            node = share.node
        else:
            fail_s = share
            repl_s = replacement_share
            ins_s = in_service_share
            node = self.node if node is None else node
        return Receipt(
            voucher_no=next(self._seq),
            region=region,
            model=model,
            code=code,
            node=node,
            failure_share=fail_s,
            replacement_share=repl_s,
            in_service_share=ins_s,
            over_line=over_line,
            blocked=blocked,
            bonded_stock=stock,
            decision=decision,
            decision_name=DECISION_NAMES[decision],
        )

    # ------------------------------------------------------------------
    # consuming core publications
    # ------------------------------------------------------------------
    def apply(
        self,
        publication: Any = None,
        *,
        region: Optional[str] = None,
        model: Optional[str] = None,
        share: Any = None,
        code: Optional[int] = None,
        replacement_share: Any = None,
        in_service_share: Any = None,
        node: Optional[int] = None,
    ) -> Receipt:
        """Apply a core publication and sign a decision.

        Accepts a :class:`~traction_roller.core.Publication` object, a
        :class:`~traction_roller.core.Shares` triple, or explicit keyword
        arguments.  A publication whose calculation code is *not newer* than
        the last applied code is stale: it is ignored and the current receipt
        (or a baseline placeholder) is returned unchanged.  Gate changes are
        applied through :meth:`reapply`, which reuses the current measurement.
        """
        if isinstance(publication, Shares):
            share = publication.failure
            replacement_share = publication.replacement
            in_service_share = publication.in_service
            node = publication.node if node is None else node
        elif publication is not None:
            region = publication.region
            model = publication.model
            share = publication.failure
            code = publication.code
            node = getattr(publication, "node", self.node)
        if region is None or model is None:
            raise ValueError("publication needs region and model")
        if code is None:
            raise ValueError("publication needs a calculation code")
        if node is None:
            node = self.node

        st = self._state(region, model)

        # ---- stale / repeated calculation code: leave state untouched -----
        if code <= st.last_code:
            if st.current is not None:
                return st.current
            return self._make_receipt(
                region, model, code, share if share is not None else 0,
                over_line=False, blocked=st.blocked, stock=st.bonded_stock,
            )

        # ---- fresh publication -------------------------------------------
        st.last_code = code
        st.last_node = node
        st.last_share = share
        over_line = _as_fraction(share) > self.red_line
        receipt = self._make_receipt(
            region, model, code, share,
            over_line=over_line, blocked=st.blocked, stock=st.bonded_stock,
            replacement_share=replacement_share, in_service_share=in_service_share,
            node=node,
        )
        st.current = receipt
        self._receipts[receipt.voucher_no] = receipt
        return receipt

    # A convenience that recomputes from the core for a cohort and applies it.
    def evaluate(
        self,
        core: Any,
        region: str,
        model: str,
        node: Optional[int] = None,
    ) -> Receipt:
        node = self.node if node is None else node
        pub = core.publish(region, model, node)
        return self.apply(pub)

    ingest = evaluate
    consume = evaluate
    decide = evaluate

    # ------------------------------------------------------------------
    # gate changes re-evaluate an existing (over-line) state
    # ------------------------------------------------------------------
    def reapply(self, region: str, model: str) -> Receipt:
        """Re-evaluate the last publication against the current gate state.

        Used after toggling a gate.  If no publication has been applied yet the
        cohort stays at baseline.
        """
        st = self._state(region, model)
        if st.current is None or st.last_share is None:
            return self._make_receipt(
                region, model, st.last_code, 0,
                over_line=False, blocked=st.blocked, stock=st.bonded_stock,
            )
        over_line = _as_fraction(st.last_share) > self.red_line
        # Reuse the same calculation code (this is a gate change, not a new
        # measurement) but issue a distinct voucher capturing the new gates.
        receipt = self._make_receipt(
            region, model, st.last_code,
            Shares(
                failure=st.current.failure_share,
                replacement=st.current.replacement_share,
                in_service=st.current.in_service_share,
                node=st.last_node,
                exact=isinstance(st.current.failure_share, Fraction),
            ),
            over_line=over_line, blocked=st.blocked, stock=st.bonded_stock,
        )
        st.current = receipt
        self._receipts[receipt.voucher_no] = receipt
        return receipt

    def toggle_blockade(self, region: str, model: str, blocked: bool = True) -> Receipt:
        self.set_blockade(region, model, blocked)
        return self.reapply(region, model)

    def set_stock_and_reapply(self, region: str, model: str, sets: int) -> Receipt:
        self.set_bonded_stock(region, model, sets)
        return self.reapply(region, model)

    # ------------------------------------------------------------------
    # receipts
    # ------------------------------------------------------------------
    def get_receipt(self, voucher_no: int) -> Receipt:
        """Fetch a signed voucher (read-only; the object is frozen)."""
        try:
            return self._receipts[voucher_no]
        except KeyError:
            raise KeyError(f"未知凭单号: {voucher_no}") from None

    def receipts(self) -> Mapping[int, Receipt]:
        """Return a read-only view of every issued voucher."""
        return MappingProxyType(self._receipts)

    def current(self, region: str, model: str) -> Optional[Receipt]:
        return self._state(region, model).current

    def current_decision(self, region: str, model: str) -> str:
        receipt = self._state(region, model).current
        if receipt is None:
            return "baseline"
        return receipt.decision
