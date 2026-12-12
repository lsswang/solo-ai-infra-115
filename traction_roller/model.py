"""Core data model for the traction-roller cumulative-retirement analysis.

A ledger row describes one traction-motor roller bearing component
(牵引电机滚柱部件 / 轴箱滚柱).  The fields are:

    part_code    部件唯一码  -- the stable unique code of the physical
                                component.  It is the de-duplication identity.
    recall_code  探伤追记号  -- inspection / recall identifier.  Its trailing
                                number orders successive recalls of the same
                                component (the "period").
    region       局段        -- depot / railway-bureau segment.
    model        车型        -- rolling-stock model.
    km           走行公里    -- odometer reading at the recorded event.
    status       状态归类    -- one of the three states below.

Three terminal states drive the competing-risks estimator:

    IN_SERVICE  在途装车        still fitted, right-censored at ``km``.
    FAILURE     剥落故障拆下    peeling / spalling failure, event type 1.
    REPLACEMENT 修程计划替换    planned replacement pulled intact at level-4/5
                                maintenance, event type 2.  Not a failure.

The historical bug conflated ``REPLACEMENT`` either with loss-to-follow-up
(censoring) or simply discarded in-service rows; both shrink the risk set
without crediting the parts that left service *intact*, inflating the peeling
share.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

# ---------------------------------------------------------------------------
# Status constants (integer codes keep the working set small)
# ---------------------------------------------------------------------------
IN_SERVICE = 0
FAILURE = 1
REPLACEMENT = 2

STATUS_NAMES = {
    IN_SERVICE: "在途装车",
    FAILURE: "剥落故障拆下",
    REPLACEMENT: "修程计划替换",
}

#: Canonical positional order for tuple/list ledger rows.
POSITIONAL_FIELDS = ("part_code", "recall_code", "region", "model", "km", "status")

#: Every accepted spelling for each terminal state.  Matching is done after
#: ``str.strip().lower()`` so callers may pass Chinese, English or short codes.
_STATUS_SYNONYMS = {
    IN_SERVICE: {
        "在途装车", "在途", "装车", "在役", "完好", "在途在役", "在途装车件",
        "in_service", "inservice", "in-service", "in", "insv", "active",
        "running", "0",
    },
    FAILURE: {
        "剥落故障拆下", "剥落", "故障拆下", "剥落退服", "故障", "剥落故障", "失联",
        "peeling", "peel", "failure", "fail", "failed", "spalling",
        "spall", "1",
    },
    REPLACEMENT: {
        "修程计划替换", "修程替换", "计划替换", "替换", "修程", "计划修", "主动更换",
        "replacement", "replace", "repl", "replaced", "planned",
        "planned_replacement", "scheduled", "2",
    },
}

_STATUS_LOOKUP = {
    token: code for code, tokens in _STATUS_SYNONYMS.items() for token in tokens
}

# Field aliases so callers can hand in Chinese or English keyed mappings.
_FIELD_ALIASES = {
    "part_code": ("part_code", "部件唯一码", "部件码", "编号", "code", "unique_code"),
    "recall_code": ("recall_code", "探伤追记号", "追记号", "recall", "inspection_code"),
    "region": ("region", "局段", "路局", "局", "depot", "bureau"),
    "model": ("model", "车型", "train_model", "type"),
    "km": ("km", "走行公里", "里程", "mileage", "odometer", "distance"),
    "status": ("status", "状态", "状态归类", "state"),
    "part_uid": ("part_uid", "部件号", "physical_id", "uid", "组件号"),
    "period": ("period", "期次", "版本", "version", "seq"),
}

_ALIAS_LOOKUP = {
    alias: canonical
    for canonical, aliases in _FIELD_ALIASES.items()
    for alias in aliases
}


class LedgerError(ValueError):
    """Raised when a ledger row cannot be understood."""


def parse_status(value: Any) -> int:
    """Map any accepted spelling of a status onto an integer code."""
    if isinstance(value, bool):  # bool is an int subclass -- refuse it
        raise LedgerError(f"无法识别的状态: {value!r}")
    if isinstance(value, int):
        if value in (IN_SERVICE, FAILURE, REPLACEMENT):
            return value
        raise LedgerError(f"无法识别的状态码: {value!r}")
    if not isinstance(value, str):
        raise LedgerError(f"无法识别的状态: {value!r}")
    token = value.strip().lower()
    try:
        return _STATUS_LOOKUP[token]
    except KeyError:
        raise LedgerError(f"无法识别的状态: {value!r}") from None


def trailing_int(text: str) -> Optional[int]:
    """Return the last run of digits in *text* as an int, if any.

    Recall codes look like ``R-2023-0007`` or ``探伤#12``; the trailing number
    is the natural period ordering.
    """
    best: Optional[int] = None
    current: list[str] = []
    for ch in text:
        if ch.isdigit():
            current.append(ch)
        elif current:
            best = int("".join(current))
            current.clear()
    if current:
        best = int("".join(current))
    return best


# Historical alias, kept for callers that used the private name.
_first_int = trailing_int


def _canonical_keys(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        canonical = _ALIAS_LOOKUP.get(str(key).strip().lower())
        if canonical is not None and canonical not in out:
            out[canonical] = value
    return out


@dataclass(frozen=True, slots=True)
class LedgerRow:
    """A normalised ledger row.

    ``part_uid`` is the stable identity of the *physical* component; it
    defaults to ``part_code`` (which is itself described as a unique code).
    ``part_code`` may legitimately change between inspection periods, but the
    identity used for de-duplication is ``part_uid``.
    """

    part_uid: str
    part_code: str
    recall_code: str
    region: str
    model: str
    km: int
    status: int
    period: Optional[int] = None

    @property
    def group(self) -> tuple[str, str]:
        return (self.region, self.model)

    @property
    def version_key(self) -> tuple[int, str]:
        """Total order used to pick the latest valid code for a component."""
        if self.period is not None:
            primary = self.period
        else:
            derived = trailing_int(self.recall_code)
            primary = derived if derived is not None else 0
        return (primary, self.recall_code)

    @property
    def is_event(self) -> bool:
        return self.status != IN_SERVICE

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "LedgerRow":
        data = _canonical_keys(row)
        missing = [
            name
            for name in ("part_code", "region", "model", "km", "status")
            if name not in data
        ]
        if missing:
            raise LedgerError(f"台账行缺少字段: {', '.join(missing)}")
        return cls._assemble(
            part_code=data["part_code"],
            part_uid=data.get("part_uid"),
            recall_code=data.get("recall_code", ""),
            region=data["region"],
            model=data["model"],
            km=data["km"],
            status=data["status"],
            period=data.get("period"),
        )

    @classmethod
    def from_sequence(cls, row: Sequence[Any]) -> "LedgerRow":
        if len(row) < 6:
            raise LedgerError(f"台账行字段不足: {row!r}")
        part_code, recall_code, region, model, km, status = row[:6]
        extra = row[6:]
        part_uid = None
        period = None
        if extra:
            part_uid = extra[0]
        if len(extra) > 1:
            period = extra[1]
        return cls._assemble(
            part_code=part_code,
            part_uid=part_uid,
            recall_code=recall_code,
            region=region,
            model=model,
            km=km,
            status=status,
            period=period,
        )

    @classmethod
    def _assemble(
        cls,
        *,
        part_code: Any,
        part_uid: Any,
        recall_code: Any,
        region: Any,
        model: Any,
        km: Any,
        status: Any,
        period: Any,
    ) -> "LedgerRow":
        part_code = str(part_code)
        part_uid = str(part_uid) if part_uid is not None else part_code
        recall_code = str(recall_code) if recall_code is not None else ""
        try:
            km_int = int(km)
        except (TypeError, ValueError):
            raise LedgerError(f"走行公里不是整数: {km!r}") from None
        if km_int < 0:
            raise LedgerError(f"走行公里不能为负: {km_int}")
        status_code = parse_status(status)
        period_int: Optional[int] = None
        if period is not None:
            try:
                period_int = int(period)
            except (TypeError, ValueError):
                raise LedgerError(f"期次不是整数: {period!r}") from None
        return cls(
            part_uid=part_uid,
            part_code=part_code,
            recall_code=recall_code,
            region=str(region).strip(),
            model=str(model).strip(),
            km=km_int,
            status=status_code,
            period=period_int,
        )

    @classmethod
    def coerce(cls, row: Any) -> "LedgerRow":
        if isinstance(row, LedgerRow):
            return row
        if isinstance(row, Mapping):
            return cls.from_mapping(row)
        if isinstance(row, (list, tuple)):
            return cls.from_sequence(row)
        raise LedgerError(f"无法识别的台账行类型: {type(row)!r}")
