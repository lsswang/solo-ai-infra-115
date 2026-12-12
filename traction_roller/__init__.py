"""Trailing-package exports for the traction-roller cumulative-retirement system."""

from __future__ import annotations

from .allocator import (
    BASELINE,
    BLOCKED,
    BONDED_SHORT,
    DEFAULT_RED_LINE,
    DEFAULT_SAFETY_STOCK,
    REPLENISH,
    AllocationDesk,
    Receipt,
)
from .core import (
    DEFAULT_NODE,
    EXACT_COHORT_LIMIT,
    Publication,
    RetirementCore,
    Shares,
    analyze,
    legacy_failure_share,
    mixed_legacy_failure_share,
    shares_for,
)
from .model import (
    FAILURE,
    IN_SERVICE,
    REPLACEMENT,
    STATUS_NAMES,
    LedgerError,
    LedgerRow,
    parse_status,
)

__all__ = [
    # model
    "IN_SERVICE",
    "FAILURE",
    "REPLACEMENT",
    "STATUS_NAMES",
    "LedgerRow",
    "LedgerError",
    "parse_status",
    # core
    "RetirementCore",
    "Shares",
    "Publication",
    "DEFAULT_NODE",
    "EXACT_COHORT_LIMIT",
    "legacy_failure_share",
    "mixed_legacy_failure_share",
    "analyze",
    "shares_for",
    # allocator
    "AllocationDesk",
    "Receipt",
    "BASELINE",
    "REPLENISH",
    "BLOCKED",
    "BONDED_SHORT",
    "DEFAULT_RED_LINE",
    "DEFAULT_SAFETY_STOCK",
]

__version__ = "1.0.0"
