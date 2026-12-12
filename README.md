# 牵引滚柱累积退服研判核心 + 备件调配台

A competing-risks cumulative-retirement analyser for EMU traction-motor roller
bearings, plus a spare-parts allocation desk gated on the published 1.2-million
-kilometre peeling share.

## The bug it fixes

The old program reported the peeling (剥落) rate two ways, both of which inflate
it:

1. **Drop in-transit** (`legacy_failure_share(..., mode="drop_in_transit")`) —
   in-service parts below the assessment node are thrown away instead of being
   right-censored.
2. **Replacement-as-censor** (`mode="replacement_as_censor"`) — a part pulled
   *intact* at a level-4/5 maintenance is treated as if it were lost to
   follow-up, so its "survival" is still credited to the failure curve.

The correct treatment is the **Aalen–Johansen** cumulative-incidence function for
a two-event competing-risks model:

* failure (剥落故障拆下) and planned replacement (修程计划替换) are *competing
  events*;
* in-service (在途装车) is *right censoring* at the current odometer.

```
C_fail(T) = Σ_{t≤T} S(t-) · d_fail(t) / n(t)
C_repl(T) = Σ_{t≤T} S(t-) · d_repl(t) / n(t)
S_all(T)  = Π_{t≤T} (n(t) − d(t)) / n(t)      ≡ in-service share
```

The three shares sum to exactly one, both event curves are non-decreasing, and
the in-service share is non-increasing.

## Guarantees

| requirement | guarantee |
|---|---|
| three shares sum to 1 | exact (`Fraction`) for small cohorts; float path stores in-service as the bit-exact complement `1-(c1+c2)` |
| event curves never decrease, survival never increases | enforced by construction in both numeric paths |
| no mid-stream censor & no replacement ⇒ fails / total | exact fast-path at any cohort size |
| input-order and slice invariance | records de-duplicated by a deterministic total order |
| retransmissions & stale period codes removed | only the latest valid recall code per component survives |
| strict fractional arithmetic | `exact=True` returns `Fraction`; small cohorts default to exact |

## Layout

```
traction_roller/
  model.py       LedgerRow, status parsing (Chinese / English / codes)
  core.py        RetirementCore (ingest / update / shares / publish), legacy repro
  allocator.py   AllocationDesk, frozen Receipt vouchers
tests/
  test_core.py       arithmetic, monotonicity, degeneracy, invariance, legacy bug
  test_allocator.py  red-line crossing, gates, stale code, immutable receipts
  test_perf.py       150k rows < 2 s, recall < 1 ms, working set < 128 MiB
```

## Usage

```python
from traction_roller import RetirementCore, AllocationDesk

core = RetirementCore()
core.ingest(rows)          # rows: dicts, tuples, or LedgerRow; any order

# three competing shares at the 1.2M-km node (exact rationals for small groups)
shares = core.shares_at("京局", "CR400AF", node=1_200_000)
shares.failure, shares.replacement, shares.in_service
assert shares.failure + shares.replacement + shares.in_service == 1

# delayed inspection-recall follow-up (探伤追记) — O(1), invalidates only caches
core.update_recall({"part_code": "京局-CR400AF-7", "recall_code": "R-2",
                    "region": "京局", "model": "CR400AF",
                    "km": 610000, "status": "剥落故障拆下"})

# publish to the allocation desk and decide procurement
desk = AllocationDesk()                     # red line 12 %, safety stock 16
decision = desk.evaluate(core, "京局", "CR400AF")
decision.decision_name                      # 常规留底 / 批量增补 / 调运封锁搁置 / 保税仓告急待调

# gates
desk.set_blockade("京局", "CR400AF", True)
desk.set_bonded_stock("京局", "CR400AF", 10)

# immutable vouchers
desk.get_receipt(decision.voucher_no)       # opening snapshot, never rewritten
```

### Allocation decisions

For a cohort **over 12 %**:

| blockade | bonded stock | decision |
|---|---|---|
| on | any | 调运封锁搁置 (blocked hold) |
| off | `< 16` | 保税仓告急待调 (bonded emergency) |
| off | `≥ 16` | 批量增补 (bulk replenish) |

Below the line the desk stays at 常规留底 (baseline reserve); gates are then
irrelevant. A publication carrying a stale calculation code is ignored and the
cohort is left in its current state. Every issued voucher freezes the share
snapshot and conclusion at issue time.

## Performance route

Route 2 from the brief: only the current record per component is kept. A recall
follow-up rewrites one slot and bumps a version counter; cohort curves are
rebuilt lazily on the next query. This keeps the 150k-part working set around
80 MiB (well under 128 MiB) and a single follow-up at a few microseconds.

## Running the tests

```
PYTHONPATH=. python -m pytest tests/ -q
```
