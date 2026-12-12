"""Command-line front end for streaming ledger analysis.

Reads ledger rows as JSON Lines (one object per line) from a file or stdin,
optionally in several segments, then prints the three competing shares for a
requested cohort and node.  This exercises the "split into segments and feed"
contract end to end.

Example::

    python -m traction_roller.cli ledger.jsonl --region 京局 --model CR400AF \
        --node 1200000
    cat ledger.jsonl | python -m traction_roller.cli - --region 京局 --model CR400AF
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import IO, Iterator

from .core import DEFAULT_NODE, RetirementCore


def _iter_rows(stream: IO[str]) -> Iterator[dict]:
    for line in stream:
        line = line.strip()
        if not line:
            continue
        yield json.loads(line)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="-",
                        help="JSONL ledger path, or '-' for stdin")
    parser.add_argument("--region", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--node", type=int, default=DEFAULT_NODE)
    parser.add_argument("--exact", action="store_true",
                        help="force exact rational arithmetic")
    parser.add_argument("--segments", type=int, default=1,
                        help="number of segments to feed (order-invariance check)")
    args = parser.parse_args(argv)

    if args.path == "-":
        stream = sys.stdin
    else:
        stream = open(args.path, "r", encoding="utf-8")

    core = RetirementCore()
    try:
        if args.segments <= 1:
            core.ingest(_iter_rows(stream))
        else:
            rows = list(_iter_rows(stream))
            n = len(rows)
            step = max(1, n // args.segments + 1)
            for start in range(0, n, step):
                core.ingest(rows[start:start + step])
    finally:
        if args.path != "-":
            stream.close()

    shares = core.shares_at(args.region, args.model, args.node,
                            exact=True if args.exact else None)
    out = {
        "region": args.region,
        "model": args.model,
        "node": shares.node,
        "failure_share": str(shares.failure),
        "replacement_share": str(shares.replacement),
        "in_service_share": str(shares.in_service),
        "exact": shares.exact,
    }
    json.dump(out, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
