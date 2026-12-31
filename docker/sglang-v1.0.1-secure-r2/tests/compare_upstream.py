"""Compare the JUnit reports of one upstream test run on the unpatched and on the patched tree.

    python3 compare_upstream.py unpatched.xml patched.xml [--refusals]

Fails when the patched tree collects fewer tests, or a test fails there and not on the
unpatched tree. With --refusals (the run with every opt-in unset) such a failure is accepted
when it is the refusal of a video input or of a local file path. --expect names one test
that may fail on the patched tree alone, for tests whose report does not carry the refusal.
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET

REFUSAL = re.compile(
    r"Video inputs are disabled on this server"
    r"|Local media (files are not allowed|paths are disabled)"
    r"|loading VIDEO data at index \d+",
    re.IGNORECASE,
)


def load(path):
    """(number of test cases, {test id: failure text})."""
    cases = list(ET.parse(path).getroot().iter("testcase"))
    failed = {}
    for case in cases:
        problems = [c for c in case if c.tag in ("failure", "error")]
        if problems:
            key = f"{case.get('classname')}::{case.get('name')}"
            failed[key] = "\n".join(f"{p.get('message')}\n{p.text or ''}" for p in problems)
    return len(cases), failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("unpatched")
    ap.add_argument("patched")
    ap.add_argument("--refusals", action="store_true")
    ap.add_argument("--expect", action="append", default=[], metavar="TEST_ID")
    args = ap.parse_args()
    stock_count, stock = load(args.unpatched)
    count, failed = load(args.patched)
    print(f"collected: unpatched {stock_count}, patched {count}; failed: unpatched {len(stock)}, patched {len(failed)}")
    new = sorted(set(failed) - set(stock))
    for key in [k for k in new if k in args.expect]:
        new.remove(key)
        print(f"expected: {key}")
    if args.refusals:
        refused = [k for k in new if REFUSAL.search(failed[k])]
        new = [k for k in new if k not in refused]
        for key in refused:
            print(f"expected refusal: {key}")
    for key in new:
        print(f"fails only on the patched tree: {key}")
    if count < stock_count:
        print("the patched tree collects fewer tests")
    return 1 if new or count < stock_count else 0


if __name__ == "__main__":
    sys.exit(main())
