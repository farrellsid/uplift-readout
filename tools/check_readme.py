"""Check that every number in the README's results block cites a real run.

The results block sits between the lines '<!-- results:start -->' and '<!-- results:end -->'.
Inside it, every line containing a digit must contain at least one '[run:<run_id>]', and every
cited run_id must exist in results/experiments.csv. Headings and table header/separator rows
are exempt.
"""
import csv
import re
import sys
from pathlib import Path


def main():
    text = Path("README.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- results:start -->(.*?)<!-- results:end -->", text, re.S)
    if not m:
        print("CHECK FAIL: README has no results block")
        return 1
    with open("results/experiments.csv", newline="", encoding="utf-8") as f:
        ids = {r["run_id"] for r in csv.DictReader(f)}
    bad = []
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s or s.startswith("#") or re.fullmatch(r"\|?[\s:|-]+\|?", s):
            continue
        cited = re.findall(r"\[run:([^\]]+)\]", s)
        if re.search(r"\d", re.sub(r"\[run:[^\]]+\]", "", s)) and not cited:
            bad.append(f"no run cited: {s[:80]}")
        bad += [f"unknown run {c}: {s[:60]}" for c in cited if c not in ids]
    if bad:
        print("CHECK FAIL:\n" + "\n".join(bad[:20]))
        return 1
    print("CHECK OK: README results block")
    return 0


if __name__ == "__main__":
    sys.exit(main())
