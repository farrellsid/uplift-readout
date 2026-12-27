"""Publishing guard: aggregates only, minimum cell size, no identifying columns, plus the
count masking and text/JSON scans added post hoc."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

FORBIDDEN_COLUMNS = ("hh_id", "cluster", "id", "feature_hash", "yob")
MIN_CELL = 100

# JSON keys forbidden at any depth. Unlike FORBIDDEN_COLUMNS (CSV columns), bare "id" is
# allowed here: result files use it for test labels such as "m1".
FORBIDDEN_JSON_KEYS = (
    "hh_id",
    "cluster",
    "cluster_id",
    "fhash",
    "feature_hash",
    "yob",
    "e_block_min",
    "e_block_max",
)

MICHIGAN_COUNT_FLOOR = 100
OTHER_COUNT_FLOOR = 10

_SCAN_EXTENSIONS = (".md", ".html", ".json", ".js", ".csv")

_PEOPLE_NOUNS = r"people|voters|households|individuals|letters|mailed"
_OTHER_NOUNS = r"users|rows|visitors|clusters|blocks"
_PEOPLE_RE = re.compile(r"(\d[\d,]*)\s+(?:" + _PEOPLE_NOUNS + r")\b", re.IGNORECASE)
_OTHER_RE = re.compile(r"(\d[\d,]*)\s+(?:" + _OTHER_NOUNS + r")\b", re.IGNORECASE)
_ZERO_SUPPRESSED_RE = re.compile(r"\b0\s*\(suppressed", re.IGNORECASE)
_OPT_OUT_RE = re.compile(r"<!--\s*count-ok:")


class PublishError(Exception):
    """Raised when a table is not safe to publish."""


def check_table(df: pd.DataFrame, min_cell: int = MIN_CELL, count_col: str = "n") -> pd.DataFrame:
    """Raise PublishError if df has a forbidden column or a count cell below min_cell.

    Returns df unchanged (same object) so this can wrap a write call, e.g.
    `check_table(table).to_csv(...)`.
    """
    present = [c for c in FORBIDDEN_COLUMNS if c in df.columns]
    if present:
        raise PublishError(f"forbidden column(s): {present}")
    if count_col in df.columns and (df[count_col] < min_cell).any():
        raise PublishError(f"cell below minimum {min_cell} in column '{count_col}'")
    return df


def mask_count(n: int, floor: int = 10) -> str:
    """Mask a published count under `floor` as "<10"; format with thousands commas
    otherwise. 0 is masked too: an exact zero is information."""
    if n < floor:
        return "<10"
    return f"{n:,}"


def _is_michigan_path(path: str) -> bool:
    lower = str(path).replace("\\", "/").lower()
    return "michigan" in lower or "who_picked" in lower


def _is_count_key(key: str) -> bool:
    return key == "n" or key.endswith("_n") or key == "count"


def scan_json(obj, path: str) -> list[str]:
    """Flag forbidden keys at any depth and count fields under the path's floor."""
    floor = MICHIGAN_COUNT_FLOOR if _is_michigan_path(path) else OTHER_COUNT_FLOOR
    problems: list[str] = []

    def walk(node, where: str):
        if isinstance(node, dict):
            for key, value in node.items():
                child_where = f"{where}.{key}" if where else key
                if key in FORBIDDEN_JSON_KEYS:
                    problems.append(f"{path}: forbidden key '{key}' at {child_where}")
                if _is_count_key(key) and isinstance(value, (int, float)) and not isinstance(value, bool):
                    if 0 <= value < floor:
                        problems.append(
                            f"{path}: count {value} in key '{key}' at {child_where} below {floor}"
                        )
                walk(value, child_where)
        elif isinstance(node, list):
            for i, item in enumerate(node):
                walk(item, f"{where}[{i}]")

    walk(obj, "")
    return problems


def scan_csv(path) -> list[str]:
    """Flag forbidden columns and count cells under the path's floor. `results/experiments.csv`
    (the append-only ledger) is scanned only for rows whose metric starts with "fx_" (work
    order section 4.5 / section 7)."""
    path_str = str(path)
    df = pd.read_csv(path)
    problems: list[str] = []

    if Path(path_str).name == "experiments.csv" and "metric" in df.columns and "value" in df.columns:
        fx_rows = df[df["metric"].astype(str).str.startswith("fx_")]
        for _, row in fx_rows.iterrows():
            metric = str(row["metric"])
            if metric.endswith("_n") or "count" in metric:
                floor = MICHIGAN_COUNT_FLOOR if "mich" in metric.lower() else OTHER_COUNT_FLOOR
                value = row["value"]
                if isinstance(value, (int, float)) and 0 <= value < floor:
                    problems.append(
                        f"{path_str}: count {value} in fx_ metric '{metric}' below {floor}"
                    )
        return problems

    present = [c for c in FORBIDDEN_COLUMNS if c in df.columns]
    if present:
        problems.append(f"{path_str}: forbidden column(s): {present}")

    floor = MICHIGAN_COUNT_FLOOR if _is_michigan_path(path_str) else OTHER_COUNT_FLOOR
    for col in df.columns:
        if not _is_count_key(col):
            continue
        for idx, value in df[col].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < floor:
                problems.append(f"{path_str}: count {value} in column '{col}' row {idx} below {floor}")
    return problems


def scan_text(text: str, path: str) -> list[str]:
    """Flag under-floor counts directly before a people/other noun, and the literal
    "0 (suppressed" pattern. A line may opt out with an inline `<!-- count-ok: ... -->`
    marker."""
    problems: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if _OPT_OUT_RE.search(line):
            continue
        if _ZERO_SUPPRESSED_RE.search(line):
            problems.append(f"{path}:{lineno}: '0 (suppressed' pattern (recoverable zero)")
            continue
        for m in _PEOPLE_RE.finditer(line):
            value = int(m.group(1).replace(",", ""))
            if value < MICHIGAN_COUNT_FLOOR:
                problems.append(f"{path}:{lineno}: {value} before a people-noun, below 100")
        for m in _OTHER_RE.finditer(line):
            value = int(m.group(1).replace(",", ""))
            if value < OTHER_COUNT_FLOOR:
                problems.append(f"{path}:{lineno}: {value} before a row/cluster-noun, below 10")
    return problems


def complementary_ok(table: pd.DataFrame, totals: dict, min_cell: int = MIN_CELL) -> list[str]:
    """Flag a list whose trait table has exactly one cell under min_cell while its total is
    published: the suppressed value is then recoverable by subtraction."""
    problems: list[str] = []
    if "list" not in table.columns or "n" not in table.columns:
        return problems
    for list_name, group in table.groupby("list"):
        suppressed = group[group["n"] < min_cell]
        if len(suppressed) == 1 and totals.get(list_name) is not None:
            problems.append(
                f"list '{list_name}' has exactly one suppressed cell and a published total: "
                "recoverable by subtraction"
            )
    return problems


def _parse_bundle_js(text: str):
    _, _, rest = text.partition("=")
    rest = rest.strip()
    if rest.endswith(";"):
        rest = rest[:-1]
    return json.loads(rest)


def _scan_file(path: Path) -> list[str]:
    path_str = str(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            return scan_json(obj, path_str)
        if suffix == ".js":
            if path.name != "bundle.js":
                return []
            obj = _parse_bundle_js(path.read_text(encoding="utf-8"))
            return scan_json(obj, path_str)
        if suffix == ".csv":
            return scan_csv(path)
        if suffix in (".md", ".html"):
            return scan_text(path.read_text(encoding="utf-8"), path_str)
    except (json.JSONDecodeError, pd.errors.ParserError):
        return [f"{path_str}: could not parse for scanning"]
    return []


def scan_path(path) -> list[str]:
    """Scan a file or (recursively) a directory for publishing problems (section 7)."""
    p = Path(path)
    problems: list[str] = []
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file() and child.suffix.lower() in _SCAN_EXTENSIONS:
                problems.extend(_scan_file(child))
    elif p.is_file():
        problems.extend(_scan_file(p))
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m upl.publish")
    sub = parser.add_subparsers(dest="command", required=True)
    scan_p = sub.add_parser("scan", help="scan files/directories for publishing problems")
    scan_p.add_argument("paths", nargs="+")
    args = parser.parse_args(argv)

    if args.command == "scan":
        problems: list[str] = []
        for path in args.paths:
            problems.extend(scan_path(path))
        for problem in problems:
            print(problem)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
