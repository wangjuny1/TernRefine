#!/usr/bin/env python3
"""Check result metadata, including nested affine controls and PT2 replicates."""

import argparse
import json
import math
from pathlib import Path


def is_finite_tree(value):
    if isinstance(value, dict):
        return all(is_finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(is_finite_tree(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def collect_checks(data: dict) -> list[tuple[str, bool, str]]:
    checks = [("finite_json_values", is_finite_tree(data), "numeric values must be finite")]

    def check(name, passed, detail):
        checks.append((name, passed, str(detail)))

    def inspect(row, path):
        if not isinstance(row, dict):
            check(path, False, "expected an object")
            return
        if "status" in row:
            check(path + ".status", row["status"] == "complete", row["status"])
        evidence = False
        if "gate" in row:
            gates = row["gate"]
            if not isinstance(gates, dict) or not gates:
                check(path + ".gate", False, "missing gate values")
            else:
                for key, value in gates.items():
                    check(f"{path}.gate.{key}", value is True, value)
                evidence = True
        for key in ("splits", "replicates"):
            if key in row:
                items = row[key]
                if not isinstance(items, list) or not items:
                    check(f"{path}.{key}", False, "empty or invalid list")
                    continue
                for index, item in enumerate(items):
                    inspect(item, f"{path}.{key}[{index}]")
                evidence = True
        if "fixed_budget" in row:
            methods = row["fixed_budget"]
            if isinstance(methods, dict) and methods:
                for key, item in methods.items():
                    inspect(item, f"{path}.fixed_budget.{key}")
                evidence = True
            else:
                check(path + ".fixed_budget", False, "no methods")
        if isinstance(row.get("selected_patch"), dict):
            inspect(row["selected_patch"], path + ".selected_patch")
            evidence = True
        if "finite" in row:
            check(path + ".finite", row["finite"] is True, row["finite"])
        for key in ("cardinality_violations", "selected_cardinality_violations"):
            if key in row:
                check(f"{path}.{key}", type(row[key]) is int and row[key] == 0, row[key])
        if "audit" in row:
            audit = row["audit"]
            illegal = audit.get("total_illegal_states") if isinstance(audit, dict) else None
            check(path + ".illegal_states", type(illegal) is int and illegal == 0, illegal)
        keys = ("num_relocations", "num_edits", "selected_relocations")
        n = next((row[k] for k in keys if k in row), None)
        c = row.get("changed_coordinates", row.get("selected_changed_coordinates"))
        if n is not None or c is not None:
            valid = type(n) is int and type(c) is int and n >= 0 and c == 2 * n
            check(path + ".coordinates", valid, f"{c} changed for {n} relocations")
            for key in ("edit_ids", "selected_edit_ids", "selected_patch"):
                if isinstance(row.get(key), list):
                    check(f"{path}.{key}.length", len(row[key]) == n, len(row[key]))
            evidence = True
        if not evidence:
            check(path, False, "missing patch counts, gates or nested results")

    inspect(data, "result")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.result.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    checks = collect_checks(data)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    raise SystemExit(0 if all(ok for _, ok, _ in checks) else 1)


if __name__ == "__main__":
    main()
