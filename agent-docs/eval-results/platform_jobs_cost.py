#!/usr/bin/env python3
"""Cost of the Hugging Face Jobs runs behind the submission, from the platform's job list.

    python3 platform_jobs_cost.py                     # check the table and print the totals
    python3 platform_jobs_cost.py --build OLD_CSV RAW_DUMP --out platform-jobs.csv
                                                     # rebuild the table by the one rule below

Reads platform-jobs.csv in this folder: one row per job.

  created_hkt, name, job_id, flavor, status   what the platform shows; created_hkt is UTC+8
  seconds                                     running time the platform recorded, or our estimate
                                              when a cancelled job has none (how says which)
  total_seconds                               queue plus running time the platform recorded; empty
                                              when the platform lists no durations for the job
  whole_minutes                               minutes charged if every job is charged by whole
                                              minutes of its total time: total_seconds rounded
                                              up, or seconds rounded up when total_seconds is empty
  usd_by_seconds, usd_by_whole_minutes         dollars, 5.00 per hour on h200, 2.75 on rtx-pro-6000,
                                              0 on cpu-basic

The totals are summed before rounding. The three figures answer three questions: what the seconds
add up to, what running time costs by whole minutes, and what queue plus running time costs by
whole minutes. The last one is the cautious figure used against the budget. Standard library only.
"""
# ruff: noqa: T201

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

RATE_PER_HOUR = {"h200": 5.00, "rtx-pro-6000": 2.75, "cpu-basic": 0.00}
COLUMNS = [
    "created_hkt",
    "name",
    "job_id",
    "flavor",
    "status",
    "seconds",
    "how",
    "total_seconds",
    "whole_minutes",
    "usd_by_seconds",
    "usd_by_whole_minutes",
]
RAW_LINE = re.compile(r"^[0-9a-f]{24}\|")


def whole_minutes(seconds: str, total_seconds: str) -> int:
    return math.ceil(int(total_seconds or seconds) / 60)


def dollars(minutes: int, flavor: str) -> float:
    return minutes * RATE_PER_HOUR[flavor] / 60


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_raw_dump(path: Path) -> dict[str, tuple[str, str | None, dict]]:
    """job id -> (stage, flavor, durations); one line per job, fields separated by '|'."""
    jobs: dict[str, tuple[str, str | None, dict]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not RAW_LINE.match(line):
            continue
        fields = line.split("|", 8)
        durations = json.loads(fields[7]) if fields[7] not in ("null", "") else {}
        jobs[fields[0]] = (fields[4], fields[5], durations)
    return jobs


def build(old_csv: Path, raw_dump: Path) -> list[dict[str, str]]:
    raw = read_raw_dump(raw_dump)
    table: list[dict[str, str]] = []
    for old in read_table(old_csv):
        stage, flavor, durations = raw.get(old["job_id"], (None, None, {}))
        running = durations.get("runningSecs")
        seconds = str(running) if running else old["seconds"]
        flavor = flavor or old["flavor"]
        minutes = whole_minutes(seconds, str(durations.get("totalSecs") or ""))
        table.append(
            {
                "created_hkt": old["created_hkt"],
                "name": old["name"],
                "job_id": old["job_id"],
                "flavor": flavor,
                "status": stage or old["status"],
                "seconds": seconds,
                "how": "recorded" if running else old["how"],
                "total_seconds": str(durations["totalSecs"]) if durations.get("totalSecs") else "",
                "whole_minutes": str(minutes),
                "usd_by_seconds": f"{int(seconds) * RATE_PER_HOUR[flavor] / 3600:.5f}",
                "usd_by_whole_minutes": f"{dollars(minutes, flavor):.5f}",
            }
        )
    return table


def check(path: Path) -> int:
    rows = read_table(path)
    bad = [
        row["name"]
        for row in rows
        if int(row["whole_minutes"]) != whole_minutes(row["seconds"], row["total_seconds"])
        or abs(float(row["usd_by_seconds"]) - int(row["seconds"]) * RATE_PER_HOUR[row["flavor"]] / 3600) > 0.00001
        or abs(float(row["usd_by_whole_minutes"]) - dollars(int(row["whole_minutes"]), row["flavor"])) > 0.00001
    ]
    by_flavor: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for row in rows:
        by_flavor[row["flavor"]] = by_flavor.get(row["flavor"], 0) + 1
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    seconds = sum(int(row["seconds"]) for row in rows)
    recorded = sum(int(row["seconds"]) for row in rows if row["how"] == "recorded")
    by_seconds = sum(int(row["seconds"]) * RATE_PER_HOUR[row["flavor"]] / 3600 for row in rows)
    running_minutes = sum(dollars(math.ceil(int(row["seconds"]) / 60), row["flavor"]) for row in rows)
    whole = sum(dollars(int(row["whole_minutes"]), row["flavor"]) for row in rows)
    print(f"rows {len(rows)}; names that break the rule: {len(bad)}{': ' + ', '.join(bad[:10]) if bad else ''}")
    print("jobs by flavor: " + ", ".join(f"{flavor} {count}" for flavor, count in sorted(by_flavor.items())))
    print("jobs by status: " + ", ".join(f"{status} {count}" for status, count in sorted(by_status.items())))
    print(f"seconds {seconds}: recorded {recorded}, estimated {seconds - recorded}")
    for flavor, rate in sorted(RATE_PER_HOUR.items()):
        part = sum(int(row["seconds"]) * rate / 3600 for row in rows if row["flavor"] == flavor)
        print(f"  {flavor}: by seconds {part:.4f}")
    print(f"USD by seconds: {by_seconds:.4f} -> {by_seconds:.2f}")
    print(f"USD by whole minutes of running time: {running_minutes:.4f} -> {running_minutes:.2f}")
    print(f"USD by whole minutes of queue plus running time: {whole:.4f} -> {whole:.2f}")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Cost of the Hugging Face Jobs runs.")
    parser.add_argument("--build", nargs=2, metavar=("OLD_CSV", "RAW_DUMP"), help="rebuild the table by the one rule")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("platform-jobs.csv"))
    options = parser.parse_args()
    if options.build:
        table = build(Path(options.build[0]), Path(options.build[1]))
        with options.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        print(f"wrote {len(table)} rows to {options.out}")
    return check(options.out)


if __name__ == "__main__":
    sys.exit(main())
