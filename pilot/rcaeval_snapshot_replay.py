"""Audit an upper-tail CPU check on time-ordered RCAEval RE1-TT cases."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from healthy_window_calibration import ALPHA, empirical_tail, write_csv


SERVICES = ("ts-auth-service", "ts-order-service", "ts-route-service",
            "ts-train-service", "ts-travel-service")
FIXED_THRESHOLD = 3.0
RULES = ("fixed", "pooled", "service")


@dataclass(frozen=True)
class Case:
    folder: Path
    injection: int

    @property
    def case_id(self):
        return f"{self.folder.parent.name}/{self.folder.name}"


def list_cases(dataset):
    cases = sorted(
        (Case(path.parent, int(path.read_text(encoding="utf-8").strip()))
         for path in dataset.glob("*/*/inject_time.txt")),
        key=lambda case: case.injection,
    )
    if len({case.injection for case in cases}) != len(cases):
        raise ValueError("Injection timestamps must uniquely identify a run")
    if len(cases) < 2:
        raise ValueError("At least two runs are needed for time-ordered evaluation")
    return cases


def read_windows(case, bounds, include_post):
    windows = {name: defaultdict(list) for name in bounds if include_post or name != "post"}
    columns = {service: f"{service}_cpu" for service in SERVICES}
    missing_timestamps = 0
    with (case.folder / "simple_data.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        indices = {service: header.index(column) for service, column in columns.items()
                   if column in header}
        time_index = header.index("time")
        timestamps = set()
        for row in reader:
            if len(row) <= time_index or not row[time_index].strip():
                missing_timestamps += 1
                continue
            timestamp = float(row[time_index])
            if not math.isfinite(timestamp):
                missing_timestamps += 1
                continue
            if timestamp in timestamps:
                raise ValueError(f"{case.case_id}: duplicate timestamp {timestamp}")
            timestamps.add(timestamp)
            relative = timestamp - case.injection
            for name, measurements in windows.items():
                begin, end = bounds[name]
                if begin <= relative < end:
                    for service, index in indices.items():
                        if row[index].strip():
                            value = float(row[index])
                            if math.isfinite(value):
                                measurements[service].append(value)
                    break
    return windows, missing_timestamps


def contrast(reference, target, minimum_samples):
    receipt = {
        "reference_samples": len(reference), "target_samples": len(target),
        "reference_median": None, "target_median": None,
        "reference_scale": None, "statistic": None,
    }
    if min(len(reference), len(target)) < minimum_samples:
        return receipt
    location = statistics.median(reference)
    target_median = statistics.median(target)
    mad = statistics.median(abs(value - location) for value in reference)
    scale = max(1.4826 * mad, 0.05 * abs(location), 1e-9)
    return {
        **receipt, "reference_median": location, "target_median": target_median,
        "reference_scale": scale, "statistic": (target_median - location) / scale,
    }


def measure(case, bounds, minimum_samples, include_post):
    windows, missing_timestamps = read_windows(case, bounds, include_post)
    pairs = [("pre_control", "early_pre", "late_pre")]
    if include_post:
        pairs.append(("post_injection", "late_pre", "post"))
    for phase, reference, target in pairs:
        for service in SERVICES:
            yield {
                "case_id": case.case_id, "injection_time": case.injection,
                "service": service, "phase": phase,
                "reference_window": reference, "target_window": target,
                "missing_timestamps_in_case": missing_timestamps,
                **contrast(windows[reference][service], windows[target][service], minimum_samples),
            }


def make_decisions(measurements, calibration):
    by_service = {service: [] for service in SERVICES}
    for record in calibration:
        if record["statistic"] is not None:
            by_service[record["service"]].append(record["statistic"])
    pooled = [value for references in by_service.values() for value in references]
    for row in measurements:
        value = row["statistic"]
        for rule in RULES:
            references = pooled if rule == "pooled" else by_service[row["service"]]
            tail = None
            decision = "unknown"
            if value is not None:
                if rule == "fixed":
                    decision = "trigger" if value >= FIXED_THRESHOLD else "no_trigger"
                else:
                    tail = empirical_tail(value, references)
                    if tail is not None:
                        decision = "trigger" if tail <= ALPHA else "no_trigger"
            yield {
                **row, "rule": rule, "calibration_size": len(references) if rule != "fixed" else 0,
                "empirical_tail": tail, "decision": decision,
                "cutoff": FIXED_THRESHOLD if rule == "fixed" else ALPHA,
            }


def summarize(decisions, cases):
    # Injection labels are read only here, after all measurements and decisions.
    labels = {
        case.case_id: case.folder.parent.name.rsplit("_", maxsplit=1)
        for case in cases
    }
    summary = []
    for rule in RULES:
        decisions_by_rule = [row for row in decisions if row["rule"] == rule]
        controls = [row for row in decisions_by_rule if row["phase"] == "pre_control"]
        cpu_targets = [
            row for row in decisions_by_rule
            if row["phase"] == "post_injection"
            and labels[row["case_id"]] == [row["service"], "cpu"]
        ]
        for name, rows in (("pre_injection_controls", controls),
                           ("injected_cpu_at_target", cpu_targets)):
            counts = Counter(row["decision"] for row in rows)
            summary.append({
                "rule": rule, "group": name, "total": len(rows),
                "trigger": counts["trigger"], "no_trigger": counts["no_trigger"],
                "unknown": counts["unknown"],
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-s", type=int, choices=(60, 120), default=120)
    args = parser.parse_args()
    width = args.window_s
    bounds = {
        "early_pre": (-4 * width, -3 * width),
        "late_pre": (-2 * width, -width),
        "post": (0, width),
    }
    minimum_samples = (2 * width) // 3
    cases = list_cases(args.dataset)
    split = len(cases) // 2
    evaluation = cases[split:]
    earliest_evaluation_sample = evaluation[0].injection + bounds["early_pre"][0]
    calibration = [
        case for case in cases[:split]
        if case.injection + bounds["late_pre"][1] <= earliest_evaluation_sample
    ]
    reference_rows = [
        row for case in calibration for row in measure(case, bounds, minimum_samples, False)
    ]
    evaluation_rows = [
        row for case in evaluation for row in measure(case, bounds, minimum_samples, True)
    ]
    if not reference_rows or not evaluation_rows:
        raise ValueError("Chronological split yielded no calibration or evaluation measurements")
    decisions = list(make_decisions(evaluation_rows, reference_rows))
    summary = summarize(decisions, evaluation)
    metadata = {
        "dataset": "RCAEval RE1-TT",
        "episodes": len(cases),
        "calibration_cases": len(calibration),
        "evaluation_cases": len(evaluation),
        "purged_cases": split - len(calibration),
        "earliest_evaluation_sample": earliest_evaluation_sample,
        "evaluation_first_injection": evaluation[0].injection,
        "windows_relative_to_injection_s": bounds,
        "minimum_samples_per_window": minimum_samples,
        "services": SERVICES,
        "summary": summary,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "calibration.csv", reference_rows)
    write_csv(args.out / "decisions.csv", decisions)
    write_csv(args.out / "summary.csv", summary)
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
