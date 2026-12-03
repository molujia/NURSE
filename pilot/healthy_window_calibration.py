"""Run a paired healthy-window experiment with real, loopback HTTP traffic."""

import argparse
import csv
import hashlib
import http.client
import json
import random
import statistics
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ALPHA = 0.10
MIN_REFERENCE_EPISODES = 19
EPISODE_REQUESTS = 16
WORKLOAD_ITERATIONS = {"read": 17_000, "report": 58_000, "export": 86_000}
FAULT_ITERATIONS = {"healthy": 0, "small-delay": 12_000, "large-delay": 35_000}


class Worker(BaseHTTPRequestHandler):
    def do_GET(self):
        workload = self.path.removeprefix("/")
        started = time.perf_counter_ns()
        hashlib.pbkdf2_hmac(
            "sha256", b"benchmark", b"nurse", WORKLOAD_ITERATIONS[workload]
            + self.server.extra_iterations
        )
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        self.send_response(200)
        self.send_header("X-Worker-Ms", str(elapsed_ms))
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_args):
        pass


class Gateway(Worker):
    def do_GET(self):
        elapsed_ms = request(self.server.worker_port, self.path)
        self.send_response(200)
        self.send_header("X-Worker-Ms", str(elapsed_ms))
        self.end_headers()
        self.wfile.write(b"ok")


def request(port, path):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        metric = response.getheader("X-Worker-Ms")
        response.read()
        if response.status != 200 or metric is None:
            raise RuntimeError(f"Unusable worker measurement: HTTP {response.status}")
        return float(metric)
    finally:
        connection.close()


@contextmanager
def serve(handler, **attributes):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        for name, value in attributes.items():
            setattr(server, name, value)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def collect(seed):
    rng = random.Random(seed)
    calibration = [("calibration", workload, "healthy") for workload in ("read", "report")
                   for _ in range(20)]
    evaluation = [("evaluation", workload, fault) for workload in ("read", "report")
                  for fault in FAULT_ITERATIONS
                  for _ in range(24 if fault == "healthy" else 14)]
    evaluation.extend([("evaluation", "export", "healthy")] * 8)
    rng.shuffle(calibration)
    rng.shuffle(evaluation)
    with serve(Worker, extra_iterations=0) as worker:
        with serve(Gateway, worker_port=worker.server_port) as gateway:
            for workload in WORKLOAD_ITERATIONS:
                for _ in range(5):
                    request(gateway.server_port, "/" + workload)
            for index, (phase, workload, fault) in enumerate(calibration + evaluation, 1):
                worker.extra_iterations = FAULT_ITERATIONS[fault]
                measurements = [
                    request(gateway.server_port, "/" + workload)
                    for _ in range(EPISODE_REQUESTS)
                ]
                yield {
                    "episode": index, "phase": phase, "workload": workload,
                    "fault": fault, "median_worker_ms": statistics.median(measurements),
                    "request_count": len(measurements),
                }


def empirical_tail(value, references):
    if len(references) < MIN_REFERENCE_EPISODES:
        return None
    return (1 + sum(reference >= value for reference in references)) / (len(references) + 1)


def score(episodes):
    healthy = [row for row in episodes if row["phase"] == "calibration"]
    if any(row["fault"] != "healthy" for row in healthy):
        raise ValueError("Calibration rows must come from healthy episodes")
    pooled = [row["median_worker_ms"] for row in healthy]
    center = statistics.median(pooled)
    scale = 1.4826 * statistics.median(abs(value - center) for value in pooled)
    fixed_threshold = center + 3 * scale
    groups = {
        workload: [row["median_worker_ms"] for row in healthy if row["workload"] == workload]
        for workload in WORKLOAD_ITERATIONS
    }
    receipts = []
    for row in episodes:
        if row["phase"] != "evaluation":
            continue
        value = row["median_worker_ms"]
        matched = groups[row["workload"]]
        for rule, references in (("fixed", pooled), ("pooled", pooled), ("matched", matched)):
            p_value = None if rule == "fixed" else empirical_tail(value, references)
            if rule == "fixed":
                decision = "trigger" if value > fixed_threshold else "retain"
            elif p_value is None:
                decision = "unknown"
            else:
                decision = "trigger" if p_value <= ALPHA else "retain"
            receipts.append({
                **row, "rule": rule, "reference_size": len(references),
                "fixed_threshold_ms": fixed_threshold if rule == "fixed" else None,
                "p_value": p_value, "decision": decision,
            })
    return receipts


def summarize(receipts):
    groups = {}
    for receipt in receipts:
        key = receipt["rule"], receipt["workload"], receipt["fault"]
        counts = groups.setdefault(key, {"trigger": 0, "retain": 0, "unknown": 0})
        counts[receipt["decision"]] += 1
    return [
        {"rule": rule, "workload": workload, "fault": fault, **counts}
        for (rule, workload, fault), counts in sorted(groups.items())
    ]


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    episodes = list(collect(args.seed))
    receipts = score(episodes)
    summary = summarize(receipts)
    write_csv(args.out / "episodes.csv", episodes)
    write_csv(args.out / "decisions.csv", receipts)
    write_csv(args.out / "summary.csv", summary)
    print(json.dumps({"seed": args.seed, "episodes": len(episodes), "results": summary}))


if __name__ == "__main__":
    main()
