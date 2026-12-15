"""Verify model input and archive parity after the live run closes."""

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import blind_worker


ROOT = Path(__file__).resolve().parent
KUBE = ("/data/sregym-six-vm-20261203/bin/kubectl", "--request-timeout=35s",
        "--kubeconfig=/data/sregym-six-vm-20261203/kubeconfig")


def dual_read(path, case, store_name=None):
    if not re.fullmatch(r"repair-blind-1214-r[0-9]{2}-[0-9]{2}", case):
        raise ValueError("Unregistered archive case")
    expected = sha256(path.read_bytes()).hexdigest()
    stored = subprocess.run((*KUBE, "-n", "sregym-baseline-archive", "exec", "deploy/batch-archive", "--",
                             "sha256sum", f"/archive/{case}/{store_name or path.name}"),
                            text=True, capture_output=True, timeout=45, check=True).stdout.split()[0]
    if expected != stored:
        raise RuntimeError(f"Archive digest mismatch: {case}/{path.name}")
    return expected


def read_report(directory):
    terminal = json.loads((directory / "terminal.json").read_bytes())
    verified, wire_total = {}, 0
    for path in sorted(directory.glob("*.disposition.json")):
        case = path.name.removesuffix(".disposition.json")
        root = directory / case
        audit = root / "model-inputs.jsonl"
        receipts = {"phase-disposition.json": dual_read(path, case, "phase-disposition.json")}
        for name in ("cleanup.json", "terminal.json", "frozen-rcl.json"):
            page = root / name if name != "frozen-rcl.json" else root / "decision" / name
            if page.is_file():
                receipts[name] = dual_read(page, case)
        if audit.is_file():
            receipts[audit.name] = dual_read(audit, case)
            for line in audit.read_text().splitlines():
                record = json.loads(line)
                stage = record.pop("stage")
                if record != blind_worker.request({"stage": stage, "data": record["data"]}):
                    raise RuntimeError(f"Agent request exceeded the isolated schema: {case}")
                wire_total += 1
        verified[case] = receipts
    return {"campaign": terminal, "cases_verified_against_pvc": verified, "validated_request_bundles": wire_total,
            "complete_verified_cohort": terminal["status"] == "COMPLETE" and len(verified) == 10}


if __name__ == "__main__":
    print(json.dumps(read_report(ROOT / "results"), sort_keys=True, allow_nan=False))
