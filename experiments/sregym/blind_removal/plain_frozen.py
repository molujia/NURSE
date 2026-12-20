"""Reuse frozen NURSE against the sealed, ordinary observation cutoff."""

import json

from nurse_stat_neural.frozen import load_profile
from nurse_stat_neural.frozen.initial import calibrated_initial
from nurse_stat_neural.frozen.native.observations import read_case
from nurse_stat_neural.frozen.runtime import rank, read_pair
from reproduction.arm64.sregym_online.nurse_live_comparators import build_peer_view


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write("\n")


def frozen_assessment(view, reference):
    case = view.parent
    observations = case / "frozen-rcl-observations"
    captured = json.loads((view / "evidence-manifest.json").read_bytes())
    write(view / "decision-manifest.json", captured)
    sources = build_peer_view(case, reference, observations)
    candidates = sorted(read_case(observations).services)
    initial = calibrated_initial(observations, "service", candidates)
    before, after = read_pair(observations)
    report = rank(case.name, initial, before, after, *load_profile())
    write(view / "frozen-rcl.json", report | {"rcl_provider_calls": 0, "sources": sources})
    return report["rankings"]["both"]
