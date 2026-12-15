"""Build model requests from a sealed data-only interface."""

import ctypes as ct
import errno
import json
import os
import re
import socket
import sys


class LandlockRules(ct.Structure):
    _fields_ = [("fs", ct.c_uint64), ("net", ct.c_uint64)]


def confine():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("The isolated repair worker requires the runner's Linux sandbox")
    libc = ct.CDLL(None, use_errno=True)
    seccomp = ct.CDLL("libseccomp.so.2", use_errno=True)
    seccomp.seccomp_init.argtypes = (ct.c_uint32,)
    seccomp.seccomp_init.restype = ct.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = (ct.c_char_p,)
    seccomp.seccomp_rule_add.argtypes = (ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint)
    seccomp.seccomp_load.argtypes = (ct.c_void_p,)
    seccomp.seccomp_release.argtypes = (ct.c_void_p,)
    if libc.prctl(38, 1, 0, 0, 0) or libc.syscall(444, 0, 0, 1) < 4:
        raise RuntimeError("Could not enable mandatory Linux isolation")
    rules = LandlockRules((1 << 15) - 1, 3)
    fd = libc.syscall(444, ct.byref(rules), ct.sizeof(rules), 0)
    if fd < 0:
        raise RuntimeError("Could not create a deny-all file and network sandbox")
    try:
        if libc.syscall(446, fd, 0):
            raise RuntimeError("Could not restrict repair worker access")
    finally:
        os.close(fd)
    handle = seccomp.seccomp_init(0x7fff0000)
    if not handle:
        raise RuntimeError("Could not allocate seccomp filter")
    try:
        for call in (b"socket", b"connect", b"execve", b"execveat", b"ptrace", b"process_vm_readv",
                     b"process_vm_writev", b"pidfd_getfd", b"io_uring_setup", b"open_by_handle_at"):
            number = seccomp.seccomp_syscall_resolve_name(call)
            if number >= 0 and seccomp.seccomp_rule_add(handle, 0x00050000 | errno.EPERM, number, 0):
                raise RuntimeError("Could not restrict a syscall")
        if seccomp.seccomp_load(handle):
            raise RuntimeError("Could not install seccomp filter")
    finally:
        seccomp.seccomp_release(handle)


def assert_denied(operation):
    try:
        operation()
    except PermissionError:
        return
    raise RuntimeError("Sandbox negative check unexpectedly succeeded")


def request(payload):
    if set(payload) != {"stage", "data"} or not isinstance(payload["data"], dict):
        raise ValueError("Unexpected repair input fields")
    stage, data = payload["stage"], payload["data"]
    if stage == "select":
        if set(data) != {"proposals"} or not 1 <= len(data["proposals"]) <= 150:
            raise ValueError("Missing or oversized candidate list")
        choices = ["abstain"]
        for row in data["proposals"]:
            if set(row) != {"id", "candidate_rank", "component", "field", "evidence"}:
                raise ValueError("Unexpected candidate fields")
            if (not re.fullmatch(r"action-[0-9]{3}", row["id"]) or type(row["candidate_rank"]) is not int
                    or not 1 <= row["candidate_rank"] <= 500
                    or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", row["component"])
                    or not re.fullmatch(r"[A-Za-z0-9_:/.-]{1,220}", row["field"])
                    or row["evidence"] not in ("missing_from_live_configuration", "observed_configuration_differs")):
                raise ValueError("Unregistered proposal format")
            choices.append(row["id"])
        if len(choices) != len(set(choices)):
            raise ValueError("Duplicate proposal identifiers")
        instruction = ("Select one restoration supported by a verified difference from the healthy baseline and the "
                       "read-only candidate ranks. If none is a credible action, choose abstain. Return only the "
                       "decision identifier as JSON.")
    elif stage == "assess":
        flags = {"selected_field_verified", "business_probes_healthy", "deployments_ready"}
        if (set(data) != flags | {"healthy_seconds", "required_seconds"}
                or any(data[k] is not None and type(data[k]) is not bool for k in flags)
                or type(data["healthy_seconds"]) is not int or not 0 <= data["healthy_seconds"] <= 900
                or data["required_seconds"] != 300):
            raise ValueError("Unexpected recovery observations")
        choices = ["recovered", "failed", "inconclusive"]
        instruction = ("Report recovered when all three checks are true for the required duration. An explicit false "
                       "is failed. Unknown or too short is inconclusive. Return only the decision as JSON.")
    else:
        raise ValueError("Unknown repair phase")
    schema = {"type": "object", "properties": {"decision": {"type": "string", "enum": choices}},
              "required": ["decision"], "additionalProperties": False}
    return {"instruction": instruction, "data": data, "schema": schema}


if __name__ == "__main__":
    confine()
    if sys.argv[1:] == ["--verify-isolation"]:
        assert_denied(lambda: open("/proc/self/environ", "rb"))
        assert_denied(lambda: socket.socket())
        print(json.dumps({"filesystem_denied": True, "direct_network_denied": True}))
    else:
        raw = sys.stdin.buffer.read(65537)
        if len(raw) > 65536:
            raise ValueError("Input exceeds the repair wire limit")
        print(json.dumps(request(json.loads(raw)), allow_nan=False, sort_keys=True))
