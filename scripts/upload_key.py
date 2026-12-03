"""Send an OpenAI API key over a verified SSH session from a local terminal."""

import argparse
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path, PurePosixPath


class UploadError(RuntimeError):
    """An upload error that excludes credential material."""


def _ssh_command(host: str, user: str, known_hosts: Path, receiver: str) -> list[str]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host):
        raise UploadError("Use a valid SSH hostname or IPv4 address.")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", user):
        raise UploadError("Use a valid SSH login name.")
    if not known_hosts.is_file():
        raise UploadError("Provide a known_hosts file with an independently verified server key.")
    pin_file = known_hosts.resolve().as_posix()
    if any(character in pin_file for character in ('"', "\r", "\n")):
        raise UploadError("Use a known_hosts file with a valid pathname.")
    server_command = PurePosixPath(receiver)
    if (
        not server_command.is_absolute()
        or ".." in server_command.parts
        or not server_command.name
        or any(ord(character) < 32 for character in receiver)
    ):
        raise UploadError("Provide the approved absolute receiver program path.")
    return [
        "ssh", "-F", "none", "-T",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f'UserKnownHostsFile="{pin_file}"',
        "-o", "GlobalKnownHostsFile=none",
        "-o", "VerifyHostKeyDNS=no",
        "-o", "UpdateHostKeys=no",
        "-o", "ForwardAgent=no",
        "-o", "ClearAllForwardings=yes",
        "-o", "ConnectTimeout=12",
        "-l", user, host, shlex.quote(receiver),
    ]


def _prompt() -> bytes:
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise UploadError("Run the uploader in a local interactive terminal.")
    try:
        with warnings.catch_warnings():
            # Python getpass can fall back to echoing input if terminal configuration fails.
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("OpenAI API key (hidden) ").encode("ascii")
    except (EOFError, getpass.GetPassWarning, UnicodeEncodeError):
        raise UploadError("Hidden input is unavailable or invalid.") from None
    if not (1 <= len(key) <= 4096) or any(byte < 33 or byte > 126 for byte in key):
        raise UploadError("The credential input is invalid.")
    return key


def _upload(command: list[str], key: bytes) -> str:
    child_env = {
        name: value for name, value in os.environ.items()
        if name.upper() not in {"OPENAI_API_KEY", "NURSE_OPENAI_API_KEY"}
    }
    try:
        result = subprocess.run(
            command,
            input=key,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=child_env,
            timeout=45,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise UploadError("The SSH upload did not complete.") from None
    if result.returncode != 0 or len(result.stdout) > 1024:
        raise UploadError("SSH or the remote receiver rejected the request.")
    try:
        reply = json.loads(result.stdout)
        if (
            not isinstance(reply, dict)
            or set(reply) != {"status", "expires_at"}
            or reply["status"] != "stored"
        ):
            raise ValueError
        expiry = datetime.strptime(reply["expires_at"], "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        raise UploadError("The receiver did not return a valid upload status.") from None
    return expiry.strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--known-hosts", type=Path, required=True)
    parser.add_argument("--receiver", required=True)
    args = parser.parse_args()
    try:
        command = _ssh_command(args.host, args.user, args.known_hosts, args.receiver)
        expiry = _upload(command, _prompt())
    except (UploadError, KeyboardInterrupt):
        print(json.dumps({"status": "failed", "expires_at": None}))
        return 1
    print(json.dumps({"status": "stored", "expires_at": expiry}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
