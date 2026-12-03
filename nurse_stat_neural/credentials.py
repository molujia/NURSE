"""Read NURSE OpenAI credentials on Linux."""

import argparse
import base64
import binascii
import getpass
import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import warnings
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic


CREDENTIAL_NAME = "nurse-openai"
DEFAULT_TTL_SECONDS = 28800
MAX_TTL_SECONDS = 7 * 86400
MAX_KEY_BYTES = 4096
MAX_JSON_BYTES = 32768
MAX_CIPHERTEXT_BYTES = 65536
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
SYSTEM_PATH = "/usr/bin:/bin:/usr/local/bin"
# CRED_AES256_GCM_BY_HOST from systemd src/shared/creds-util.h.
HOST_CREDENTIAL_ID = bytes.fromhex("5a1c6a86df9d4096b1d5a65e0862f19a")


class CredentialError(RuntimeError):
    """A sanitized error. Messages must contain no credential material."""


def prompt_key_reader():
    """Read an operator's key into this run with an eight-hour use limit."""
    if sys.platform != "linux":
        raise CredentialError("Direct credential entry requires a Linux terminal.")
    import resource

    try:
        with os.fdopen(os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY), "w") as terminal:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                secret = _key_text(getpass.getpass("OpenAI API key: ", stream=terminal).encode("ascii"))
    except (OSError, EOFError, getpass.GetPassWarning, UnicodeError, ValueError):
        raise CredentialError("Use a Linux terminal with working hidden input.") from None
    deadline = monotonic() + DEFAULT_TTL_SECONDS

    def read_key():
        if monotonic() >= deadline:
            raise CredentialError("The interactive credential has expired.")
        return secret

    return read_key


def _systemd_creds() -> str:
    if sys.platform != "linux":
        raise CredentialError("Host credentials require a compatible Linux runtime.")
    binary = shutil.which("systemd-creds", path=SYSTEM_PATH)
    if binary is None:
        raise CredentialError("The authorized systemd-creds tool is unavailable.")
    return binary


def _invoke(binary: str, arguments: list[str], payload: bytes) -> bytes:
    try:
        result = subprocess.run(
            [binary, *arguments],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"PATH": SYSTEM_PATH, "LC_ALL": "C"},
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise CredentialError("The systemd credential operation did not complete.") from None
    if result.returncode != 0:
        raise CredentialError("The systemd tool rejected the credential operation.")
    return result.stdout


def _key_text(payload: bytes) -> str:
    if not (1 <= len(payload) <= MAX_KEY_BYTES) or any(
        value < 33 or value > 126 for value in payload
    ):
        raise CredentialError("The credential input is invalid.")
    return payload.decode("ascii")


def read_json_key(path: Path) -> str:
    """Read the API key from a user-supplied JSON credential file."""
    if sys.platform != "linux":
        raise CredentialError("JSON credentials require Linux.")
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise CredentialError("The JSON credential must be a regular file.")
            payload = handle.read(MAX_JSON_BYTES + 1)
    except (OSError, ValueError):
        raise CredentialError("The JSON credential could not be opened.") from None
    if len(payload) > MAX_JSON_BYTES:
        raise CredentialError("The JSON credential has an invalid size.")
    try:
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("apiKey"), str):
            raise ValueError
        return _key_text(data["apiKey"].encode("ascii"))
    except (ValueError, RecursionError):
        raise CredentialError("The JSON credential payload is invalid.") from None


def _validate_ciphertext(payload: bytes) -> None:
    if not (1 <= len(payload) <= MAX_CIPHERTEXT_BYTES):
        raise CredentialError("The encrypted credential has an invalid size.")
    try:
        decoded = base64.b64decode(b"".join(payload.split()), validate=True)
    except binascii.Error:
        raise CredentialError("The credential format is invalid.") from None
    if not decoded.startswith(HOST_CREDENTIAL_ID):
        raise CredentialError("A host-encrypted credential is required.")


@contextmanager
def _private_parent(path: Path):
    if not path.is_absolute() or ".." in path.parts or path == path.parent:
        raise CredentialError("Use an absolute credential file path.")
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise CredentialError("The credential directory must be owned by the caller and mode 0700.")
        yield descriptor
    finally:
        os.close(descriptor)


def _check_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise CredentialError("The credential file must be owned by the caller and mode 0600.")


def _store_ciphertext(parent: int, name: str, payload: bytes) -> None:
    try:
        existing = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        _check_file(existing)
    temporary_name = ".nurse-" + secrets.token_hex(16)
    descriptor = os.open(
        temporary_name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        try:
            os.unlink(temporary_name, dir_fd=parent)
        except FileNotFoundError:
            pass


def receive(path: Path, ttl_seconds: int) -> str:
    """Read a credential from stdin and return only its authenticated UTC expiry."""
    if not 1 <= ttl_seconds <= MAX_TTL_SECONDS:
        raise CredentialError("The credential validity interval is out of range.")
    binary = _systemd_creds()
    with _private_parent(path) as parent:
        key = _key_text(sys.stdin.buffer.read(MAX_KEY_BYTES + 1))
        expiry = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).replace(microsecond=0)
        expires_at = expiry.strftime(UTC_FORMAT)
        payload = json.dumps({"key": key, "expires_at": expires_at}).encode("ascii")
        ciphertext = _invoke(binary, [
            "--with-key=host",
            f"--name={CREDENTIAL_NAME}",
            f"--not-after={expiry:%Y-%m-%d %H:%M:%S} UTC",
            "encrypt",
            "-",
            "-",
        ], payload)
        _validate_ciphertext(ciphertext)
        _store_ciphertext(parent, path.name, ciphertext)
    return expires_at


def read_key(path: Path) -> str:
    """Decrypt a private, expiring host credential directly into this process."""
    binary = _systemd_creds()
    try:
        with _private_parent(path) as parent:
            descriptor = os.open(
                path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent,
            )
            with os.fdopen(descriptor, "rb") as handle:
                _check_file(os.fstat(handle.fileno()))
                ciphertext = handle.read(MAX_CIPHERTEXT_BYTES + 1)
    except OSError:
        raise CredentialError("The encrypted credential could not be opened.") from None
    _validate_ciphertext(ciphertext)
    payload = _invoke(
        binary, [f"--name={CREDENTIAL_NAME}", "--newline=no", "decrypt", "-", "-"], ciphertext,
    )
    try:
        data = json.loads(payload)
        if not isinstance(data, dict) or set(data) != {"key", "expires_at"}:
            raise ValueError
        expiry = datetime.strptime(data["expires_at"], UTC_FORMAT).replace(tzinfo=timezone.utc)
        key = _key_text(data["key"].encode("ascii"))
    except (TypeError, ValueError, AttributeError):
        raise CredentialError("The authenticated credential payload is invalid.") from None
    if expiry <= datetime.now(timezone.utc):
        raise CredentialError("The credential has expired.")
    return key


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    receiver = commands.add_parser("receive", help="Read a credential from stdin.")
    receiver.add_argument("--output", type=Path, required=True)
    receiver.add_argument("--ttl-seconds", type=int, default=DEFAULT_TTL_SECONDS)
    args = parser.parse_args()
    try:
        expiry = receive(args.output, args.ttl_seconds)
    except (CredentialError, OSError):
        print(json.dumps({"status": "failed", "expires_at": None}))
        return 1
    print(json.dumps({"status": "stored", "expires_at": expiry}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
