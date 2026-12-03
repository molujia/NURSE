"""Regression tests for the credential transport using fake keys and helpers."""

import base64
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nurse_stat_neural import credentials
from nurse_stat_neural.__main__ import _agent_factory


UPLOADER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "upload_key.py"
UPLOADER_SPEC = importlib.util.spec_from_file_location("upload_key_for_test", UPLOADER_PATH)
uploader = importlib.util.module_from_spec(UPLOADER_SPEC)
UPLOADER_SPEC.loader.exec_module(uploader)
FAKE_KEY = b"sk-test-fixture-purpose-only"
FAKE_CIPHERTEXT = base64.b64encode(credentials.HOST_CREDENTIAL_ID + b"fake test payload")


def reply(status="stored", **extra):
    return json.dumps({
        "status": status, "expires_at": "2030-01-01T01:00:00Z", **extra,
    }).encode("ascii")


class UploadTests(unittest.TestCase):
    def test_strict_host_identity_and_quoted_receiver(self):
        with tempfile.TemporaryDirectory() as directory:
            pins = Path(directory) / "verified hosts"
            pins.touch()
            command = uploader._ssh_command(
                "217.example.test", "runner", pins, "/admin path/key receiver",
            )
        self.assertEqual(command[:4], ["ssh", "-F", "none", "-T"])
        self.assertIn("StrictHostKeyChecking=yes", command)
        self.assertIn("GlobalKnownHostsFile=none", command)
        self.assertIn("UpdateHostKeys=no", command)
        self.assertEqual(command[-3:], ["runner", "217.example.test", "'/admin path/key receiver'"])

    def test_missing_host_pins_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            absent = Path(directory) / "absent"
            with self.assertRaises(uploader.UploadError):
                uploader._ssh_command("217.example.test", "runner", absent, "/admin/receive-key")

    def test_no_echo_fallback(self):
        with patch.object(uploader.sys.stdin, "isatty", return_value=False), \
                patch.object(uploader.getpass, "getpass") as prompt:
            with self.assertRaises(uploader.UploadError):
                uploader._prompt()
            prompt.assert_not_called()
        with patch.object(uploader.sys.stdin, "isatty", return_value=True), \
                patch.object(uploader.sys.stderr, "isatty", return_value=True), \
                patch.object(uploader.getpass, "getpass", side_effect=self._warn_about_echoing):
            with self.assertRaises(uploader.UploadError):
                uploader._prompt()

    @staticmethod
    def _warn_about_echoing(*_args):
        warnings.warn("echo fallback", uploader.getpass.GetPassWarning)

    def test_key_passes_only_through_ssh_stdin(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": FAKE_KEY.decode("ascii")}), \
                patch.object(uploader.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, reply(),
                )) as runner:
            expiry = uploader._upload(["ssh", "trusted"], FAKE_KEY)
        self.assertEqual(expiry, "2030-01-01T01:00:00Z")
        self.assertEqual(runner.call_args.args, (["ssh", "trusted"],))
        self.assertEqual(runner.call_args.kwargs["input"], FAKE_KEY)
        self.assertNotIn("OPENAI_API_KEY", runner.call_args.kwargs["env"])
        self.assertEqual(runner.call_args.kwargs["stderr"], subprocess.DEVNULL)

    def test_remote_output_is_never_forwarded(self):
        remote_reply = reply(extra_field=FAKE_KEY.decode("ascii"))
        with patch.object(uploader.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, remote_reply,
        )):
            with self.assertRaises(uploader.UploadError) as error:
                uploader._upload(["ssh", "trusted"], FAKE_KEY)
        self.assertNotIn(FAKE_KEY.decode("ascii"), str(error.exception))


class InteractiveCredentialTests(unittest.TestCase):
    def test_one_prompt_creates_separate_agent_call_logs(self):
        key = FAKE_KEY.decode("ascii")
        args = SimpleNamespace(
            provider="openai", prompt_key=True, credential=None, credential_json=None,
            openai_relay=None, model="gpt-4o-mini",
        )
        with patch("nurse_stat_neural.__main__.prompt_key_reader", return_value=lambda: key) as prompt:
            factory = _agent_factory(args)
            first, second = factory(), factory()
            prompt.assert_called_once_with()
        self.assertEqual(first.read_key(), key)
        self.assertEqual(second.read_key(), key)
        self.assertIsNot(first.calls, second.calls)

    @unittest.skipUnless(sys.platform == "linux", "Linux terminal credential")
    def test_prompt_disables_core_dumps_and_enforces_expiry(self):
        key = FAKE_KEY.decode("ascii")
        terminal = io.StringIO()
        with patch.object(credentials.os, "open", return_value=42), \
                patch.object(credentials.os, "fdopen", return_value=terminal), \
                patch("resource.setrlimit") as setrlimit, \
                patch.object(credentials.getpass, "getpass", return_value=key), \
                patch.object(credentials, "monotonic", side_effect=[0, 1, credentials.DEFAULT_TTL_SECONDS]):
            reader = credentials.prompt_key_reader()
            setrlimit.assert_called_once()
            self.assertEqual(reader(), key)
            with self.assertRaisesRegex(credentials.CredentialError, "expired"):
                reader()

    @unittest.skipUnless(sys.platform == "linux", "Linux terminal credential")
    def test_no_controlling_terminal_stops_before_reading_key(self):
        with patch.object(credentials.os, "open", side_effect=OSError), \
                patch.object(credentials.getpass, "getpass") as prompt:
            with self.assertRaisesRegex(credentials.CredentialError, "hidden input"):
                credentials.prompt_key_reader()
            prompt.assert_not_called()


class ReceiverTests(unittest.TestCase):
    def test_seals_purpose_and_expiry_and_writes_only_ciphertext(self):
        path = Path("nurse-openai.cred")
        input_stream = SimpleNamespace(buffer=io.BytesIO(FAKE_KEY))
        with patch.object(credentials.sys, "stdin", input_stream), \
                patch.object(credentials, "_systemd_creds", return_value="/usr/bin/systemd-creds"), \
                patch.object(credentials, "_private_parent", return_value=nullcontext(42)), \
                patch.object(credentials, "_invoke", return_value=FAKE_CIPHERTEXT) as invoke, \
                patch.object(credentials, "_store_ciphertext") as store:
            expiry = credentials.receive(path, ttl_seconds=3600)

        _, arguments, encrypted_input = invoke.call_args.args
        self.assertIn("--with-key=host", arguments)
        self.assertIn("--name=nurse-openai", arguments)
        self.assertTrue(any(option.startswith("--not-after=") for option in arguments))
        self.assertNotIn(FAKE_KEY.decode("ascii"), " ".join(arguments))
        self.assertEqual(json.loads(encrypted_input), {
            "key": FAKE_KEY.decode("ascii"), "expires_at": expiry,
        })
        store.assert_called_once_with(42, "nurse-openai.cred", FAKE_CIPHERTEXT)

    def test_receiver_rejects_non_host_encryption(self):
        path = Path("nurse-openai.cred")
        input_stream = SimpleNamespace(buffer=io.BytesIO(FAKE_KEY))
        with patch.object(credentials.sys, "stdin", input_stream), \
                patch.object(credentials, "_systemd_creds", return_value="/usr/bin/systemd-creds"), \
                patch.object(credentials, "_private_parent", return_value=nullcontext(42)), \
                patch.object(credentials, "_invoke", return_value=base64.b64encode(FAKE_KEY)), \
                patch.object(credentials, "_store_ciphertext") as store:
            with self.assertRaises(credentials.CredentialError):
                credentials.receive(path, ttl_seconds=3600)
            store.assert_not_called()

    def test_encrypt_error_is_sanitized(self):
        with patch.object(credentials.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 1, FAKE_KEY,
        )) as runner:
            with self.assertRaises(credentials.CredentialError) as error:
                credentials._invoke("/usr/bin/systemd-creds", ["encrypt", "-", "-"], FAKE_KEY)
        self.assertNotIn(FAKE_KEY.decode("ascii"), str(error.exception))
        self.assertEqual(runner.call_args.kwargs["input"], FAKE_KEY)
        self.assertEqual(runner.call_args.kwargs["stderr"], subprocess.DEVNULL)
        self.assertNotIn("OPENAI_API_KEY", runner.call_args.kwargs["env"])


@unittest.skipUnless(sys.platform == "linux", "Linux credential file semantics")
class CredentialFileTests(unittest.TestCase):
    def test_reads_user_supplied_json_credential(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test-key.json"
            path.write_text(json.dumps({"apiKey": FAKE_KEY.decode("ascii")}), encoding="utf-8")
            self.assertEqual(credentials.read_json_key(path), FAKE_KEY.decode("ascii"))

    def test_rejects_invalid_json_credential_without_exposing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test-key.json"
            for payload in (
                b'{"apiKey": "' + FAKE_KEY,
                b'{"apiKey": 123}',
                b'{"key": "' + FAKE_KEY + b'"}',
                b'{"apiKey": "' + FAKE_KEY + b'\\n"}',
                b'{"apiKey": "\xff"}',
                b" " * (credentials.MAX_JSON_BYTES + 1),
            ):
                with self.subTest(length=len(payload)):
                    path.write_bytes(payload)
                    with self.assertRaises(credentials.CredentialError) as error:
                        credentials.read_json_key(path)
                    self.assertNotIn(FAKE_KEY.decode("ascii"), str(error.exception))

    def test_rejects_symlinks_and_nonregular_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "test-key.json"
            target.write_text(json.dumps({"apiKey": FAKE_KEY.decode("ascii")}), encoding="utf-8")
            symlink = root / "link"
            symlink.symlink_to(target)
            fifo = root / "fifo"
            os.mkfifo(fifo)
            for path in (root, symlink, fifo):
                with self.subTest(path=path):
                    with self.assertRaises(credentials.CredentialError):
                        credentials.read_json_key(path)

    def test_atomic_rotation_and_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nurse-openai.cred"
            new_ciphertext = base64.b64encode(
                credentials.HOST_CREDENTIAL_ID + b"fake rotated payload",
            )
            with credentials._private_parent(path) as parent:
                credentials._store_ciphertext(parent, path.name, FAKE_CIPHERTEXT)
                credentials._store_ciphertext(parent, path.name, new_ciphertext)
            self.assertEqual(path.read_bytes(), new_ciphertext)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_rotation_rejects_symlink_and_nonprivate_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "other"
            target.write_bytes(b"keep this content")
            path = root / "nurse-openai.cred"
            path.symlink_to(target)
            with credentials._private_parent(path) as parent:
                with self.assertRaises(credentials.CredentialError):
                    credentials._store_ciphertext(parent, path.name, FAKE_CIPHERTEXT)
            self.assertEqual(target.read_bytes(), b"keep this content")
            root.chmod(0o755)
            with self.assertRaises(credentials.CredentialError):
                with credentials._private_parent(path):
                    self.fail("A credential directory with public permissions was accepted")

    def test_pipe_reader_verifies_expiry_each_time(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nurse-openai.cred"
            with credentials._private_parent(path) as parent:
                credentials._store_ciphertext(parent, path.name, FAKE_CIPHERTEXT)
            for expires_in, accepted in ((timedelta(hours=1), True), (-timedelta(hours=1), False)):
                expiry = (datetime.now(timezone.utc) + expires_in).strftime(credentials.UTC_FORMAT)
                payload = json.dumps({
                    "key": FAKE_KEY.decode("ascii"), "expires_at": expiry,
                }).encode("ascii")
                with patch.object(credentials, "_systemd_creds", return_value="/usr/bin/systemd-creds"), \
                        patch.object(credentials, "_invoke", return_value=payload) as invoke:
                    if accepted:
                        self.assertEqual(credentials.read_key(path), FAKE_KEY.decode("ascii"))
                    else:
                        with self.assertRaises(credentials.CredentialError):
                            credentials.read_key(path)
                _, arguments, ciphertext = invoke.call_args.args
                self.assertIn("--name=nurse-openai", arguments)
                self.assertEqual(arguments[-2:], ["-", "-"])
                self.assertEqual(ciphertext, FAKE_CIPHERTEXT)
