"""Exercise the launcher with an offline, loopback-only CONNECT proxy."""

import importlib.util
from pathlib import Path, PurePosixPath
import queue
import shlex
import socket
import socketserver
import threading
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_openai_trial.py"
SPEC = importlib.util.spec_from_file_location("run_openai_trial", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class ConnectProxy(socketserver.StreamRequestHandler):
    def handle(self):
        lines = []
        while True:
            line = self.rfile.readline(4096)
            if not line or line == b"\r\n":
                break
            lines.append(line.strip())
        self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        self.wfile.flush()
        payload = self.rfile.read(7)
        self.server.requests.put((lines, payload))
        self.wfile.write(b"\x16\x03\x03\x00\x01\x02")


class RelayLauncherTests(unittest.TestCase):
    def test_connect_uses_fixed_host_and_preserves_tls_bytes(self):
        with socketserver.TCPServer(("127.0.0.1", 0), ConnectProxy) as proxy:
            proxy.requests = queue.Queue()
            worker = threading.Thread(target=proxy.handle_request, daemon=True)
            worker.start()
            url = f"http://sample:two%20words@127.0.0.1:{proxy.server_address[1]}"
            payload = b"\x16\x03\x01\x00\x02\x01\x00"
            with patch.object(launcher.urllib.request, "getproxies", return_value={"https": url}):
                with launcher.local_relay() as port:
                    with socket.create_connection(("127.0.0.1", port), timeout=3) as stream:
                        stream.sendall(payload)
                        with stream.makefile("rb") as response:
                            self.assertEqual(response.read(6), b"\x16\x03\x03\x00\x01\x02")
            lines, received = proxy.requests.get(timeout=3)
            worker.join(timeout=3)
        self.assertTrue(lines[0].startswith(b"CONNECT api.openai.com:443 HTTP/"))
        self.assertIn(b"Proxy-Authorization: Basic c2FtcGxlOnR3byB3b3Jkcw==", lines)
        self.assertEqual(received, payload)

    def test_probe_omits_credentials_and_trial_uses_the_remote_prompt(self):
        root = PurePosixPath("/srv/NURSE")
        dataset = PurePosixPath("/srv/data/RE1-TT")
        path = str(root / "api-relay" / "0123456789abcdef.sock")
        self.assertLessEqual(len(path), 107)
        probe = launcher.remote_trial(
            path, "0123456789abcdef", "gpt-4o-mini", remote_root=root, probe=True,
        )
        trial = launcher.remote_trial(
            path, "0123456789abcdef", "gpt-4o-mini", remote_root=root, remote_dataset=dataset, probe=False,
        )
        unattended = launcher.remote_trial(
            path, "0123456789abcdef", "gpt-4o-mini", remote_root=root, remote_dataset=dataset,
            probe=False, credential_json="/server/settings.json",
        )
        self.assertIn(f"check-openai --openai-relay {path}", probe)
        self.assertNotIn("--prompt-key", probe)
        self.assertNotIn("--dataset", probe)
        self.assertIn("--provider openai", trial)
        self.assertIn("--prompt-key", trial)
        self.assertIn("--dataset /srv/data/RE1-TT", trial)
        self.assertIn("--out /srv/NURSE/results/re1-openai-0123456789abcdef", trial)
        self.assertIn(f"--openai-relay {path}", trial)
        self.assertIn("--credential-json /server/settings.json", unattended)
        self.assertNotIn("--prompt-key", unattended)

    def test_benchmark_quotes_remote_paths_and_preserves_resume_limit(self):
        root = PurePosixPath("/srv/my repo")
        path = str(root / "api-relay" / "trial.sock")
        command = launcher.remote_trial(
            path, "unused", "gpt-4o-mini", remote_root=root,
            remote_dataset=PurePosixPath("/srv/my dataset/RE1-TT"), remote_python="/srv/my env/bin/python",
            probe=False, credential_json="/srv/my keys/openai.json", benchmark_run="resume-run",
            exclude_manifest=PurePosixPath("/srv/my data/excluded.json"), max_pending=19,
        )
        shell, option, script = shlex.split(command)
        self.assertEqual((shell, option), ("sh", "-c"))
        self.assertIn("cd '/srv/my repo' || exit 1", script)
        arguments = shlex.split(script.splitlines()[-1])
        self.assertEqual(arguments[:4], ["/srv/my env/bin/python", "-B", "-m", "nurse_stat_neural.rank_benchmark"])
        expected = {
            "--dataset": "/srv/my dataset/RE1-TT",
            "--openai-relay": path,
            "--credential-json": "/srv/my keys/openai.json",
            "--exclude-manifest": "/srv/my data/excluded.json",
            "--out": "/srv/my repo/results/resume-run",
            "--max-pending": "19",
        }
        for option, value in expected.items():
            self.assertEqual(arguments[arguments.index(option) + 1], value)


if __name__ == "__main__":
    unittest.main()
