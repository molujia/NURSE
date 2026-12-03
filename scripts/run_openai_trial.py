"""Run an OpenAI trial on a remote Linux host through a temporary local relay."""

import argparse
import base64
from contextlib import contextmanager, suppress
import http.client
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import select
import shlex
import socket
import socketserver
import subprocess
import sys
import threading
from urllib.parse import unquote, urlsplit
import urllib.request


OPENAI_HOST = "api.openai.com"
OPENAI_PORT = 443
CONNECT_TIMEOUT = 12
IDLE_TIMEOUT = 90


class RelayError(RuntimeError):
    """An error whose message can be shown without exposing credentials."""


def proxy_connection():
    proxies = urllib.request.getproxies()
    endpoint = proxies.get("https") or proxies.get("all")
    if not endpoint:
        return None
    try:
        proxy = urlsplit(endpoint if "://" in endpoint else "http://" + endpoint)
        if proxy.scheme != "http" or not proxy.hostname or not (
            proxy.path in ("", "/") and not proxy.query and not proxy.fragment
        ):
            raise ValueError
        connection = http.client.HTTPConnection(
            proxy.hostname, proxy.port or 80, timeout=CONNECT_TIMEOUT,
        )
    except (ValueError, TypeError):
        raise RelayError("The configured proxy must be an HTTP CONNECT proxy.") from None
    headers = {}
    if proxy.username is not None:
        user = unquote(proxy.username)
        password = unquote(proxy.password or "")
        token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        headers["Proxy-Authorization"] = f"Basic {token}"
    connection.set_tunnel(OPENAI_HOST, OPENAI_PORT, headers)
    return connection


@contextmanager
def upstream():
    connection = proxy_connection()
    if connection is None:
        with socket.create_connection((OPENAI_HOST, OPENAI_PORT), CONNECT_TIMEOUT) as stream:
            yield stream
        return
    try:
        connection.connect()
        if connection.sock is None:
            raise RelayError("The proxy did not open the OpenAI tunnel.")
        yield connection.sock
    finally:
        connection.close()


def transfer(client, server):
    readable = [client, server]
    client.settimeout(CONNECT_TIMEOUT)
    server.settimeout(CONNECT_TIMEOUT)
    while readable:
        ready, _, _ = select.select(readable, [], [], IDLE_TIMEOUT)
        if not ready:
            break
        for source in ready:
            target = server if source is client else client
            chunk = source.recv(64 * 1024)
            if chunk:
                target.sendall(chunk)
            else:
                readable.remove(source)
                with suppress(OSError):
                    target.shutdown(socket.SHUT_WR)


class OpenAIRelayHandler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with upstream() as remote:
                with suppress(OSError):
                    transfer(self.request, remote)
        except (RelayError, OSError, http.client.HTTPException):
            print("The local relay could not reach the OpenAI endpoint.", file=sys.stderr)


@contextmanager
def local_relay():
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), OpenAIRelayHandler) as server:
        server.daemon_threads = True
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2})
        worker.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            worker.join()


def ssh_options(host, user, known_hosts):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host):
        raise RelayError("Use a valid SSH hostname or IPv4 address.")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", user):
        raise RelayError("Use a valid SSH login name.")
    if not known_hosts.is_file():
        raise RelayError("Provide a known_hosts file containing the verified server key.")
    pin_file = known_hosts.resolve().as_posix()
    if any(character in pin_file for character in ('"', "\r", "\n")):
        raise RelayError("Use a valid known_hosts pathname.")
    return [
        "ssh", "-F", "none",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", f'UserKnownHostsFile="{pin_file}"',
        "-o", "GlobalKnownHostsFile=none",
        "-o", "VerifyHostKeyDNS=no",
        "-o", "UpdateHostKeys=no",
        "-o", "ForwardAgent=no",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ConnectTimeout=12",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=2",
        "-l", user,
    ]


def remote_preflight(relay_directory):
    directory = shlex.quote(str(relay_directory))
    command = (
        f'test -d {directory} && test ! -L {directory} && '
        f'test "$(stat -c "%u:%a" -- {directory})" = "$(id -u):700"'
    )
    return shlex.join(("sh", "-c", command))


def remote_trial(path, run_id, model, *, remote_root, remote_dataset=None, remote_python="python3",
                 probe, credential_json=None, benchmark_run=None,
                 exclude_manifest=None, benchmark_workers=4, max_pending=None):
    results = remote_root / "results"
    arguments = [remote_python, "-B", "-m", "nurse_stat_neural"]
    if probe:
        arguments.extend(["check-openai", "--openai-relay", path])
    elif benchmark_run is not None:
        arguments = [
            remote_python, "-B", "-m", "nurse_stat_neural.rank_benchmark", "--dataset", str(remote_dataset),
            "--split", "holdout", "--exclude-manifest", str(exclude_manifest),
            "--profile", "sre", "--provider", "openai", "--workers", str(benchmark_workers),
            "--model", model, "--openai-relay", path, "--credential-json", str(credential_json),
            "--out", str(results / benchmark_run),
        ]
        if max_pending is not None:
            arguments.extend(["--max-pending", str(max_pending)])
    else:
        arguments.extend([
            "trial", "--dataset", str(remote_dataset), "--provider", "openai",
            "--model", model, "--openai-relay", path, "--out", str(results / f"re1-openai-{run_id}"),
        ])
        if credential_json is None:
            arguments.append("--prompt-key")
        else:
            arguments.extend(["--credential-json", str(credential_json)])
    path_quoted = shlex.quote(path)
    workdir = shlex.quote(str(remote_root))
    fresh_socket_guard = f"[ -S {path_quoted} ] && [ ! -L {path_quoted} ]"
    commands = [
        "umask 077",
        f"{fresh_socket_guard} || exit 1",
        f"cleanup() {{ if {fresh_socket_guard}; then rm -f -- {path_quoted}; fi; }}",
        "trap cleanup EXIT",
        f"cd {workdir} || exit 1",
    ]
    if not probe:
        commands.append(f"mkdir -p -- {shlex.quote(str(results))} || exit 1")
    commands.append(shlex.join(arguments))
    return shlex.join(("sh", "-c", "\n".join(commands)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Remote SSH hostname or IPv4 address.")
    parser.add_argument("--user", required=True, help="Remote SSH login name.")
    parser.add_argument("--remote-root", type=PurePosixPath, required=True, help="Absolute remote repository root.")
    parser.add_argument("--remote-dataset", type=PurePosixPath, help="Absolute remote RE1-TT dataset directory.")
    parser.add_argument("--remote-python", default="python3", help="Remote Python executable or path.")
    parser.add_argument("--known-hosts", type=Path, default=Path.home() / ".ssh" / "known_hosts")
    parser.add_argument("--model", default="gpt-4o-mini")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="Run a credential-free TLS probe.")
    mode.add_argument("--credential-json", type=PurePosixPath, help="Path to the credential file on the remote host.")
    parser.add_argument("--benchmark-run", help="Run or resume a named expanded holdout evaluation.")
    parser.add_argument("--benchmark-workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--max-pending", type=int, help="Maximum cases allowed to require model inference.")
    parser.add_argument("--exclude-manifest", type=PurePosixPath, help="Server manifest listing previously evaluated cases.")
    args = parser.parse_args()
    if not args.remote_root.is_absolute() or any(c in str(args.remote_root) for c in (":", "\r", "\n")):
        parser.error("--remote-root requires an absolute POSIX path without colons or line breaks")
    if not args.probe and (args.remote_dataset is None or not args.remote_dataset.is_absolute()):
        parser.error("Running a trial requires an absolute --remote-dataset")
    if args.max_pending is not None and (args.max_pending < 0 or args.benchmark_run is None):
        parser.error("--max-pending requires --benchmark-run and a nonnegative case limit")
    if args.credential_json is not None and not args.credential_json.is_absolute():
        parser.error("--credential-json requires an absolute server path")
    if args.benchmark_run is not None:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,70}", args.benchmark_run):
            parser.error("--benchmark-run requires a simple run name")
        if args.credential_json is None or args.exclude_manifest is None or not args.exclude_manifest.is_absolute():
            parser.error("--benchmark-run requires --credential-json and an absolute --exclude-manifest")
    elif args.exclude_manifest is not None:
        parser.error("--exclude-manifest requires --benchmark-run")
    try:
        interactive = not args.probe and args.credential_json is None
        if interactive and not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise RelayError("Run the trial in an interactive local terminal.")
        proxy = proxy_connection()
        if proxy is not None:
            proxy.close()
        options = ssh_options(args.host, args.user, args.known_hosts)
        relay_directory = args.remote_root / "api-relay"
        preflight = [*options, "-nT", args.host, remote_preflight(relay_directory)]
        denied_variables = {
            "OPENAI_API_KEY", "NURSE_OPENAI_API_KEY", "HTTPS_PROXY", "ALL_PROXY", "HTTP_PROXY",
        }
        child_env = {
            name: value for name, value in os.environ.items() if name.upper() not in denied_variables
        }
        if subprocess.run(preflight, env=child_env, check=False).returncode:
            raise RelayError("Could not verify the private relay directory on the SSH server.")
        run_id = secrets.token_hex(8)
        path = str(relay_directory / f"{run_id}.sock")
        if len(path.encode("utf-8")) > 107:
            raise RelayError("The remote socket pathname exceeds the Unix socket limit.")
        with local_relay() as port:
            command = [
                *options, "-tt" if interactive else "-nT",
                "-R", f"{path}:127.0.0.1:{port}",
                args.host,
                remote_trial(
                    path, run_id, args.model, remote_root=args.remote_root, remote_dataset=args.remote_dataset,
                    remote_python=args.remote_python, probe=args.probe, credential_json=args.credential_json,
                    benchmark_run=args.benchmark_run, exclude_manifest=args.exclude_manifest,
                    benchmark_workers=args.benchmark_workers, max_pending=args.max_pending,
                ),
            ]
            return subprocess.run(command, env=child_env, check=False).returncode
    except RelayError as error:
        print(error, file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    except OSError:
        print("Could not start the local relay or OpenSSH.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
