"""Bounded agent interfaces. All decisions remain program-validated."""

import http.client
import json
import socket
import ssl
import urllib.error
import urllib.request
from functools import partial
from time import sleep


INSTRUCTIONS = {
    "investigator": (
        "Choose a bounded diagnostic check that distinguishes two incident explanations. "
        "Use only the supplied candidate services, available metrics and registered test forms. "
        "Return a JSON object with 'checks', each containing 'service', 'alternative_service', "
        "'metric', 'direction' (1 or -1), 'delta_scales' (1, 2 or 3), and 'question'. "
        "Do not guess numeric outcomes. Return an empty checks list when evidence is exhausted."
    ),
    "reporter": (
        "Select relevant permitted findings for an engineering handoff. Return JSON with "
        "'selected' as a list of supplied finding IDs. Observed changes, inconclusive checks, "
        "and ranking updates retain their supplied statuses. Do not supply replacement prose."
    ),
    "archivist": (
        "Suggest checks worth replaying against separately verified incidents. Return JSON with "
        "'suggestions' as a list of supplied test IDs. No reclassification or ground truth."
    ),
    "startup_statistics": (
        "Interpret the measured false activation and coverage in disjoint healthy windows. "
        "Identify cases where measurement noise or missing data could mislead attribution or propagation. "
        "Return {'notes': {check_id: note}} using only supplied IDs. No changes to thresholds or case eligibility."
    ),
    "startup_attribution": (
        "For observed dependency signals, propose the competing explanations that could cause a caller to report "
        "a fault about a different component. Describe the expected results of true-target, alternate, sham and "
        "identity-masked controls. Return {'notes': {mechanism_id: note}} using the supplied IDs."
    ),
    "startup_propagation": (
        "For observed relationships, propose competing causal directions and which observed effects would distinguish "
        "them after a registered intervention. Include sham and recovery predictions. "
        "Return {'notes': {mechanism_id: note}} using the supplied IDs."
    ),
    "startup_review": (
        "Explain the screened development evidence, including plausible competing hypotheses and gaps. "
        "Suggest what a follow-up contrast could distinguish using registered control types. "
        "Return {'notes': {group_id: note}} using supplied IDs. Do not approve a rule or change a result."
    ),
}


class AgentError(RuntimeError):
    pass


TRANSIENT_TRANSPORT_ERRORS = (
    TimeoutError, ConnectionResetError, BrokenPipeError, ssl.SSLEOFError,
    http.client.RemoteDisconnected,
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _RelayHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, *, relay_path, timeout):
        self.tls_context = ssl.create_default_context()
        self.tls_context.set_alpn_protocols(["http/1.1"])
        super().__init__(host, timeout=timeout, context=self.tls_context)
        self.relay_path = relay_path

    def connect(self):
        if (self.host, self.port) != ("api.openai.com", 443):
            raise OSError("The SSH relay only connects to api.openai.com:443.")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(self.timeout)
            stream.connect(str(self.relay_path))
            self.sock = self.tls_context.wrap_socket(stream, server_hostname=self.host)


class _RelayHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, relay_path):
        super().__init__()
        self.connection = partial(_RelayHTTPSConnection, relay_path=relay_path)

    def https_open(self, request):
        return self.do_open(self.connection, request)


def _openai_opener(relay_path=None):
    if relay_path is None:
        return urllib.request.build_opener(_NoRedirect)
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _RelayHTTPSHandler(relay_path), _NoRedirect,
    )


def check_openai(relay_path=None):
    """Probe the configured HTTPS route without an API credential."""
    try:
        with _openai_opener(relay_path).open("https://api.openai.com/v1/models", timeout=20) as response:
            return response.status
    except urllib.error.HTTPError as error:
        status = error.code
        error.close()
        if status == 401:
            return status
        raise AgentError(f"OpenAI probe received unexpected HTTP {status}") from None
    except (OSError, ValueError):
        raise AgentError("OpenAI probe did not complete a verified HTTPS request") from None


class OpenAIAgents:
    def __init__(self, read_key, model="gpt-4o-mini", *, relay_path=None):
        self.read_key = read_key
        self.model = model
        self.calls = []
        self.opener = _openai_opener(relay_path)

    def _request(self, request, role):
        retry_delays = (2, 4)
        for attempt in range(len(retry_delays) + 1):
            try:
                with self.opener.open(request, timeout=45) as response:
                    return json.load(response), attempt + 1
            except urllib.error.HTTPError as error:
                status = error.code
                error.close()
                raise AgentError(f"OpenAI {role} request failed with HTTP {status}") from None
            except (OSError, http.client.HTTPException) as error:
                cause = error.reason if isinstance(error, urllib.error.URLError) else error
                if attempt == len(retry_delays) or not isinstance(cause, TRANSIENT_TRANSPORT_ERRORS):
                    raise AgentError(f"OpenAI {role} transport failed ({type(cause).__name__})") from None
                sleep(retry_delays[attempt])
            except ValueError:
                raise AgentError(f"OpenAI {role} returned an invalid HTTP response body") from None

    def reply(self, role, payload):
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": INSTRUCTIONS[role]},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": 500,
            "temperature": 0,
        }).encode()
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.read_key()}",
            },
        )
        result, attempts = self._request(request, role)
        try:
            parsed = json.loads(result["choices"][0]["message"]["content"])
            if not isinstance(parsed, dict):
                raise ValueError("expected a JSON object")
        except (KeyError, IndexError, TypeError, ValueError):
            raise AgentError(f"OpenAI {role} returned an invalid JSON object") from None
        self.calls.append({
            "role": role, "model": result.get("model", self.model),
            "usage": result.get("usage", {}), "provider": "openai",
            "transport_attempts": attempts,
        })
        return parsed


class FixtureAgents:
    """Deterministic responses for exercising the full pipeline without API calls."""

    def __init__(self):
        self.calls = []

    def reply(self, role, payload):
        self.calls.append({"role": role, "provider": "fixture"})
        if role == "reporter":
            return {"selected": [entry["id"] for entry in payload["findings"]]}
        if role == "archivist":
            return {"suggestions": payload["test_ids"]}
        checks = []
        candidates = payload["candidates"]
        for candidate in candidates:
            alternatives = [entry for entry in candidates if entry["service"] != candidate["service"]]
            if not alternatives:
                break
            for metric in candidate["metrics"]:
                pair = (candidate["service"], metric)
                if pair in payload["tested"]:
                    continue
                checks.append({
                    "service": candidate["service"], "alternative_service": alternatives[0]["service"],
                    "metric": metric, "direction": 1, "delta_scales": 2,
                    "question": "Does the current local signal exceed its normal reference?",
                })
                break
            if len(checks) == payload["limit"]:
                break
        return {"checks": checks}
