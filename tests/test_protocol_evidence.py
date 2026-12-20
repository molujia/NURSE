import unittest
from dataclasses import replace

from nurse_stat_neural.frozen.protocol_evidence import Span, Window, rpc_evidence, storage_evidence


def frame(entries, *, logs=(), ref="A", uid="pod-a", namespace="test"):
    members = {"client": {"service": "purchase", "uid": uid, "namespace": namespace},
               "peer": {"service": "ledger", "uid": "pod-b", "namespace": namespace},
               "second": {"service": "backup", "uid": "pod-c", "namespace": "elsewhere"}}
    return Window(0, 10, tuple(entries), tuple(logs), members, ref)


def rpc_events(mode):
    template = {"rpc.system": "grpc", "rpc.service": "sales.PlaceOrder", "rpc.method": "Write"}
    for idx in range(4):
        attrs = template | ({"net.sock.peer.port": 7443} if mode == "healthy" else {})
        if mode in {"different-port", "same-port"}:
            port = 9090 if mode == "different-port" else 7443
            attrs["otel.status_description"] = f"transport: dial tcp 198.51.100.8:{port}: i/o timeout"
        elif mode == "no-endpoint":
            attrs["otel.status_description"] = "general deadline"
        yield Span(str(idx), "client", None, 1, 3, "purchase", "pod-a", 3, attrs, mode != "healthy")
        if mode in {"healthy", "peer-error", "forwarded-error"}:
            yield Span(str(idx), "server", "client", 1.1, 2.9, "ledger", "pod-b", 2, template, mode != "healthy")
        if mode == "forwarded-error":
            yield Span(str(idx), "downstream", "server", 1.2, 2.8, "ledger", "pod-b", 3, template, True)


class ProtocolEvidenceTests(unittest.TestCase):
    candidates = ("purchase", "ledger", "backup")

    def test_client_and_server_hypotheses_on_different_services(self):
        healthy = frame(rpc_events("healthy"))
        for mode, flags in (("different-port", (True, False)), ("peer-error", (False, True))):
            with self.subTest(mode=mode):
                evidence, = rpc_evidence(healthy, frame(rpc_events(mode), ref="B"), self.candidates)
                self.assertEqual((evidence.caller, evidence.peer), ("purchase", "ledger"))
                self.assertEqual((evidence.transport_port_drift, evidence.peer_terminal_error), flags)
                self.assertGreaterEqual(len(evidence.references), 6)

    def test_same_port_missing_peer_and_forwarded_error_are_ambiguous(self):
        healthy = frame(rpc_events("healthy"))
        for mode in ("same-port", "no-endpoint", "forwarded-error"):
            with self.subTest(mode=mode):
                self.assertFalse(rpc_evidence(healthy, frame(rpc_events(mode)), self.candidates))

    def test_store_evidence_needs_repeated_unique_peer_and_preserves_emitter(self):
        calls = [Span(str(i), "client", None, 1, 3, "purchase", "pod-a", 3,
                      {"db.system.name": "redis", "server.address": "ledger.test.svc.cluster.local"}, False)
                 for i in range(4)]
        healthy = frame(calls, logs=({"service": "purchase", "uid": "pod-a", "time": 2, "message": "ready"},))
        errors = tuple({"service": "purchase", "uid": "pod-a", "time": i + 2,
                        "message": "store said NOREPLICAS Not enough good replicas to write"} for i in range(3))
        incident = frame(calls, logs=errors + errors, ref="B")
        stable, active, coverage = storage_evidence(healthy, incident, self.candidates)
        self.assertFalse(stable)
        self.assertEqual(len(active), 3)
        self.assertEqual({(row.observer, row.peer) for row in active}, {("purchase", "ledger")})
        self.assertEqual(coverage, ("purchase",))
        self.assertFalse(storage_evidence(healthy, incident, self.candidates, masked=True)[1])
        wrong = replace(calls[0], attrs={"db.system": "redis", "server.address": "backup.external.invalid"})
        ambiguous = frame([wrong, *calls[1:]], logs=errors, ref="C")
        self.assertFalse(storage_evidence(healthy, ambiguous, self.candidates)[1])


if __name__ == "__main__":
    unittest.main()
