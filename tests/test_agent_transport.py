"""Verify that relayed OpenAI calls keep endpoint TLS checks."""

import io
import json
import socket
import ssl
import unittest
import urllib.error
from unittest.mock import patch

from nurse_stat_neural import agents


class AgentTransportTests(unittest.TestCase):
    def test_transient_disconnect_retries_the_same_role(self):
        response = {"choices": [{"message": {"content": json.dumps({"selected": []})}}]}
        with patch.object(agents, "_openai_opener") as opener, patch.object(agents, "sleep") as delay:
            opener.return_value.open.side_effect = [
                ssl.SSLEOFError("test transport failure"),
                io.BytesIO(json.dumps(response).encode()),
            ]
            reporter = agents.OpenAIAgents(lambda: "synthetic-key")
            self.assertEqual(reporter.reply("reporter", {}), {"selected": []})
        self.assertEqual(reporter.calls[0]["transport_attempts"], 2)
        delay.assert_called_once_with(2)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX"), "Unix socket support")
    def test_tls_on_the_relay_uses_openai_identity_and_system_trust(self):
        with patch.object(agents.socket, "socket") as create_socket:
            relay = agents._RelayHTTPSConnection(
                "api.openai.com", relay_path="/private/openai.sock", timeout=20,
            )
            self.assertTrue(relay.tls_context.check_hostname)
            self.assertEqual(relay.tls_context.verify_mode, ssl.CERT_REQUIRED)
            with patch.object(relay.tls_context, "wrap_socket") as wrap_socket:
                relay.connect()
        stream = create_socket.return_value.__enter__.return_value
        stream.connect.assert_called_once_with("/private/openai.sock")
        wrap_socket.assert_called_once_with(stream, server_hostname="api.openai.com")
        self.assertIs(relay.sock, wrap_socket.return_value)

    def test_relay_rejects_destinations_outside_openai(self):
        relay = agents._RelayHTTPSConnection(
            "other.example", relay_path="/private/openai.sock", timeout=20,
        )
        with self.assertRaises(OSError), patch.object(agents.socket, "socket") as create_socket:
            relay.connect()
        create_socket.assert_not_called()

    def test_probe_does_not_need_credentials(self):
        with patch.object(agents, "_openai_opener") as opener:
            opener.return_value.open.side_effect = urllib.error.HTTPError(
                "https://api.openai.com/v1/models", 401, "unauthorized", None, None,
            )
            self.assertEqual(agents.check_openai("/private/openai.sock"), 401)
            opener.return_value.open.assert_called_once_with("https://api.openai.com/v1/models", timeout=20)
