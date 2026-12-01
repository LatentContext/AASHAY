"""AashayClient against a small local stand-in server: sign-in cookie, request bodies, parsing, errors (no models, no network)."""
import base64
import http.server
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aashay_lm.client import AashayClient, AashayError  # noqa: E402

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
SEEN = []


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, payload, cookie=False):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if cookie:
            self.send_header("Set-Cookie", "aac_session=abc; Path=/; HttpOnly")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(200, {"status": "ok"}) if self.path == "/api/health" else self._send(404, {"detail": "no"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        SEEN.append((self.path, body, self.headers.get("Origin")))
        if self.path == "/api/auth/login":
            ok = body.get("username") == "u" and body.get("password") == "p"
            return self._send(200, {"service": "local"}, cookie=True) if ok else self._send(401, {"detail": "Username or password is incorrect."})
        if "aac_session=abc" not in (self.headers.get("Cookie") or ""):
            return self._send(401, {"detail": "Sign in to continue."})
        if self.path == "/predict_next":
            return self._send(200, {"suggestions": [{"word": "पानी"}, {"word": "खाना"}]})
        if self.path == "/api/unjumble":
            return self._send(200, {"unjumbled": ["मुझे", "पानी", "चाहिए"], "score": -1.5})
        if self.path == "/api/tts":
            return self._send(200, {"audio_b64": base64.b64encode(WAV).decode()})
        self._send(404, {"detail": "no"})


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = "http://127.0.0.1:%d" % cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_requires_sign_in_and_reports_server_errors(self):
        client = AashayClient(self.url)
        with self.assertRaises(AashayError) as raised:
            client.predict_next(["मुझे"])
        self.assertEqual(raised.exception.status, 401)
        with self.assertRaises(AashayError):
            client.sign_in("u", "wrong")
        with self.assertRaises(ValueError):
            client.sign_in("", "")

    def test_full_flow(self):
        client = AashayClient(self.url)
        self.assertEqual(client.health()["status"], "ok")
        client.sign_in("u", "p")
        self.assertEqual(client.predict_next(["मुझे"], "hi"), ["पानी", "खाना"])
        result = client.unjumble(["पानी", "चाहिए", "मुझे"], "hi")
        self.assertEqual(result["words"], ["मुझे", "पानी", "चाहिए"])
        self.assertEqual(result["score"], -1.5)
        self.assertEqual(client.speak("पानी", "hi"), WAV)
        path, body, origin = [x for x in SEEN if x[0] == "/predict_next"][-1]
        self.assertEqual(body["current_words"], ["मुझे"])
        self.assertEqual(origin, self.url)

    def test_credentials_from_environment_and_language_check(self):
        os.environ["AASHAY_USER"], os.environ["AASHAY_PASSWORD"] = "u", "p"
        try:
            client = AashayClient(self.url)
            client.sign_in()
            self.assertTrue(client.predict_next([], "gu"))
        finally:
            del os.environ["AASHAY_USER"], os.environ["AASHAY_PASSWORD"]
        with self.assertRaises(ValueError):
            AashayClient(self.url).predict_next([], "fr")


if __name__ == "__main__":
    unittest.main()
