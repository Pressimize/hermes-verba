"""CrispASR stage against a fixture server with CrispASR's answer shapes. No real server, no model."""

import io
import logging
import math
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import support  # noqa: F401
from cloud_support import SECRET, profile
from server_support import FakeServer
from verba import catalogs, crispasr
from verba.decode import find_ffmpeg
from verba.provider import VerbaProvider


def write_wav(path, amplitude=6000):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"".join(struct.pack("<h", int(amplitude * math.sin(i / 6))) for i in range(8000)))
    return str(path)


class CrispASRTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dir = Path(work.name)
        self.audio = write_wav(self.dir / "speech.wav")
        profile(self, CRISPASR_API_KEY=SECRET)
        self.server = FakeServer(self)
        self.server.route("/v1/audio/transcriptions", {"text": " Guten Tag. "})
        self.server.route("/v1/models", {"object": "list", "data": [{
            "id": "/srv/models/cohere-transcribe-2-nano-q8.gguf", "object": "model", "owned_by": "crispasr"}]})
        self.stage = crispasr.CrispASR(cache=catalogs.Cache(lambda: self.dir / "catalog"))

    def options(self, **extra):
        return dict({"base_url": self.server.url}, **extra)

    def hear(self, path=None, language=None, model=None, **options):
        return self.stage.transcribe(path or self.audio, language=language, prompt="geheim", model=model,
                                     options=self.options(vocabulary=["x"], **options), timeout=10)

    def part(self, name):
        body = self.server.requests[-1][3]
        start = body.index(f'name="{name}"'.encode())
        value = body[body.index(b"\r\n\r\n", start) + 4:]
        return value[:value.index(b"\r\n--")]

    def test_multipart_request(self):
        for language, sent in ((None, b"auto"), ("de", b"de"), ("en", b"en")):
            self.assertEqual(self.hear(language=language), " Guten Tag. ")
            self.assertEqual(self.part("language"), sent)
        method, path, headers, body = self.server.requests[-1]
        self.assertEqual((method, path), ("POST", "/v1/audio/transcriptions"))
        self.assertEqual(headers["Authorization"], f"Bearer {SECRET}")
        self.assertEqual(self.part("model"), b"cohere-transcribe-2-nano-q8")
        self.assertEqual(self.part("response_format"), b"json")
        self.assertEqual(self.part("file"), Path(self.audio).read_bytes())
        self.assertNotIn(b"geheim", body)  # Cohere takes no prompt or vocabulary
        self.hear(model="my-own.gguf")
        self.assertEqual(self.part("model"), b"my-own.gguf")

    @unittest.skipUnless(find_ffmpeg(), "needs ffmpeg with libopus")
    def test_ogg_arrives_as_wav(self):
        ogg = str(self.dir / "voice.ogg")
        subprocess.run([find_ffmpeg(), "-v", "error", "-i", self.audio, "-c:a", "libopus", ogg], check=True)
        self.hear(ogg)
        with wave.open(io.BytesIO(self.part("file"))) as sent:
            self.assertEqual((sent.getframerate(), sent.getnchannels(), sent.getsampwidth()), (16000, 1, 2))
            self.assertGreater(sent.getnframes(), 7000)

    def test_discovery_keeps_the_file_name_only(self):
        self.stage.refresh_catalog(self.options())
        found = self.stage.catalog(self.options())
        self.assertEqual([item["id"] for item in found["models"]], ["cohere-transcribe-2-nano-q8.gguf"])
        self.assertIsNone(self.stage.catalog(self.options(base_url="http://10.0.0.9"))["fetched_at"])

    def chain(self, path=None, **settings):
        class Local:
            remote = False

            def is_available(self):
                return True

            def transcribe(self, path, **kwargs):
                return "lokal"

        chain = [dict(self.options(), stage="crispasr", enabled=True, cloud_opt_in=True, timeout=0.2),
                 {"stage": "local", "enabled": True}]
        settings = dict({"local_only": False, "chain": chain}, **settings)
        provider = VerbaProvider(lambda: settings, {"crispasr": self.stage, "local": Local()},
                                 cancelled=lambda: False)
        return provider.transcribe(path or self.audio, language="auto")

    def test_fallback(self):
        with self.assertLogs(level=logging.DEBUG) as logs:
            logging.getLogger().debug("start")
            self.assertEqual(self.chain()["transcript"], "Guten Tag.")
            for reply, status, expected in ((SECRET.encode(), 503, "server_error"), (SECRET.encode(), 401, "auth"),
                                            (b"<html>", 200, "bad_response")):
                self.server.route("/v1/audio/transcriptions", reply, status)
                result = self.chain()
                self.assertEqual((result["transcript"], result["attempts"][0]["status"]), ("lokal", expected))
            self.server.route("/v1/audio/transcriptions", {"text": "spät"}, delay=0.6)
            result = self.chain()
            self.assertEqual((result["transcript"], result["attempts"][0]["status"]), ("lokal", "timeout"))
        self.assertNotIn(SECRET, "".join(logs.output))

    def test_no_speech_ends_the_chain(self):
        self.server.route("/v1/audio/transcriptions", {"text": ""})
        self.assertTrue(self.chain()["no_speech"])

    def test_silence_unverified_audio_and_local_only_are_never_uploaded(self):
        self.assertTrue(self.chain(write_wav(self.dir / "quiet.wav", amplitude=0))["no_speech"])
        unknown = self.dir / "noise.bin"
        unknown.write_bytes(b"not audio")
        self.assertEqual(self.chain(str(unknown))["attempts"][0]["status"], "silence_unverified")
        self.assertEqual(self.chain(local_only=True)["attempts"][0]["status"], "blocked_local_only")
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
