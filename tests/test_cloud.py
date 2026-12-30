import base64
import json
import math
import os
import struct
import tempfile
import unittest
import wave
from unittest import mock

import support  # noqa: F401
from cloud_support import SECRET, Opener, Reply, profile
from verba import cloud, cloud_stt
from verba.provider import VerbaProvider


class CloudSttTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "private-name.wav")
        with wave.open(self.path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 5))) for i in range(1600)))
        profile(self, **{name: SECRET for name in
                         ("GROQ_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY", "FISH_API_KEY")})

    def run_stage(self, name, reply=None, **kwargs):
        opener = Opener(reply or {"text": " hallo "})
        kwargs.setdefault("language", "de")
        text = cloud_stt.STAGES[name](opener).transcribe(self.path, **kwargs)
        return text, opener.requests[0]

    def status(self, name, reply=None, path=None, **kwargs):
        stage = cloud_stt.STAGES[name](Opener(reply or {"text": "x"}))
        with self.assertRaises(cloud.StageError) as caught:
            stage.transcribe(path or self.path, language="de", **kwargs)
        self.assertNotIn(SECRET, str(caught.exception))
        return caught.exception.status

    def test_requests(self):
        hosts = {"groq": "api.groq.com/openai/v1/audio/transcriptions",
                 "mistral": "api.mistral.ai/v1/audio/transcriptions",
                 "openrouter": "openrouter.ai/api/v1/audio/transcriptions",
                 "fish-audio": "api.fish.audio/v1/asr"}
        for name, url in hosts.items():
            with self.subTest(name):
                text, request = self.run_stage(name, options={"vocabulary": ["Kubernetes", "Grafana"]})
                self.assertEqual((text, request.full_url), (" hallo ", "https://" + url))
                self.assertEqual(request.get_header("Authorization"), "Bearer " + SECRET)
                self.assertNotIn(b"private-name", request.data)
                self.assertNotIn(SECRET.encode(), request.data)

    def test_vendor_specific_fields(self):
        _, request = self.run_stage("groq", prompt="Kubernetes")
        for part in (b"whisper-large-v3-turbo", b'name="language"\r\n\r\nde', b"Kubernetes", b'filename="audio.wav"'):
            self.assertIn(part, request.data)
        _, request = self.run_stage("mistral", options={"vocabulary": ["Kubernetes", "Grafana"]}, language=None)
        self.assertEqual(request.data.count(b'name="context_bias"'), 2)
        self.assertNotIn(b'name="language"', request.data)
        _, request = self.run_stage("fish-audio", options={"vocabulary": ["Grafana"]})
        self.assertEqual(request.get_header("Model"), "transcribe-2-pro")
        self.assertIn(b'name="audio"', request.data)
        self.assertIn(b'name="keyterms"\r\n\r\nGrafana', request.data)
        _, request = self.run_stage("fish-audio", model="transcribe-1-pro", options={"vocabulary": ["Grafana"]})
        self.assertNotIn(b"keyterms", request.data)

    def test_openrouter_sends_keyterms_or_a_prompt_by_model(self):
        _, request = self.run_stage("openrouter", options={"vocabulary": ["Grafana"]})
        body = json.loads(request.data)
        self.assertEqual((body["model"], body["language"], body["keyterms"], body["input_audio"]["format"]),
                         ("mistralai/voxtral-mini-transcribe-3-1", "de", ["Grafana"], "wav"))
        with open(self.path, "rb") as source:
            self.assertEqual(base64.b64decode(body["input_audio"]["data"]), source.read())
        _, request = self.run_stage("openrouter", model="openai/whisper-large-v3", options={"vocabulary": ["Grafana"]})
        body = json.loads(request.data)
        self.assertEqual((body["prompt"], "keyterms" in body), ("Grafana", False))

    def test_failures_are_one_fixed_word(self):
        for name in cloud_stt.STAGES:
            with self.subTest(name):
                for reply, expected in ((401, "auth"), (429, "rate_limited"), (503, "server_error"),
                                        (b"<html>", "bad_response"), ({"error": SECRET}, "bad_response"),
                                        ({"text": None}, "bad_response"), (Reply(b"{", length=9), "bad_response"),
                                        (TimeoutError(SECRET), "timeout"), (OSError(SECRET), "network")):
                    self.assertEqual(self.status(name, reply), expected)

    def test_models_of_another_vendor_and_retired_ones_are_refused_before_sending(self):
        for name, model in (("groq", "voxtral-mini-transcribe-3-1"), ("fish-audio", "transcribe-1"),
                            ("openrouter", "whisper-large-v3"), ("mistral", "auto")):
            self.assertEqual(self.status(name, model=model), "unsupported_model")

    def test_only_verified_containers_and_sizes_upload(self):
        other = os.path.join(self.dir.name, "a.m4a")
        with open(other, "wb") as out:
            out.write(b"\x00\x00\x00\x18ftypM4A ")
        self.assertEqual(self.status("groq", path=other), "unsupported_audio")
        with mock.patch.object(cloud_stt, "MAX_UPLOAD_BYTES", 10):
            self.assertEqual(self.status("groq"), "too_large")

    def test_keys_come_from_the_profile_scope_only(self):
        profile(self)  # this profile has no keys, the process environment has another's
        for name, stage in cloud_stt.STAGES.items():
            self.assertFalse(stage().is_available())
            self.assertEqual(self.status(name), "no_key")

    def provider(self, opener, names=("groq", "mistral"), **settings):
        stages = {name: cloud_stt.STAGES[name](opener) for name in names}
        settings.setdefault("chain", [{"stage": n, "enabled": True, "cloud_opt_in": True} for n in names])
        return VerbaProvider(lambda: settings, stages, cancelled=lambda: False)

    def test_local_only_and_missing_opt_in_never_read_keys_or_send(self):
        opener = Opener({"text": "x"})
        names = tuple(cloud_stt.STAGES)
        chain = [{"stage": n, "enabled": True} for n in names]
        with mock.patch.object(cloud, "secret", side_effect=AssertionError("key read")):
            for settings, status in (({}, "blocked_local_only"), ({"local_only": False}, "needs_opt_in")):
                provider = self.provider(opener, names, chain=chain, **settings)
                self.assertFalse(provider.is_available())
                result = provider.transcribe(self.path)
                self.assertEqual({a["status"] for a in result["attempts"]}, {status})
        self.assertEqual(opener.requests, [])

    def test_chain_falls_back_and_reports_without_secrets(self):
        opener = Opener(429, {"text": "hallo"})
        with self.assertLogs("verba", "INFO") as logs:
            result = self.provider(opener, local_only=False).transcribe(self.path, language="de")
        self.assertEqual(([a["status"] for a in result["attempts"]], result["transcript"]),
                         (["rate_limited", "ok"], "hallo"))
        failed = self.provider(Opener(401), local_only=False).transcribe(self.path)
        self.assertEqual(failed["error"], "Verba failed: groq=auth, mistral=auth")
        self.assertNotIn(SECRET, str(logs.output) + str(result) + str(failed))

    def test_empty_transcript_ends_the_chain(self):
        opener = Opener({"text": "  "})
        result = self.provider(opener, local_only=False).transcribe(self.path)
        self.assertEqual((result["success"], result.get("no_speech"), len(opener.requests)), (True, True, 1))


if __name__ == "__main__":
    unittest.main()
