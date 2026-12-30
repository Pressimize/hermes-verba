"""Catalogs with offline vendor fixtures. Nothing here reaches a network."""

import importlib
import json
import tempfile
import unittest
from pathlib import Path

from cloud_support import SECRET, Reply, profile
from support import plugin

catalogs = importlib.import_module(plugin.__name__ + ".catalogs")
routing = importlib.import_module(plugin.__name__ + ".routing")


class Vendor:
    """Answers by URL prefix; a list of replies is used up in order. Anything else fails the test."""

    def __init__(self, replies=()):
        self.replies, self.requests = dict(replies), []

    def open(self, request, timeout=None):
        self.requests.append(request)
        for prefix, reply in sorted(self.replies.items(), key=lambda item: -len(item[0])):
            if request.full_url.startswith(prefix):
                if isinstance(reply, list):
                    reply = reply.pop(0) if len(reply) > 1 else reply[0]
                if isinstance(reply, BaseException):
                    raise reply
                return Reply(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
        raise AssertionError(f"unexpected request to {request.full_url}")

    def urls(self):
        return [request.full_url for request in self.requests]


class CatalogCase(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)

    def stage(self, cls, replies=(), folder=None):
        self.vendor = Vendor(replies)
        return cls(self.vendor, cache=catalogs.Cache(lambda: folder or self.folder))

    @staticmethod
    def ids(stage, kind="models", options=None):
        return [item["id"] for item in stage.catalog(options)[kind]]

    @staticmethod
    def record(stage, model_id):
        return next(item for item in stage.catalog()["models"] if item["id"] == model_id)


cloud_stt = importlib.import_module("verba.cloud_stt")
KEYS = {"GROQ_API_KEY": SECRET, "MISTRAL_API_KEY": SECRET, "OPENROUTER_API_KEY": SECRET, "FISH_API_KEY": SECRET}


class CatalogTest(CatalogCase):
    def setUp(self):
        super().setUp()
        profile(self, **KEYS)
        self.wav = self.folder / "a.wav"
        self.wav.write_bytes(b"RIFF\0\0\0\0WAVE" + b"\0" * 32)

    def groq(self):
        stage = self.stage(cloud_stt.Groq, {"https://api.groq.com/openai/v1/models": {"data": [
            {"id": "whisper-large-v4", "active": True}, {"id": "whisper-large-v3", "active": False},
            {"id": "distil-whisper-large-v3-en", "active": True}, {"id": "llama-9", "active": True}]}})
        stage.refresh_catalog()
        return stage

    def test_nothing_is_fetched_until_a_refresh(self):
        stage = self.stage(cloud_stt.Groq)
        self.assertEqual(self.ids(stage), list(cloud_stt.Groq.models))
        with self.assertRaises(routing.StageError):
            stage.info("whisper-large-v4")
        self.assertEqual(self.vendor.requests, [])

    def test_groq_models_are_filtered_and_usable(self):
        stage = self.groq()
        self.assertIn("whisper-large-v4", self.ids(stage))
        self.assertNotIn("llama-9", self.ids(stage))
        self.assertTrue(self.record(stage, "whisper-large-v3")["deprecated"])
        self.assertFalse(self.record(stage, "whisper-large-v3-turbo")["listed"])
        with self.assertRaises(routing.StageError) as raised:
            stage.info("distil-whisper-large-v3-en", "de")
        self.assertEqual(raised.exception.status, "unsupported_language")
        self.vendor.replies = {"https://api.groq.com/openai/v1/audio/transcriptions": {"text": "hallo"}}
        self.assertEqual(stage.transcribe(str(self.wav), language="de", model="whisper-large-v4"), "hallo")
        self.assertIn(b"whisper-large-v4", self.vendor.requests[-1].data)

    def test_cache_belongs_to_key_and_profile_and_holds_no_key(self):
        self.groq()
        self.assertNotIn(SECRET, (self.folder / "groq.json").read_text(encoding="utf-8"))
        other = self.stage(cloud_stt.Groq, folder=self.folder / "other-profile")
        self.assertNotIn("whisper-large-v4", self.ids(other))
        profile(self, GROQ_API_KEY="another-key")
        self.assertNotIn("whisper-large-v4", self.ids(self.stage(cloud_stt.Groq)))

    def test_a_failed_refresh_keeps_the_old_list(self):
        stage = self.groq()
        self.vendor.replies = {"https://api.groq.com/": {"data": "nonsense " + SECRET}}
        with self.assertRaises(routing.StageError) as raised:
            stage.refresh_catalog(force=True)
        self.assertNotIn(SECRET, str(raised.exception))
        self.assertIn("whisper-large-v4", self.ids(stage))

    def test_mistral_offline_models_only(self):
        def model(model_id, **extra):
            return {"id": model_id, "capabilities": dict({"audio_transcription": True}, **extra)}

        stage = self.stage(cloud_stt.Mistral, {"https://api.mistral.ai/v1/models": {"data": [
            model("voxtral-new"), model("voxtral-live", audio_transcription_realtime=True),
            dict(model("voxtral-english"), audio_transcription_capabilities={"languages": ["en"]})]}})
        stage.refresh_catalog()
        self.assertIn("voxtral-new", self.ids(stage))
        self.assertNotIn("voxtral-live", self.ids(stage))
        with self.assertRaises(routing.StageError):
            stage.info("voxtral-english", "de")

    def test_openrouter_batch_models_are_left_out_and_keyterms_follow_the_model(self):
        def details(model_id, **parameters):
            return {"id": model_id, "output_modalities": [
                {"type": "transcription", "supported_parameters": parameters}]}

        stage = self.stage(cloud_stt.OpenRouter, {
            "https://openrouter.ai/api/v1/models?": {"data": [
                {"id": "new/stt"}, {"id": "new/stt:batch"}, {"id": "plain/stt", "expiration_date": "2027-02-01"}]},
            "https://openrouter.ai/api/v1/audio/transcriptions/models": {"data": [
                details("new/stt", keyterms={"type": "array"}), details("plain/stt")]}})
        stage.refresh_catalog()
        self.assertFalse(any(r.has_header("Authorization") for r in self.vendor.requests))
        self.assertNotIn("new/stt:batch", self.ids(stage))
        self.assertTrue(self.record(stage, "plain/stt")["deprecated"])
        self.vendor.replies = {"https://openrouter.ai/api/v1/audio/transcriptions": {"text": "ok"}}
        for model, field in (("new/stt", "keyterms"), ("plain/stt", "prompt")):
            stage.transcribe(str(self.wav), language=None, model=model, options={"vocabulary": ["Terraform"]})
            self.assertIn(field, json.loads(self.vendor.requests[-1].data))

    def test_fish_has_no_discovery(self):
        stage = self.stage(cloud_stt.FishAudio)
        stage.refresh_catalog(force=True)
        self.assertEqual((self.vendor.requests, stage.catalog()["discovery"]), ([], []))
        self.assertEqual(self.ids(stage), list(cloud_stt.FishAudio.models))


if __name__ == "__main__":
    unittest.main()
