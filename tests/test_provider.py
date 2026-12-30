import math
import os
import struct
import tempfile
import unittest
import wave

import support  # noqa: F401
import verba
from verba.provider import VerbaProvider


class Stage:
    def __init__(self, text="hallo", remote=False):
        self.text, self.remote, self.seen = text, remote, []

    def is_available(self):
        return True

    def transcribe(self, path, **kwargs):
        self.seen.append(kwargs)
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


class ProviderTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def wav(self, amplitude, seconds=0.2):
        path = os.path.join(self.dir.name, f"{amplitude}.wav")
        with wave.open(path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(b"".join(struct.pack("<h", int(amplitude * math.sin(i / 5)))
                                     for i in range(int(16000 * seconds))))
        return path

    def provider(self, stages, **settings):
        settings.setdefault("chain", [{"stage": n, "enabled": True, "cloud_opt_in": True, "model": f"m-{n}"}
                                      for n in stages])
        return VerbaProvider(lambda: settings, stages, cancelled=lambda: False)

    def test_success_passes_language_prompt_and_own_model(self):
        stage = Stage()
        provider = self.provider({"a": stage})
        for hint, expected in (("de-DE", "de"), ("EN", "en"), ("auto", None), (None, None)):
            result = provider.transcribe(self.wav(8000), language=hint, prompt="Kubernetes", model="shared")
            self.assertEqual((result["success"], result["transcript"]), (True, "hallo"))
            self.assertEqual((stage.seen[-1]["language"], stage.seen[-1]["model"], stage.seen[-1]["prompt"]),
                             (expected, "m-a", "Kubernetes"))

    def test_other_languages_are_refused_before_any_stage(self):
        stage = Stage()
        result = self.provider({"a": stage}).transcribe(self.wav(8000), language="fr")
        self.assertFalse(result["success"])
        self.assertEqual(stage.seen, [])

    def test_silent_audio_reaches_no_stage(self):
        local, cloud = Stage(), Stage(remote=True)
        result = self.provider({"l": local, "c": cloud}, local_only=False).transcribe(self.wav(0))
        self.assertEqual((result["success"], result["transcript"], result["no_speech"]), (True, "", True))
        self.assertEqual(local.seen + cloud.seen, [])

    def test_empty_local_transcript_never_falls_back_to_cloud(self):
        cloud = Stage(remote=True)
        result = self.provider({"l": Stage("  "), "c": cloud}, local_only=False).transcribe(self.wav(8000))
        self.assertTrue(result["no_speech"])
        self.assertEqual(cloud.seen, [])

    def test_unverifiable_audio_stays_local(self):
        path = os.path.join(self.dir.name, "voice.ogg")
        with open(path, "wb") as out:
            out.write(b"OggS" + bytes(100))  # a header, not decodable audio
        cloud = Stage(remote=True)
        stages = {"l": Stage(RuntimeError("secret")), "c": cloud}
        result = self.provider(stages, local_only=False).transcribe(path)
        self.assertEqual([a["status"] for a in result["attempts"]], ["error", "silence_unverified"])
        self.assertEqual(cloud.seen, [])
        self.assertNotIn("secret", result["error"])

    def test_opted_in_cloud_fallback_for_audible_audio(self):
        stages = {"l": Stage(RuntimeError()), "c": Stage("cloud", remote=True)}
        result = self.provider(stages, local_only=False).transcribe(self.wav(8000))
        self.assertEqual(result["transcript"], "cloud")

    def test_register_has_no_usable_model_and_reads_config_live(self):
        config, registered = {}, []

        class Context:
            get_config = staticmethod(lambda key, default=None: config.get(key, default))
            register_transcription_provider = staticmethod(registered.append)
            register_cli_command = staticmethod(lambda *args: None)

        verba.register(Context())
        self.assertEqual((registered[0].name, registered[0].is_available()), ("verba", False))
        config["chain"] = [{"stage": "groq", "enabled": True}]
        result = registered[0].transcribe(self.wav(8000))
        self.assertEqual(result["attempts"][0]["status"], "blocked_local_only")


if __name__ == "__main__":
    unittest.main()
