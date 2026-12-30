"""Adapters against fake vendor modules; signatures and damaged files against the real ones."""

import importlib
import importlib.machinery
import importlib.util
import inspect
import math
import os
import struct
import sys
import tempfile
import threading
import types
import unittest
import wave
from pathlib import Path

from support import models

engines = importlib.import_module("verba.engines")
stages = importlib.import_module("verba.stages")
FIXTURES = {"de": "Bitte starte den Kubernetes Server neu.", "en": "Please restart the Kubernetes server."}


def write_wav(path, seconds=0.2, rate=16000, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(i / 6))) * channels
                                 for i in range(int(rate * seconds))))
    return str(path)


class FakeWhisper:
    calls, detected = [], "de"

    def __init__(self, folder, **kwargs):
        self.init = dict(kwargs, folder=folder)
        FakeWhisper.last = self

    def transcribe(self, path, **kwargs):
        FakeWhisper.calls.append(kwargs)
        language = kwargs["language"] or FakeWhisper.detected
        info = types.SimpleNamespace(language=language, all_language_probs=[("nl", 0.6), ("de", 0.3), ("en", 0.1)])
        return iter([types.SimpleNamespace(text=f" {FIXTURES.get(language, '')}")]), info


class Base(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        FakeWhisper.calls, FakeWhisper.detected = [], "de"
        self.fake_module("faster_whisper", WhisperModel=FakeWhisper)

    def fake_module(self, name, **attributes):
        """Replace one module only; restoring all of sys.modules would drop numpy."""
        fake = types.ModuleType(name)
        fake.__spec__ = importlib.machinery.ModuleSpec(name, None)
        fake.__dict__.update(attributes)
        original = sys.modules.get(name)
        sys.modules[name] = fake

        def restore():
            sys.modules.pop(name)
            if original is not None:
                sys.modules[name] = original

        self.addCleanup(restore)

    def run_whisper(self, language=None, options=None, **extra):
        return engines.Whisper(self.work, 2).transcribe(
            "x.wav", language=language, prompt=extra.get("prompt"), options=options or {}, timeout=5,
            cancel=extra.get("cancel"))


class WhisperTest(Base):
    def test_loads_int8_on_cpu_without_network(self):
        self.run_whisper("de")
        self.assertEqual(FakeWhisper.last.init, {"folder": str(self.work), "device": "cpu", "compute_type": "int8",
                                                 "cpu_threads": 2, "local_files_only": True})

    def test_german_and_english(self):
        for language, expected in FIXTURES.items():
            self.assertEqual(self.run_whisper(language, prompt="Kubernetes"), expected)
        self.assertEqual(FakeWhisper.calls[-1]["initial_prompt"], "Kubernetes")

    def test_options(self):
        self.run_whisper("de", {"beam_size": 2, "vad_filter": True, "hotwords": "Postgres", "prompt": "p"})
        call = FakeWhisper.calls[-1]
        self.assertEqual((call["beam_size"], call["vad_filter"], call["hotwords"], call["initial_prompt"]),
                         (2, True, "Postgres", "p"))

    def test_automatic_detection_stays_within_german_and_english(self):
        FakeWhisper.detected = "nl"
        self.assertEqual(self.run_whisper(), FIXTURES["de"])
        self.assertEqual([c["language"] for c in FakeWhisper.calls], [None, "de"])

    def test_cancel(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(TimeoutError):
            self.run_whisper("de", cancel=cancel)


class AudioTest(Base):
    def setUp(self):
        super().setUp()
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")

    def test_wav_is_mixed_to_mono_at_its_own_rate(self):
        rate, samples = engines.read_audio(write_wav(self.work / "s.wav", 0.5, 8000, 2))
        self.assertEqual((rate, len(samples)), (8000, 4000))

    def test_long_audio_is_cut_at_a_quiet_point(self):
        import numpy

        samples = numpy.ones(70 * 100, dtype="float32")
        samples[27 * 100:28 * 100] = 0
        parts = list(engines.windows(samples, 100))
        self.assertEqual(sum(map(len, parts)), len(samples))
        self.assertTrue(27 * 100 <= len(parts[0]) <= 28 * 100)
        self.assertTrue(all(len(p) <= 30 * 100 for p in parts))


class ParakeetTest(Base):
    def test_transducer_files_and_text(self):
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        made, rates = {}, []

        class Stream:
            result = types.SimpleNamespace(text=f" {FIXTURES['de']} ")

            def accept_waveform(self, rate, samples):
                rates.append(rate)

        class Recognizer:
            @staticmethod
            def from_transducer(**kwargs):
                made.update(kwargs)
                return types.SimpleNamespace(create_stream=Stream, decode_stream=lambda stream: None)

        self.fake_module("sherpa_onnx", OfflineRecognizer=Recognizer)
        text = engines.Parakeet(self.work, 3).transcribe(
            write_wav(self.work / "p.wav", rate=8000), language="de", prompt=None, options={}, timeout=5,
            cancel=None)
        self.assertEqual((text, rates, made["model_type"], made["num_threads"]),
                         (FIXTURES["de"], [8000], "nemo_transducer", 3))
        self.assertEqual(Path(made["encoder"]).name, "encoder.int8.onnx")


class CohereTest(Base):
    def setUp(self):
        super().setUp()
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        self.loaded, self.runs = [], []
        test = self

        class Session:
            def run(self, pcm, language=None):
                test.runs.append((len(pcm), str(pcm.dtype), language))
                return types.SimpleNamespace(text=f" {FIXTURES[language or 'de']} ")

        class Model:
            def __init__(self, path, **kwargs):
                test.loaded.append((Path(path).name, kwargs))

            def session(self, **kwargs):
                test.loaded.append(kwargs)
                return Session()

        self.fake_module("transcribe_cpp", Model=Model)

    def run_cohere(self, path, language=None, cancel=None):
        return engines.CohereTranscribe(self.work, 3).transcribe(
            path, language=language, prompt="ignored", options={}, timeout=5, cancel=cancel)

    def test_loads_the_pinned_file_on_the_cpu(self):
        self.run_cohere(write_wav(self.work / "a.wav"))
        meta = models.load_catalog()["cohere-transcribe/2.0-nano-q8"]
        self.assertEqual(self.loaded, [(meta["files"][0]["path"], {"backend": "cpu"}), {"n_threads": 3}])

    def test_language_is_passed_on_and_audio_becomes_16_khz_mono(self):
        path = write_wav(self.work / "a.wav", 0.5, 48000, 2)
        for language in ("de", "en", None):
            self.assertEqual(self.run_cohere(path, language), FIXTURES[language or "de"])
        self.assertEqual(self.runs, [(8000, "float32", code) for code in ("de", "en", None)])

    def test_long_audio_runs_in_windows_and_empty_audio_not_at_all(self):
        self.run_cohere(write_wav(self.work / "long.wav", 70, 8000), "en")
        self.assertEqual(sum(n for n, *_ in self.runs), 70 * 16000)
        self.assertTrue(len(self.runs) > 2 and all(n <= 30 * 16000 for n, *_ in self.runs))
        self.runs.clear()
        self.assertEqual(self.run_cohere(write_wav(self.work / "empty.wav", 0)), "")
        self.assertEqual(self.runs, [])

    def test_cancel(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(TimeoutError):
            self.run_cohere(write_wav(self.work / "a.wav"), cancel=cancel)
        self.assertEqual(self.runs, [])

    def test_resampling_keeps_speech_and_removes_what_would_alias(self):
        import numpy

        time = numpy.arange(48000) / 48000
        for hertz, expected in ((1000, 0.5), (12000, 0.0)):
            tone = (0.5 * numpy.sin(2 * numpy.pi * hertz * time)).astype("float32")
            out = engines.resample(tone, 48000)
            self.assertEqual(len(out), 16000)
            self.assertAlmostEqual(float(numpy.abs(out).max()), expected, delta=0.01)


class MetricTest(unittest.TestCase):
    def test_word_error_rate(self):
        self.assertEqual(engines.word_error_rate(FIXTURES["de"], FIXTURES["de"].lower()), 0)
        self.assertEqual(engines.word_error_rate("one two three four", "one too three"), 0.5)


class StageTest(Base):
    def setUp(self):
        super().setUp()
        meta = models.load_catalog()
        self.catalog = {}
        for model_id in ("faster-whisper/tiny", "faster-whisper/small"):
            data = model_id.encode()
            self.catalog[model_id] = dict(meta[model_id], files=[
                {"path": "model.bin", "size": len(data), "sha256": __import__("hashlib").sha256(data).hexdigest()}],
                required=[])
        self.store = models.Store(self.work / "store", self.catalog)
        for model_id in self.catalog:
            self.store.download(model_id, accept_license=True,
                                opener=lambda url, timeout, i=model_id: __import__("io").BytesIO(i.encode()))
        self.stage = stages.LocalStage("faster-whisper", lambda: self.store)

    def activate(self, model_id, rss):
        self.store.activate(model_id, lambda *a: {"peak_rss_bytes": rss})

    def transcribe(self, **kwargs):
        return self.stage.transcribe("x.wav", language="de", **kwargs)

    def test_unavailable_until_a_model_passed_its_test(self):
        self.assertFalse(self.stage.is_available())
        with self.assertRaises(models.ModelError):
            self.transcribe()
        self.activate("faster-whisper/tiny", 1)
        self.assertEqual((self.stage.is_available(), self.transcribe()), (True, FIXTURES["de"]))

    def test_model_is_cached_switched_and_pinned(self):
        self.activate("faster-whisper/tiny", 1)
        self.transcribe()
        first = FakeWhisper.last
        self.transcribe()
        self.assertIs(FakeWhisper.last, first)
        self.activate("faster-whisper/small", 2)
        self.transcribe()
        self.assertTrue(FakeWhisper.last.init["folder"].endswith("small"))
        self.transcribe(model="tiny")
        self.assertTrue(FakeWhisper.last.init["folder"].endswith("tiny"))
        with self.assertRaises(models.ModelError):
            self.transcribe(model="base")

    def test_auto_uses_measured_memory_only(self):
        self.activate("faster-whisper/tiny", 1)
        self.activate("faster-whisper/small", 10 ** 15)
        self.fake_module("psutil", virtual_memory=lambda: types.SimpleNamespace(available=10 ** 9))
        self.transcribe(model="auto")
        self.assertTrue(FakeWhisper.last.init["folder"].endswith("tiny"))

    def test_damaged_files_fail_the_stage(self):
        self.activate("faster-whisper/tiny", 1)
        (self.store.path("faster-whisper/tiny") / "model.bin").write_bytes(b"x" * len("faster-whisper/tiny"))
        with self.assertRaisesRegex(models.ModelError, "damaged"):
            self.transcribe()


def real(name):
    return importlib.util.find_spec(name) is not None


class RealLibraryTest(unittest.TestCase):
    """No weights: only that our calls match the installed API and junk is rejected cleanly."""

    def damaged(self, model_id):
        meta = models.load_catalog()[model_id]
        with tempfile.TemporaryDirectory() as work:
            for name in meta["required"]:
                Path(work, name).write_bytes(b"not a model")
            with self.assertRaisesRegex(models.ModelError, "model check failed"):
                models.run_worker(model_id, Path(work), meta, timeout=120)

    @unittest.skipUnless(real("faster_whisper"), "faster-whisper is not installed")
    def test_faster_whisper(self):
        from faster_whisper import WhisperModel

        inspect.signature(WhisperModel.__init__).bind(
            None, "dir", device="cpu", compute_type="int8", cpu_threads=1, local_files_only=True)
        inspect.signature(WhisperModel.transcribe).bind(
            None, "a.wav", language="de", initial_prompt=None, hotwords=None, beam_size=5, vad_filter=False)
        self.damaged("faster-whisper/tiny")

    @unittest.skipUnless(real("faster_whisper"), "faster-whisper is not installed")
    def test_faster_whisper_decodes_wav_paths(self):
        """The engine hands faster-whisper a path, so its own PyAV decoding must work. No weights."""
        from faster_whisper.audio import decode_audio

        with tempfile.TemporaryDirectory() as work:
            for rate, channels in ((16000, 1), (8000, 1), (44100, 2), (48000, 2)):
                with self.subTest(rate=rate, channels=channels):
                    path = write_wav(Path(work, f"{rate}-{channels}.wav"), 1.0, rate, channels)
                    samples = decode_audio(path, sampling_rate=16000)
                    self.assertEqual(samples.dtype.name, "float32")
                    self.assertAlmostEqual(len(samples), 16000, delta=160)
                    self.assertGreater(float(abs(samples).max()), 0.1)

    @unittest.skipUnless(real("sherpa_onnx"), "sherpa-onnx is not installed")
    def test_parakeet(self):
        import sherpa_onnx

        inspect.signature(sherpa_onnx.OfflineRecognizer.from_transducer).bind(
            encoder="e", decoder="d", joiner="j", tokens="t", num_threads=1,
            model_type="nemo_transducer", provider="cpu")
        self.damaged("parakeet/tdt-0.6b-v3-int8")


    @unittest.skipUnless(real("transcribe_cpp"), "transcribe-cpp is not installed")
    def test_cohere_transcribe(self):
        import transcribe_cpp

        inspect.signature(transcribe_cpp.Model.__init__).bind(None, "m.gguf", backend="cpu")
        inspect.signature(transcribe_cpp.Model.session).bind(None, n_threads=1)
        inspect.signature(transcribe_cpp.Session.run).bind(None, [0.0], language=None)
        self.damaged("cohere-transcribe/2.0-nano-q8")


@unittest.skipUnless(os.environ.get("VERBA_COHERE_GGUF") and real("transcribe_cpp"),
                     "set VERBA_COHERE_GGUF to the pinned model file")
class CohereWeightsTest(unittest.TestCase):
    """The real weights, offline: checksum, activation in the worker and a generated tone."""

    def test_install_activate_and_transcribe(self):
        model_id = "cohere-transcribe/2.0-nano-q8"
        source = Path(os.environ["VERBA_COHERE_GGUF"])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            store = models.Store(Path(work, "store"), models.load_catalog())
            store.download(model_id, accept_license=True, opener=lambda *a, **k: source.open("rb"))
            report = store.activate(model_id, models.run_worker)
            self.assertGreater(report["seconds_total"], 0)
            self.assertEqual(store.resolve("cohere-transcribe"), model_id)


class OfflineCheckTest(Base):
    """The real worker process with a stand-in engine package: activation, bench and no network."""

    def run_check(self, body, **kwargs):
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        package = self.work / "site" / "faster_whisper"
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text(
            "import socket, types\nclass WhisperModel:\n    def __init__(self, *a, **k):\n" + body +
            "    def transcribe(self, path, **k):\n"
            "        return iter([types.SimpleNamespace(text='one two')]), types.SimpleNamespace(language='en')\n",
            encoding="utf-8")
        sys.path.insert(0, str(package.parent))
        self.addCleanup(sys.path.remove, str(package.parent))
        sys.modules.pop("faster_whisper")  # the parent's stand-in is irrelevant to the child
        self.addCleanup(sys.modules.setdefault, "faster_whisper", types.ModuleType("faster_whisper"))
        meta = models.load_catalog()["faster-whisper/tiny"]
        return models.run_worker("faster-whisper/tiny", self.work, meta, timeout=120, **kwargs)

    def test_smoke_test_reports_measurements(self):
        report = self.run_check("        pass\n")
        self.assertGreater(report["seconds_total"], 0)
        self.assertIn("peak_rss_bytes", report)

    def test_bench_reports_word_error_rate(self):
        clip = write_wav(self.work / "clip.wav", 0.5)
        report = self.run_check("        pass\n", args={
            "bench": True, "language": "en", "input": clip, "reference": "one two three four"})
        self.assertEqual((report["transcript"], report["word_error_rate"], report["seconds_audio"]),
                         ("one two", 0.5, 0.5))

    def test_the_network_is_refused(self):
        with self.assertRaisesRegex(models.ModelError, "network access is disabled"):
            self.run_check("        socket.create_connection(('example.invalid', 443))\n")

class DependencyDeclaration(unittest.TestCase):
    def test_plugin_yaml_declares_what_the_engines_import(self):
        text = (models.PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8")
        declared = text.split("python_dependencies:", 1)[1]
        for modules in engines.REQUIRES.values():
            for module in modules:
                self.assertIn(f'"{module.replace("_", "-")}', declared)

    def test_plugin_yaml_excludes_the_pyav_that_breaks_faster_whisper(self):
        text = (models.PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8")
        self.assertIn('"av>=11,<19;', text)


if __name__ == "__main__":
    unittest.main()
