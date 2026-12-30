import io
import math
import os
import random
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import support  # noqa: F401
from verba import decode
from verba.provider import VerbaProvider
from verba.silence import is_silent

FFMPEG = decode.find_ffmpeg()


def recording(amplitude, seconds=1.5, rate=16000):
    """Voiced harmonics with a gliding pitch, a syllable envelope and pauses. Generated, not recorded."""
    noise, phase, samples = random.Random(1), 0.0, []
    for i in range(int(rate * seconds)):
        t = i / rate
        phase += 2 * math.pi * (120 + 30 * math.sin(2 * math.pi * 1.3 * t)) / rate
        envelope = max(0.0, math.sin(2 * math.pi * 3 * t)) ** 0.5
        voice = sum(math.sin(k * phase) / k for k in range(1, 12))
        samples.append(int(amplitude * envelope * (voice + noise.uniform(-0.1, 0.1))))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


def encode(source, codec="libopus"):
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "voice.ogg"
        subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0",
                        "-c:a", codec, str(target)], input=source, check=True, timeout=30)
        return target.read_bytes()


class Stage:
    def __init__(self, remote):
        self.remote, self.calls = remote, 0

    def is_available(self):
        return True

    def transcribe(self, path, **kwargs):
        self.calls += 1
        if not self.remote:
            raise RuntimeError("local failed")
        return "cloud"


def run(data):
    """A failing local stage, then an opted-in cloud stage, on an Ogg file holding *data*."""
    local, cloud = Stage(False), Stage(True)
    chain = [{"stage": n, "enabled": True, "cloud_opt_in": True} for n in ("local", "cloud")]
    provider = VerbaProvider(lambda: {"chain": chain, "local_only": False},
                             {"local": local, "cloud": cloud}, cancelled=lambda: False)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "voice.ogg")
        Path(path).write_bytes(data)
        return provider.transcribe(path), local, cloud


class Base(unittest.TestCase):
    def assert_cloud_blocked(self, data):
        result, local, cloud = run(data)
        self.assertEqual([a["status"] for a in result["attempts"]], ["error", "silence_unverified"])
        self.assertEqual((local.calls, cloud.calls), (1, 0))


class MalformedTest(Base):
    def test_fabricated_ogg_stays_local(self):
        for data in (b"OggSOpusHeadOggSOggS", b"OggS" + bytes(100)):
            with self.subTest(size=len(data)):
                self.assert_cloud_blocked(data)


@unittest.skipUnless(FFMPEG, "ffmpeg not found")
class OggTest(Base):
    @classmethod
    def setUpClass(cls):
        cls.speech = encode(recording(6000))
        cls.silence = encode(recording(0))

    def test_speech_falls_back_to_cloud(self):
        result, local, cloud = run(self.speech)
        self.assertEqual((result["transcript"], local.calls, cloud.calls), ("cloud", 1, 1))

    def test_silence_reaches_no_stage(self):
        result, local, cloud = run(self.silence)
        self.assertEqual((result["no_speech"], local.calls, cloud.calls), (True, 0, 0))

    def test_damaged_or_other_codec_stays_local(self):
        flipped = bytearray(self.speech)
        flipped[len(flipped) // 2] ^= 0xFF
        cases = {"truncated": self.speech[:len(self.speech) * 2 // 3], "crc": bytes(flipped),
                 "truncated silence": self.silence[:-1], "vorbis": encode(recording(6000), "libvorbis")}
        for name, data in cases.items():
            with self.subTest(name):
                self.assert_cloud_blocked(data)

    def test_timeout_stays_local(self):
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("ffmpeg", 1)):
            self.assert_cloud_blocked(self.speech)

    def test_missing_decoder_stays_local(self):
        with mock.patch.dict("os.environ", {"FFMPEG_PATH": os.path.join("no", "ffmpeg")}):
            self.assertIsNone(decode.find_ffmpeg())
            self.assert_cloud_blocked(self.speech)


class MissingFileTest(unittest.TestCase):
    def test_unreadable_path_is_unknown(self):
        self.assertIsNone(is_silent(os.path.join("no", "voice.ogg")))


if __name__ == "__main__":
    unittest.main()
