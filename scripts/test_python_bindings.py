#!/usr/bin/env python3
"""Python-side tests for the `python` feature (src/python.rs).

Builds the crate as a Python extension for the interpreter running this script
(`cargo rustc --lib --crate-type cdylib --features python`, PYO3_PYTHON = this
interpreter), imports it as `alice_voice`, checks that every name the module registers is
exported, the codec's quality and rate checks, that the pitch found in a pure
tone is the tone's frequency (written below, not computed by the crate), the
parameter round trip, and that the unimplemented emotion functions raise
NotImplementedError. Needs numpy.

The extension is built in the debug profile on purpose: debug assertions make
pyo3 abort on a misaligned pyclass (contents aligned above CPython's 16 bytes),
which a release build would run as silent undefined behaviour (src/python.rs
also asserts the alignment of every pyclass at compile time).

Usage: python3 scripts/test_python_bindings.py
Exit 1 when the build fails, when a test fails or when no test ran.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = None  # set by load_module()


def build_extension() -> pathlib.Path:
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    cmd = ["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--features", "python"]
    profile = "debug"
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols at import time; maturin passes the same
        # two arguments (a dependency's build script cannot add link arguments to this cdylib)
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    print("+", " ".join(cmd), f"(PYO3_PYTHON={sys.executable})", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / profile
    for name in ("libalice_voice.so", "libalice_voice.dylib", "alice_voice.dll"):
        if (out / name).is_file():
            return out / name
    raise SystemExit(f"no extension library found in {out}")


def load_module(lib: pathlib.Path, workdir: pathlib.Path):
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    dest = workdir / f"alice_voice{suffix}"
    shutil.copyfile(lib, dest)
    spec = importlib.util.spec_from_file_location("alice_voice", dest)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {dest}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import math

import numpy as np

EXPORTED = ["VoiceCodec", "voice_to_params", "params_to_voice", "emotion_encode", "emotion_decode", "version"]
RATE = 16000
TONE_HZ = 200.0


def tone(seconds: float = 1.0) -> np.ndarray:
    n = int(RATE * seconds)
    return (0.5 * np.sin(2 * math.pi * TONE_HZ * np.arange(n) / RATE)).astype(np.float32)


class ExportTests(unittest.TestCase):
    def test_every_registered_name_is_exported(self):
        self.assertEqual([n for n in EXPORTED if not hasattr(MODULE, n)], [])

    def test_version_is_the_package_version(self):
        text = (ROOT / "Cargo.toml").read_text()
        pkg = text[text.index("[package]"):]
        self.assertEqual(MODULE.version(), pkg.split('version = "', 1)[1].split('"', 1)[0])


class CodecTests(unittest.TestCase):
    def test_defaults_and_frame_size(self):
        c = MODULE.VoiceCodec()
        self.assertEqual(c.sample_rate, RATE)
        self.assertEqual(c.frame_size, int(RATE * 0.032))  # 32 ms frames
        for q in ("low", "medium", "high", "ultra", "ULTRA"):
            self.assertEqual(MODULE.VoiceCodec(8000, q).frame_size, int(8000 * 0.032))

    def test_unknown_quality_and_zero_rate_raise(self):
        with self.assertRaises(ValueError):
            MODULE.VoiceCodec(RATE, "best")
        with self.assertRaises(ValueError):
            MODULE.VoiceCodec(0)


class ParametricTests(unittest.TestCase):
    def test_pitch_of_a_pure_tone(self):
        params = MODULE.voice_to_params(tone(), sample_rate=RATE)
        self.assertGreater(len(params), 0)
        for p in params:
            self.assertEqual(set(p), {"lpc_coeffs", "gain", "pitch", "is_voiced", "energy_db"})
        voiced = [p["pitch"] for p in params if p["is_voiced"]]
        self.assertGreater(len(voiced), len(params) // 2, "a steady 200 Hz tone should be voiced in most frames")
        near = [f for f in voiced if abs(f - TONE_HZ) <= 0.05 * TONE_HZ]
        self.assertGreater(len(near), len(voiced) // 2, f"pitch should be within 5 % of {TONE_HZ} Hz: {voiced[:8]}")

    def test_round_trip_gives_finite_audio(self):
        params = MODULE.voice_to_params(tone(0.25), sample_rate=RATE)
        audio = MODULE.params_to_voice(params, sample_rate=RATE)
        self.assertEqual(audio.dtype, np.float32)
        self.assertGreater(len(audio), 0)
        self.assertTrue(np.all(np.isfinite(audio)))

    def test_empty_audio_and_zero_rate_raise(self):
        with self.assertRaises(ValueError):
            MODULE.voice_to_params(np.zeros(0, dtype=np.float32), sample_rate=RATE)
        with self.assertRaises(ValueError):
            MODULE.voice_to_params(tone(0.1), sample_rate=0)
        with self.assertRaises(ValueError):
            MODULE.params_to_voice([], sample_rate=0)


class EmotionTests(unittest.TestCase):
    def test_emotion_functions_are_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            MODULE.emotion_encode(tone(0.1), sample_rate=RATE)
        with self.assertRaises(NotImplementedError):
            MODULE.emotion_decode({"emotion": "happy", "duration_ms": 100}, sample_rate=RATE)


def main() -> int:
    global MODULE
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    lib = build_extension()
    with tempfile.TemporaryDirectory() as tmp:
        MODULE = load_module(lib, pathlib.Path(tmp))
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print("no test ran", file=sys.stderr)
        return 1
    print(f"python bindings: {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
