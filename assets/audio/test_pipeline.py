"""Offline regression checks, including the CC0 masters shipped with the game."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import generate_sfx_elevenlabs as sfx


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.reserved = sfx.read_manifest(sfx.AUDIO / "sfx_manifest.json")
        cls.cue = next(c for c in cls.manifest["cues"] if c["id"] == "surf")

    def test_inventory_and_cc0_masters(self):
        expected = """bark mud scree splash snow metal basalt wingbeat swoosh
            strider hound chitin raptor leviathan chorus jungle rain surf kelp
            bubbles vent ridge charge beam fracture rumble""".split()
        self.assertCountEqual(expected, [c["id"] for c in self.manifest["cues"]])
        for name in self.reserved:
            with self.subTest(cue=name), wave.open(str(sfx.AUDIO / "bank" / f"{name}.wav")) as wav:
                self.assertEqual((1, 2, sfx.RATE), wav.getparams()[:3])
                pcm = wav.readframes(wav.getnframes())
                loudness, peak = sfx.measure(pcm, "s16le")
                self.assertAlmostEqual(-14, loudness, delta=.25)
                self.assertLessEqual(peak, -1)

    def test_loop_master_is_repeatable_and_joins_adjacent_samples(self):
        raw = sfx.array("f", [i / 100 for i in range(24)])
        joined = sfx.array("f")
        joined.frombytes(sfx.join_loop(raw.tobytes(), 4 / sfx.RATE))
        self.assertEqual(len(joined), 20)
        self.assertAlmostEqual(joined[0] - joined[-1], .01, places=6)
        self.assertAlmostEqual(joined[-4], raw[-4])
        source = (sfx.AUDIO / "bank/rain.wav").read_bytes()
        cue = dict(self.cue, crossfade_seconds=.15)
        wav, lufs, peak = sfx.master(source, cue, self.manifest["normalization"])
        self.assertEqual(wav, sfx.master(source, cue, self.manifest["normalization"])[0])
        self.assertAlmostEqual(lufs, -14, delta=.25)
        self.assertLessEqual(peak, -1)

    def test_simultaneous_generation_and_offline_replay(self):
        calls = []
        def fetch(payload, key):
            calls.append(payload)
            time.sleep(.03)
            return b"one cached service response"

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with ThreadPoolExecutor(max_workers=3) as pool:
                jobs = [pool.submit(sfx.cached_take, cache, self.cue, self.manifest["model_id"], "test", fetch)
                        for _ in range(3)]
                for job in jobs:
                    self.assertEqual(job.result(), b"one cached service response")
            self.assertEqual(len(calls), 1)
            # Different mastering choices must reuse an expensive raw take.
            cue = dict(self.cue, crossfade_seconds=.5)
            self.assertEqual(sfx.cached_take(cache, cue, self.manifest["model_id"], None, fetch),
                             b"one cached service response")
            self.assertEqual(len(calls), 1)
            next(cache.glob("*.zip")).write_bytes(b"corrupt")
            with self.assertRaises(sfx.zipfile.BadZipFile):
                sfx.cached_take(cache, cue, self.manifest["model_id"], "test", fetch)
            self.assertEqual(len(calls), 1)

    def test_ambiguous_failure_blocks_rebilling(self):
        def uncertain(*unused):
            raise TimeoutError()
        with tempfile.TemporaryDirectory() as tmp:
            args = Path(tmp), self.cue, self.manifest["model_id"], "test"
            with self.assertRaises(TimeoutError):
                sfx.cached_take(*args, uncertain)
            self.assertIsNone(sfx.cached_take(Path(tmp), self.cue, self.manifest["model_id"], None))
            with self.assertRaisesRegex(ValueError, "unresolved"):
                sfx.cached_take(*args, lambda *_: self.fail("repeated paid request"))

    def test_offline_cli_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sfx.os.environ, {"ELEVENLABS_API_KEY": ""}):
            bank, cache = Path(tmp) / "bank", Path(tmp) / "cache"
            args = ["--output-dir", str(bank), "--cache-dir", str(cache)]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(sfx.main(args + ["--dry-run"]), 0)
                self.assertEqual(sfx.main(args + ["--cue", "surf"]), 0)
                bad = Path(tmp) / "other.zip"
                bad.write_bytes(b"unverified")
                self.assertEqual(sfx.main(args + ["--import-cc0", str(bad)]), 1)
                bank.mkdir()
                existing = bank / "surf.ogg"
                existing.write_bytes(b"local recording")
                with patch.object(sfx, "cached_take", side_effect=AssertionError("unexpected API work")):
                    self.assertEqual(sfx.main(args + ["--cue", "surf", "--cue", "bark"]), 0)
                self.assertEqual(existing.read_bytes(), b"local recording")
                self.assertFalse(cache.exists())


if __name__ == "__main__":
    unittest.main()
