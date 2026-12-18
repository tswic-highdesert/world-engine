"""Offline checks for the release installer. Run with python3 tests/model_install.py."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import models


class ModelInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "sample.zip"
        self.target = self.root / "assets/sample/item.glb"
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("assets/sample/item.glb", b"mesh")
            z.writestr("LICENSE", b"untracked")
        self.pack = {"sha256": models.digest(self.archive),
                     "bytes": self.archive.stat().st_size,
                     "files": {"assets/sample/item.glb": hashlib.sha256(b"mesh").hexdigest()}}
        settings = patch.multiple(models, ROOT=self.root, PACKS={"sample": self.pack})
        settings.start()
        self.addCleanup(settings.stop)

    def test_install_and_cached_verification(self):
        models.install("sample", self.root)
        self.assertEqual(self.target.read_bytes(), b"mesh")
        self.assertFalse((self.root / "LICENSE").exists())
        self.archive.unlink()
        models.install("sample", self.root)

    def test_modified_file(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"mine")
        with self.assertRaisesRegex(ValueError, "Local file differs"):
            models.install("sample", self.root)
        self.assertEqual(self.target.read_bytes(), b"mine")

    def test_bad_archive(self):
        self.archive.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            models.install("sample", self.root)
        self.assertFalse(self.target.exists())

    def test_bad_member(self):
        self.pack["files"]["assets/sample/item.glb"] = "bad"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            models.install("sample", self.root)
        self.assertFalse(self.target.exists())

    def test_escape(self):
        self.pack["files"]["assets/../outside"] = ""
        with self.assertRaisesRegex(ValueError, "Unsafe destination"):
            models.install("sample", self.root)
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
