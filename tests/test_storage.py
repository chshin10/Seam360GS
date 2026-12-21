import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from seam360gs.data import _split_ricoh
from seam360gs.storage import atomic_output
from seam360gs.validate_run import validate


class StorageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_interrupted_save(self):
        path = self.root / "model.pt"
        with self.assertRaises(RuntimeError):
            with atomic_output(path, binary=True) as stream:
                stream.write(b"partial")
                self.assertFalse(path.exists())
                raise RuntimeError("interrupted")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_file_is_preserved(self):
        path = self.root / "results.json"
        with atomic_output(path) as stream:
            stream.write("first")
        with self.assertRaises(FileExistsError):
            with atomic_output(path) as stream:
                stream.write("second")
        self.assertEqual(path.read_text(), "first")

    def test_invalid_splits(self):
        rows = [(SimpleNamespace(name=n), None) for n in ("01", "02", "03")]
        (self.root / "test.txt").write_text("03")
        for ids in ("01", "01 01", "01 03", "01 04", "1 02"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                (self.root / "train.txt").write_text(ids.replace(" ", "\n"))
                _split_ricoh(self.root, rows)

    def test_orphaned_results(self):
        (self.root / "eval10").mkdir()
        (self.root / "eval10/results.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "without a checkpoint"):
            validate("ricoh360", self.root, self.root, 10)
