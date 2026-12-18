"""Run with python code/test_match/test_champion_stderr.py."""
import gzip
import io
import os
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from champion_stderr import ChampionLog


class BrokenReader(io.BytesIO):
    def read(self, *args):
        raise OSError("simulated read failure")

    read1 = readinto = read


class CountingReader(io.BytesIO):
    consumed = 0

    def read(self, size=-1):
        chunk = super().read(size)
        self.consumed += len(chunk)
        return chunk

    read1 = read


class ChampionLogTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.original = root / "match_results" / "ai0_champion_seed7.stderr.log"
        self.original.parent.mkdir()
        self.target = root / "archive"
        env = patch.dict(os.environ, MVS_CHAMPION_LOG_DIR=str(self.target))
        env.start()
        self.addCleanup(env.stop)

    def archive(self, stream):
        log = ChampionLog(self.original)
        log.start(stream)
        return log.finish()

    def test_large_binary_round_trip(self):
        data = bytes(range(256)) * 32768 + b"\xff\x00tail"
        result = self.archive(io.BytesIO(data))
        self.assertEqual(result, self.target / (self.original.name + ".gz"))
        self.assertEqual(gzip.decompress(result.read_bytes()), data)
        self.assertFalse(self.original.exists())
        self.assertEqual(list(self.target.iterdir()), [result])

    def test_overlapping_logs_do_not_overwrite(self):
        self.target.mkdir()
        old = self.target / (self.original.name + ".gz")
        old.write_bytes(b"keep")
        a, b = ChampionLog(self.original), ChampionLog(self.original)
        a.start(io.BytesIO(b"first"))
        b.start(io.BytesIO(b"second"))
        one, two = a.finish(), b.finish()
        self.assertEqual(old.read_bytes(), b"keep")
        self.assertNotEqual(one, two)
        self.assertEqual(gzip.decompress(one.read_bytes()), b"first")
        self.assertEqual(gzip.decompress(two.read_bytes()), b"second")
        self.assertEqual(set(self.target.iterdir()), {old, one, two})

    def test_unavailable_directory_falls_back(self):
        self.target.write_bytes(b"file blocks mkdir")
        with redirect_stderr(io.StringIO()) as warnings:
            result = self.archive(io.BytesIO(b"fallback"))
        self.assertTrue(warnings.getvalue())
        self.assertEqual(result.parent, self.original.parent)
        self.assertEqual(gzip.decompress(result.read_bytes()), b"fallback")
        self.assertEqual(self.target.read_bytes(), b"file blocks mkdir")

    def test_read_error_does_not_publish(self):
        with redirect_stderr(io.StringIO()) as warnings:
            self.assertIsNone(self.archive(BrokenReader()))
        self.assertTrue(warnings.getvalue())
        self.assertFalse(list(self.target.glob("*.gz")))

    def test_write_error_still_drains_input(self):
        data = b"x" * (8 << 20)
        stream = CountingReader(data)
        with redirect_stderr(io.StringIO()) as warnings, patch.object(
            gzip.GzipFile, "write", side_effect=OSError("simulated disk full")
        ) as write:
            self.assertIsNone(self.archive(stream))
        self.assertTrue(write.called)
        self.assertTrue(warnings.getvalue())
        self.assertEqual(stream.consumed, len(data))
        self.assertFalse(list(self.target.glob("*.gz")))


if __name__ == "__main__":
    unittest.main()
