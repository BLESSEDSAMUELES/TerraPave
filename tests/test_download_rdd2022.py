"""Tests for the resumable RDD2022 downloader, using an in-memory release instead of the network."""

import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_rdd2022 as dl

TRAIN_IMAGE = "Japan/train/images/Japan_1.jpg"
COUNTRIES = {
    "Japan": {
        TRAIN_IMAGE: os.urandom(5000),
        "Japan/train/annotations/xmls/Japan_1.xml": b"<annotation/>" * 50,
        "Japan/test/images/Japan_2.jpg": os.urandom(3000),
    },
    "Norway": {"Norway/train/images/Norway_1.jpg": os.urandom(4000)},
    "India": {"India/train/images/India_1.jpg": os.urandom(2000)},
}


def zip_bytes(files, compression):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def build_release():
    """Same layout as figshare: RDD2022/<Country>.zip, stored uncompressed in an outer zip."""
    inner = {f"RDD2022/{c}.zip": zip_bytes(f, zipfile.ZIP_DEFLATED) for c, f in COUNTRIES.items()}
    return zip_bytes(inner, zipfile.ZIP_STORED)


class TestDownloader(unittest.TestCase):
    def setUp(self):
        self.blob = build_release()
        self.requests = []
        self.fail_after = None

        def fake_fetch(start, end, **_):
            if self.fail_after is not None and len(self.requests) >= self.fail_after:
                raise OSError("connection lost")
            self.requests.append((start, end))
            return self.blob[start:end], len(self.blob)

        for patcher in (mock.patch.object(dl, "fetch_range", fake_fetch), mock.patch.object(dl, "TAIL_SIZE", 400)):
            patcher.start()
            self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def run_main(self, *extra):
        with mock.patch("sys.stdout", io.StringIO()):
            return dl.main(
                [
                    "--out",
                    str(self.out),
                    "--countries",
                    "Japan",
                    "India",
                    "--chunk-mb",
                    "0.001",
                    "--workers",
                    "1",
                    *extra,
                ]
            )

    def extracted(self):
        return {p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.suffix in (".jpg", ".xml")}

    def expected(self):
        files = {**COUNTRIES["Japan"], **COUNTRIES["India"]}
        return {name: data for name, data in files.items() if "/train/" in name}

    def assert_complete(self):
        self.assertEqual(self.extracted(), set(self.expected()))
        for name, data in self.expected().items():
            self.assertEqual((self.out / name).read_bytes(), data)
        self.assertEqual(list(self.out.glob("*.part")), [])

    def test_fetches_only_training_files_of_selected_countries(self):
        self.assertEqual(self.run_main(), 0)
        self.assert_complete()

    def test_interrupted_download_resumes(self):
        self.fail_after = 5  # index (2), local header (1), then two chunks
        self.assertEqual(self.run_main(), 1)
        self.assertEqual((self.out / "Japan.zip.part").stat().st_size, 2000)
        self.fail_after = None
        first_run = set(self.requests[3:])
        self.requests.clear()
        self.assertEqual(self.run_main(), 0)
        self.assertFalse(first_run & set(self.requests), "finished chunks must not be fetched again")
        self.assert_complete()

    def test_finished_countries_are_skipped(self):
        self.run_main()
        self.requests.clear()
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(len(self.requests), 2)  # only the index

    def test_dry_run_downloads_nothing(self):
        self.assertEqual(self.run_main("--dry-run"), 0)
        self.assertEqual(self.extracted(), set())

    def test_corrupt_data_is_rejected(self):
        at = self.blob.index(TRAIN_IMAGE.encode()) + 500
        self.blob = self.blob[:at] + bytes([self.blob[at] ^ 0xFF]) + self.blob[at + 1 :]
        self.assertEqual(self.run_main(), 1)
        self.assertFalse((self.out / "Japan.zip.part").exists())
        self.assertFalse((self.out / ".Japan.done").exists())


if __name__ == "__main__":
    unittest.main()
