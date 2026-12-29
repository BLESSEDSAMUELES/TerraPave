"""Tests for the demo command, run headless on the synthetic road."""

import tempfile
import unittest
from pathlib import Path

import cv2

from terrapave.cli import main


class TestCli(unittest.TestCase):
    def test_output_saves_a_playable_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.avi"
            self.assertEqual(main(["--synthetic", "--headless", "--max-frames", "5", "--output", str(path)]), 0)
            video = cv2.VideoCapture(str(path))
            try:
                frames = 0
                while video.read()[0]:
                    frames += 1
            finally:
                video.release()
            self.assertEqual(frames, 5)

    def test_missing_video_fails_cleanly(self):
        self.assertEqual(main(["--headless", "--source", "does-not-exist.mp4"]), 1)


if __name__ == "__main__":
    unittest.main()
