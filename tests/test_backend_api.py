from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.testclient import TestClient

from backend import server
from src.dashboard.jobs import JobManager


class BackendUploadTests(unittest.TestCase):
    def test_corrupt_video_is_rejected_as_bad_request(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = JobManager(root=root / "dashboard")
            try:
                with patch.dict(
                    os.environ,
                    {"SITESENTINEL_OUTPUT_ROOT": str(root)},
                ), patch.object(server, "MANAGER", manager):
                    client = TestClient(server.app)
                    response = client.post(
                        "/api/upload",
                        files={
                            "video": (
                                "corrupt.mp4",
                                b"not a video",
                                "video/mp4",
                            )
                        },
                    )
                self.assertEqual(response.status_code, 400)
                self.assertIn("OpenCV could not open video", response.json()["error"])
            finally:
                manager._executor.shutdown(wait=False)


if __name__ == "__main__":
    unittest.main()
