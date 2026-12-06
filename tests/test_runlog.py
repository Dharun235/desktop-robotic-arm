import logging
import tempfile
import unittest
from pathlib import Path

from desktop_arm import runlog
from desktop_arm.localize import Object3D


class RunlogTests(unittest.TestCase):
    def test_start_writes_package_records_to_a_new_file(self):
        package = logging.getLogger("desktop_arm")
        with tempfile.TemporaryDirectory() as folder:
            path = runlog.start("test", Path(folder))
            try:
                logging.getLogger("desktop_arm.tabletop").info("stage %s", "grasp")
                logging.getLogger("elsewhere").warning("not ours")
            finally:
                handler = package.handlers.pop()
                handler.close()
            text = path.read_text()
        self.assertTrue(path.name.startswith("test-") and path.suffix == ".log")
        self.assertIn("desktop_arm.tabletop: stage grasp", text)
        self.assertNotIn("not ours", text)

    def test_describe_in_mm(self):
        obj = Object3D("lion", "", "object", 0.3, -0.12, 0.041, 0.018, 0.052, 1.97, 900)
        self.assertEqual(runlog.describe(obj),
                         "lion (object) at (0.300, -0.120) m, 18 x 52 x 41 mm, yaw 1.97")


if __name__ == "__main__":
    unittest.main()
