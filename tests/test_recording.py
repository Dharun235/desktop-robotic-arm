import unittest

from desktop_arm import recording


class StampTests(unittest.TestCase):
    def test_srt_timestamp(self):
        self.assertEqual(recording._stamp(3723.5), "01:02:03,500")


if __name__ == "__main__":
    unittest.main()
