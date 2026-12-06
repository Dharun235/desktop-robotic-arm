import unittest

from desktop_arm import torque_reach


@unittest.skipUnless(torque_reach.MODEL.exists(), "SO-101 MJCF not fetched")
class TorqueReachTests(unittest.TestCase):
    def test_shoulder_torque_grows_with_radius(self):
        rows = torque_reach.reach_table(1.0, 0.2)
        shoulder = [row.torques[0] for row in rows if 0.15 <= row.radius <= 0.28]
        self.assertGreater(len(shoulder), 5)
        self.assertLess(shoulder[0], shoulder[-1])

    def test_shorter_links_reduce_reach(self):
        stock = torque_reach.reach_table(1.0, 0.2)[-1].radius
        short = torque_reach.reach_table(0.8, 0.2)[-1].radius
        self.assertLess(short, stock)

    def test_stock_arm_within_stall_at_working_radius(self):
        rows = torque_reach.reach_table(1.0, 0.2)
        row = next(row for row in rows if abs(row.radius - 0.2) < 0.005)
        self.assertLess(max(row.torques), torque_reach.STALL_NM)


if __name__ == "__main__":
    unittest.main()
