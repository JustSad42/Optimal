import unittest
import numpy as np
from Optimal import camera_step, path_test, Speeds, build_db, catalog, score, cv


class MovementTests(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((121, 21))
        self.data[:, 0] = np.arange(121) / 20
        self.data[:, 7:13] = [450, 200, 76, 380, 200, 66]
        self.data[:, 18] = -5
        self.data[58:61, 18] = 0  # Observed stop before the original impact at 3s.
        self.data[:, 20] = 1
        self.actual = [1, 3, 5]
        self.proposal = [1, 2, 4, 5]
        self.model = Speeds([(0, 1.)])

    def simulate(self, recovery=1):
        return path_test(self.data, self.actual, self.proposal, self.model, 190, recovery)

    def test_follow_camera_and_freed_windup(self):
        self.assertAlmostEqual(self.simulate()['net'], 13.793, places=3)
        self.assertAlmostEqual(self.simulate(0)['net'], 27.586, places=3)
        self.assertFalse(self.simulate()['failed'])

    def test_stationary_champion_panning_camera(self):
        self.data[:, 18] = -5
        self.data[:, 7] -= np.arange(121)*5
        self.data[:, 10] -= np.arange(121)*5
        self.assertAlmostEqual(self.simulate()['lost'], 0)

    def test_tracking_loss_abstains(self):
        self.data[:, 20] = 0
        self.assertIsNone(self.simulate())

    def test_vital_crossing(self):
        self.data[83:100, 13] = 1
        self.data[:, 10] = 423
        self.data[:, 11] = 193
        self.assertTrue(any('right' in x for x in self.simulate(0)['failed']))
        self.assertFalse(self.simulate(1)['failed'])

    def test_camera_optical_flow(self):
        rng = np.random.default_rng(1)
        f = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        last, _ = camera_step(None, f)
        _, (dx,dy,q) = camera_step(last, np.roll(f,10,axis=1))
        self.assertGreater(q,.35)
        self.assertAlmostEqual(dx,10,delta=1)
        self.assertAlmostEqual(dy,0,delta=1)

    def test_control_during_windup(self):
        self.data[39,15] = 1
        self.assertTrue(self.simulate()['failed'])

    def test_catalog_and_e(self):
        self.assertIn('Fiora', catalog())
        self.assertAlmostEqual(build_db()[0]['Fiora'][0], .69)
        rates = Speeds([(0, .7)], [(.2, 1)])
        ideal,_ = score(0,4,rates,[(0,4)],[],[])
        self.assertAlmostEqual(ideal[2]-ideal[1], 1/1.045)
        self.assertAlmostEqual(ideal[3]-ideal[2], 1/.7)


if __name__ == '__main__':
    unittest.main()

