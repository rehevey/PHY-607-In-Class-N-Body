import unittest

import numpy as np

from Main import Advance_one_step, Check_geometry, HitCounter


class PositionVelocityTests(unittest.TestCase):
    def setUp(self):
        self.box = (0.0, 100.0, 0.0, 100.0)
        self.ball = np.array([50.0, 75.0])
        self.ball_vel = np.zeros(2)
        self.counter = HitCounter()

    def step(self, pos, vel, dt, g):
        return Advance_one_step(pos, vel, self.ball, self.ball_vel,
                                self.box, self.counter, dt, g)

    def test_free_fall(self):
        pos, vel = np.empty((0, 2)), np.empty((0, 2))
        for _ in range(200):
            self.step(pos, vel, dt=0.01, g=0.0125)
        np.testing.assert_allclose(self.ball, [50, 74.975], rtol=0, atol=1e-9)
        np.testing.assert_allclose(self.ball_vel, [0, -0.025], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(self.counter.total_ball_impulse, [0, 0])
        self.assertEqual((self.counter.steps, self.counter.found()), (200, 0))

    def test_oblique_wall_bounce(self):
        pos, vel = np.array([[99.25, 60.0]]), np.array([[3.0, 4.0]])
        impulse = self.step(pos, vel, dt=0.1, g=0.0)
        np.testing.assert_allclose(pos[0], [99.45, 60.4])
        np.testing.assert_array_equal(vel[0], [-3, 4])
        np.testing.assert_array_equal(impulse, [0, 0])
        self.assertEqual((self.counter.wall_hits, self.counter.ball_hits), (1, 0))

    def test_head_on_hit_from_below(self):
        self.ball[:] = [50, 50]
        pos, vel = np.array([[50.0, 44.4]]), np.array([[0.0, 3.0]])
        impulse = self.step(pos, vel, dt=0.05, g=0.0)
        # Masses 1 and 200. Before impact the total y momentum is 3 and KE is 4.5.
        np.testing.assert_allclose(vel[0], [0, -597 / 201])
        np.testing.assert_allclose(self.ball_vel, [0, 6 / 201])
        np.testing.assert_allclose(impulse, [0, 1200 / 201])
        np.testing.assert_allclose(vel[0] + 200 * self.ball_vel, [0, 3])
        energy = 0.5 * (vel[0] @ vel[0]) + 100 * (self.ball_vel @ self.ball_vel)
        self.assertAlmostEqual(energy, 4.5)
        np.testing.assert_array_equal(self.ball, [50, 50])
        self.assertEqual(Check_geometry(pos, self.ball, self.box), (0, 0))
        second_impulse = self.step(pos, vel, dt=0.05, g=0.0)
        np.testing.assert_array_equal(second_impulse, [0, 0])
        np.testing.assert_allclose(self.counter.total_ball_impulse, impulse)
        self.assertEqual((self.counter.wall_hits, self.counter.ball_hits), (0, 1))


if __name__ == "__main__":
    unittest.main()
