import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from Main import Advance_one_step, Check_geometry, HitCounter, mass_ball, mass_particle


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
        g = 0.0125
        dt = 0.01
        y0 = self.ball[1]
        for _ in range(200):
            self.step(pos, vel, dt, g)

        t = 200 * dt
        assert_allclose(self.ball, [50, y0 - 0.5 * g * t**2], rtol=0, atol=1e-9)
        assert_allclose(self.ball_vel, [0, -g * t], rtol=0, atol=1e-9)
        assert_array_equal(self.counter.total_ball_impulse, [0, 0])
        self.assertEqual((self.counter.steps, self.counter.found()), (200, 0))

    def test_oblique_wall_bounce(self):
        pos = np.array([[99.25, 60.0]])
        vel = np.array([[3.0, 4.0]])
        impulse = self.step(pos, vel, dt=0.1, g=0.0)

        # The center hits x = 99.5, then travels another 0.05 to the left.
        assert_allclose(pos[0], [99.45, 60.4])
        assert_array_equal(vel[0], [-3, 4])
        assert_array_equal(impulse, [0, 0])
        self.assertEqual((self.counter.wall_hits, self.counter.ball_hits), (1, 0))

    def test_head_on_hit_from_below(self):
        self.ball[:] = [50, 50]
        pos = np.array([[50.0, 44.4]])
        vel = np.array([[0.0, 3.0]])
        incoming = vel[0].copy()
        impulse = self.step(pos, vel, dt=0.05, g=0.0)

        # In a head-on elastic collision the relative velocity reverses.
        assert_allclose(vel[0] - self.ball_vel, -incoming)
        assert_allclose(mass_particle * vel[0] + mass_ball * self.ball_vel,
                        mass_particle * incoming)
        assert_allclose(impulse, mass_ball * self.ball_vel)
        gas_ke = 0.5 * mass_particle * (vel[0] @ vel[0])
        disk_ke = 0.5 * mass_ball * (self.ball_vel @ self.ball_vel)
        self.assertAlmostEqual(gas_ke + disk_ke, 0.5 * mass_particle * (incoming @ incoming))
        assert_array_equal(self.ball, [50, 50])
        self.assertEqual(Check_geometry(pos, self.ball, self.box), (0, 0))

        second_impulse = self.step(pos, vel, dt=0.05, g=0.0)
        assert_array_equal(second_impulse, [0, 0])
        assert_allclose(self.counter.total_ball_impulse, impulse)
        self.assertEqual((self.counter.wall_hits, self.counter.ball_hits), (0, 1))


if __name__ == "__main__":
    unittest.main()
