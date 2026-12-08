"""Tests for keep_out."""

from absl.testing import absltest
from language_table.environments.utils import keep_out
import numpy as np

SQUARE = np.array([[-0.02, -0.02], [0.02, -0.02], [0.02, 0.02], [-0.02, 0.02]])


class KeepOutTest(absltest.TestCase):

  def test_convex_hull_is_counter_clockwise_and_drops_inner_points(self):
    points = np.concatenate([SQUARE, [[0, 0], [0.01, -0.005]]])
    hull = keep_out.convex_hull(points[::-1])
    self.assertLen(hull, 4)
    area = 0.5 * sum(np.cross(hull[i], hull[(i + 1) % 4]) for i in range(4))
    self.assertAlmostEqual(area, 0.04 * 0.04)  # Positive: counter-clockwise.

  def test_push_out(self):
    far = np.array([0.1, 0.0])
    self.assertIs(keep_out.push_out(SQUARE, 0.01, far), far)
    np.testing.assert_allclose(
        keep_out.push_out(SQUARE, 0.01, np.array([0.025, 0.0])), [0.03, 0.0])
    np.testing.assert_allclose(
        keep_out.push_out(SQUARE, 0.01, np.array([0.015, 0.001])), [0.03, 0.001])
    corner = keep_out.push_out(SQUARE, 0.01, np.array([0.022, 0.022]))
    np.testing.assert_allclose(np.linalg.norm(corner - [0.02, 0.02]), 0.01)

  def test_head_on_move_stops_at_the_edge(self):
    for friction in (0.0, 0.5):
      end = keep_out.keep_out([-0.1, 0.0], [0.1, 0.0], SQUARE, 0.01, friction)
      np.testing.assert_allclose(end, [-0.03, 0.0], atol=1e-9)

  def test_fast_move_does_not_jump_through(self):
    end = keep_out.keep_out([-0.035, 0.005], [0.065, 0.005], SQUARE, 0.01, 0.5)
    self.assertLess(end[0], -0.029)

  def test_glancing_move_slides_without_friction_and_sticks_with_it(self):
    start, goal = np.array([-0.05, 0.0]), np.array([0.05, 0.03])
    slid = keep_out.keep_out(start, goal, SQUARE, 0.01, 0.0)
    self.assertGreater(slid[1], 0.025)  # Slid along the face, round the corner.
    stuck = keep_out.keep_out(start, goal, SQUARE, 0.01, 0.5)
    # Contact at x = -0.03 is reached at y = 0.3 * 0.02 = 0.006; no slip after.
    np.testing.assert_allclose(stuck, [-0.03, 0.006], atol=0.0005)
    # Beyond the friction cone it slides even with friction.
    steep = keep_out.keep_out([-0.05, -0.01], [0.0, 0.06], SQUARE, 0.01, 0.5)
    self.assertGreater(steep[1], 0.03)

  def test_a_point_on_the_outline_up_to_rounding_moves_freely(self):
    # push_out can move a point that is inside the zone by a rounding error to
    # a new array with the same values; keep_out used to divide their zero
    # difference by its zero norm and return NaN.
    rng = np.random.default_rng(0)
    cases = 0
    for _ in range(100):
      angle = rng.uniform(0, np.pi)
      rotation = np.array([[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle), np.cos(angle)]])
      polygon = keep_out.convex_hull(
          SQUARE @ rotation.T + rng.uniform(-0.3, 0.3, 2))
      edge = polygon[1] - polygon[0]
      outward = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
      point = (polygon[0] + polygon[1]) / 2 + outward * 0.01 * (1 - 1e-16)
      pushed = keep_out.push_out(polygon, 0.01, point)
      if pushed is point or not np.array_equal(pushed, point):
        continue
      cases += 1
      for goal in (point, point + 0.1 * edge):  # Stay, or slide along the edge.
        with np.errstate(invalid='raise', divide='raise'):
          end = keep_out.keep_out(point, goal, polygon, 0.01)
        np.testing.assert_allclose(end, goal, atol=1e-9)
    self.assertGreater(cases, 0)  # The rounding case was exercised.

  def test_never_ends_inside(self):
    rng = np.random.default_rng(0)
    for _ in range(300):
      start = rng.uniform(-0.1, 0.1, 2)
      goal = start + rng.uniform(-0.1, 0.1, 2)
      end = keep_out.keep_out(start, goal, SQUARE, 0.01, rng.uniform(0, 1))
      self.assertIs(keep_out.push_out(SQUARE, 0.01 - 1e-9, end), end)


if __name__ == '__main__':
  absltest.main()
