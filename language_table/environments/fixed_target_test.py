"""Tests for LanguageTable(fixed_target=True)."""

import importlib.util

from absl.testing import absltest
from language_table.environments import blocks
from language_table.environments import language_table
from language_table.environments.rewards import block2block
from language_table.environments.utils import keep_out
import numpy as np

DIRECTIONS = [np.array(d, float) for d in ([1, 0], [0, 1], [-1, 0], [0, -1])]
HAVE_TF_AGENTS = importlib.util.find_spec('tf_agents') is not None


def make(fixed_target=False, seed=3):
  return language_table.LanguageTable(
      block_mode=blocks.LanguageTableBlockVariants.BLOCK_4,
      reward_factory=block2block.BlockToBlockReward, seed=seed,
      fixed_target=fixed_target)


def pose(env, body):
  pos, orn = env.pybullet_client.getBasePositionAndOrientation(body)
  return np.array(pos), np.array(orn)


def tip_state(env):
  """Tip xy, its offset from the arm flange and its tilt from vertical (deg)."""
  pos, orn = env.pybullet_client.getBasePositionAndOrientation(
      env._robot.end_effector)
  flange = np.asarray(env._robot.forward_kinematics().translation[:2])
  up = abs(np.array(env.pybullet_client.getMatrixFromQuaternion(orn))[8])
  return (np.array(pos[:2]), np.linalg.norm(np.array(pos[:2]) - flange),
          np.degrees(np.arccos(min(1.0, up))))


def move_to(env, xy, steps=15):
  for _ in range(steps):
    commanded = env._target_effector_pose.translation[:2]
    env.step(np.clip(xy - commanded, -0.1, 0.1))


def sweep(env, body, speed=0.03):
  """Drives the effector through the block from four sides.

  Returns:
    The block's largest xy shift and rotation (1 - |cos|) during the sweep.
  """
  pos0, orn0 = pose(env, body)
  shift = turn = 0.0
  for direction in DIRECTIONS:
    move_to(env, pos0[:2] - 0.08 * direction)  # Beside the block.
    for _ in range(10):  # Push through where the block stood.
      env.step(speed * direction)
      pos, orn = pose(env, body)
      shift = max(shift, np.linalg.norm(pos[:2] - pos0[:2]))
      turn = max(turn, 1 - abs(float(np.dot(orn, orn0))))
  return shift, turn


class FixedTargetTest(absltest.TestCase):

  def test_fixed_target_does_not_move_from_any_side(self):
    env = make(fixed_target=True)
    env.reset()
    body = env.target_block_id
    self.assertEqual(env.pybullet_client.getDynamicsInfo(body, -1)[0], 0.0)
    for speed in (0.03, 0.1):  # Careful and full-speed pushes.
      shift, turn = sweep(env, body, speed)
      self.assertLess(shift, 1e-6)
      self.assertLess(turn, 1e-9)

  def test_arm_is_blocked_and_tip_stays_attached(self):
    env = make(fixed_target=True)
    env.reset()
    center = pose(env, env.target_block_id)[0][:2]
    for direction in DIRECTIONS:
      move_to(env, center - 0.08 * direction)
      for _ in range(10):  # Head-on, into the centre of the block.
        env.step(0.03 * direction)
        xy, offset, tilt = tip_state(env)
        self.assertLess(offset, 0.006)  # ~2 mm normally, 5 cm if knocked off.
        self.assertLess(tilt, 5.0)
      # Still on the near side, at least a tip radius from the centre.
      self.assertLess(np.dot(xy - center, direction), -keep_out.TIP_RADIUS)

  def test_glancing_push_goes_around(self):
    env = make(fixed_target=True)
    env.reset()
    center = pose(env, env.target_block_id)[0][:2]
    direction, side = np.array([1.0, 0.0]), np.array([0.0, 0.02])
    move_to(env, center - 0.08 * direction + side)
    for _ in range(12):
      env.step(0.03 * direction)
    xy, offset, tilt = tip_state(env)
    self.assertGreater(np.dot(xy - center, direction), 0.05)  # Past the block.
    self.assertGreater(xy[1] - center[1], 0.02)  # Deflected sideways.
    self.assertLess(offset, 0.006)
    self.assertLess(tilt, 5.0)

  def test_free_target_is_pushed_by_the_same_sweep(self):
    env = make(fixed_target=False)
    env.reset()
    body = env.target_block_id
    self.assertIsNone(env._keep_out)
    self.assertGreater(env.pybullet_client.getDynamicsInfo(body, -1)[0], 0.0)
    shift, _ = sweep(env, body)
    self.assertGreater(shift, 0.02)

  def test_only_the_target_is_fixed_and_mass_is_restored(self):
    env = make(fixed_target=True, seed=0)
    client = env.pybullet_client
    env._release_target()
    masses = {b: client.getDynamicsInfo(b, -1)[0] for b in env._block_ids}
    self.assertTrue(all(m > 0 for m in masses.values()))
    targets = set()
    for _ in range(8):
      env.reset()
      targets.add(env.target_block_id)
      for body, mass in masses.items():
        expected = 0.0 if body == env.target_block_id else mass
        self.assertEqual(client.getDynamicsInfo(body, -1)[0], expected)
    self.assertGreater(len(targets), 1)  # Several blocks fixed and released.

  def test_needs_a_reward_with_a_target(self):
    env = language_table.LanguageTable(
        block_mode=blocks.LanguageTableBlockVariants.BLOCK_4, seed=0,
        fixed_target=True)
    env.reset()  # No reward, nothing to fix.
    self.assertIsNone(env._keep_out)


@absltest.skipUnless(HAVE_TF_AGENTS, 'the oracle needs tf_agents')
class FixedTargetOracleTest(absltest.TestCase):

  def test_oracle_solves_with_fixed_target(self):
    # pylint: disable=g-import-not-at-top
    from language_table.environments.oracles import push_oracle_rrt_slowdown
    from tf_agents.environments import gym_wrapper
    env = make(fixed_target=True, seed=0)
    env.get_control_frequency = lambda: env._control_frequency
    wrapped = gym_wrapper.GymWrapper(env)
    oracle = push_oracle_rrt_slowdown.ObstacleOrientedPushOracleBoard2dRRT(
        wrapped, use_ee_planner=True)
    solved = 0
    for _ in range(3):
      planned = False
      while not planned:  # As in language_table's eval: skip unplannable ones.
        ts = wrapped.reset()
        planned = oracle.get_plan(wrapped.compute_state())
      pos0, _ = pose(env, env.target_block_id)
      oracle.reset()
      for _ in range(300):
        ts = wrapped.step(oracle.action(ts).action)
        if ts.is_last():
          break
      np.testing.assert_allclose(pose(env, env.target_block_id)[0], pos0,
                                 atol=1e-6)
      solved += int(env.succeeded)
    self.assertGreaterEqual(solved, 2)


if __name__ == '__main__':
  absltest.main()
