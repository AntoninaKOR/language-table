"""Tests for block2block_dense."""

from absl.testing import absltest
from language_table.environments import blocks
from language_table.environments import language_table
from language_table.environments.rewards import block2block
from language_table.environments.rewards import block2block_dense
import numpy as np


def make(reward=block2block_dense.DenseBlockToBlockReward):
  return language_table.LanguageTable(
      block_mode=blocks.LanguageTableBlockVariants.BLOCK_4,
      reward_factory=reward, seed=0)


def place_start_block(env, offset):
  """Puts the block to push at `offset` (x) from the target block."""
  calc = env._reward_calculator
  start = env._block_to_pybullet_id[calc._start_block]
  target = env._block_to_pybullet_id[calc._target_block]
  target_pos, _ = env.pybullet_client.getBasePositionAndOrientation(target)
  env.pybullet_client.resetBasePositionAndOrientation(
      start, np.array(target_pos) + [offset, 0, 0], [0, 0, 0, 1])


class DenseBlockToBlockRewardTest(absltest.TestCase):

  def test_dense_reward_is_shaped_and_one_on_success(self):
    env = make()
    env.reset()
    rewards = [env.step(np.zeros(2))[1] for _ in range(3)]
    self.assertTrue(all(0 < r < 1 for r in rewards))
    # Next to the target: success, reward 1. Score that state directly, as a
    # physics step could push the blocks apart.
    place_start_block(env, 0.045)
    self.assertEqual(env._reward_calculator.reward(env._compute_state()),
                     (1.0, True))

  def test_dense_reward_grows_as_the_block_nears_the_target(self):
    env = make()
    env.reset()
    rewards = []
    for offset in (0.3, 0.2, 0.1):
      place_start_block(env, offset)
      rewards.append(env._reward_calculator.reward(env._compute_state())[0])
    self.assertLess(rewards[0], rewards[1])
    self.assertLess(rewards[1], rewards[2])

  def test_sparse_reward_is_unchanged(self):
    env = make(block2block.BlockToBlockReward)
    env.reset()
    self.assertEqual(env.step(np.zeros(2))[1], 0.0)


if __name__ == '__main__':
  absltest.main()
