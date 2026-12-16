"""Dense (shaped) version of the block2block reward."""

from language_table.environments.rewards import block2block
import numpy as np


class DenseBlockToBlockReward(block2block.BlockToBlockReward):
  """block2block with a shaped reward on every step.

  Before success the reward is
    0.9 * exp(-20 * |block - target|) + 0.1 * exp(-10 * |block - effector|),
  in (0, 1); on success (the parent's test: block centres closer than the
  goal distance, after any delay_reward_steps) it is 1.0 and the episode ends.
  """

  def reward(self, state):
    # Keep the parent's success test and its goal-region bookkeeping.
    _, done = super().reward(state)
    if done:
      return 1.0, True
    start, _ = self._get_pose_for_block(self._start_block, state)
    target, _ = self._get_pose_for_block(self._target_block, state)
    goal_dist = np.linalg.norm(start - target)
    grip_dist = np.linalg.norm(start - state['effector_translation'])
    reward = 0.9 * np.exp(-20 * goal_dist) + 0.1 * np.exp(-10 * grip_dist)
    return float(reward), False


class ScaledDenseBlockToBlockReward(DenseBlockToBlockReward):
  """DenseBlockToBlockReward halved before success; 1.0 on success.

  Near the target the dense reward pays 0.2-0.4 per step for an untouched
  layout; halved, success pays about five times the best state before it.
  Halving is exact, so a dense run's stored rewards convert exactly.
  """

  def reward(self, state):
    reward, done = super().reward(state)
    return (reward if done else 0.5 * reward), done
