"""Tests for instructions."""

from absl.testing import absltest
from absl.testing import parameterized
from language_table.environments import blocks
from language_table.environments import language_table
from language_table.environments.rewards import block2block
from language_table.environments.rewards import block2block_dense
from language_table.language import instructions


class InstructionsTest(parameterized.TestCase):

  def test_block4_count_and_examples(self):
    sentences = instructions.block2block_instructions(
        blocks.LanguageTableBlockVariants.BLOCK_4)
    # 4 verbs x 4 prepositions x 12 ordered pairs x 3 x 3 names.
    self.assertLen(sentences, 1728)
    self.assertEqual(sentences, sorted(set(sentences)))
    self.assertIn('push the red moon to the blue cube', sentences)
    self.assertIn('move the star next to the yellow block', sentences)

  def test_one_block_has_no_instructions(self):
    self.assertEmpty(instructions.block2block_instructions(
        blocks.LanguageTableBlockVariants.BLOCK_1))

  @parameterized.parameters(
      (blocks.LanguageTableBlockVariants.BLOCK_4,
       block2block.BlockToBlockReward, False),
      (blocks.LanguageTableBlockVariants.BLOCK_4,
       block2block_dense.DenseBlockToBlockReward, True),
      (blocks.LanguageTableBlockVariants.BLOCK_8,
       block2block_dense.DenseBlockToBlockReward, False),
  )
  def test_every_sampled_instruction_is_listed(self, block_mode, reward,
                                               fixed_target):
    sentences = set(instructions.block2block_instructions(block_mode))
    env = language_table.LanguageTable(
        block_mode=block_mode, reward_factory=reward, seed=0,
        fixed_target=fixed_target)
    for _ in range(60):
      obs = env.reset()
      self.assertIn(env.decode_instruction(obs['instruction']), sentences)


if __name__ == '__main__':
  absltest.main()
