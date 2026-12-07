"""Tests for instructions."""

from absl.testing import absltest
from language_table.environments import blocks
from language_table.environments import language_table
from language_table.environments.rewards import block2block
from language_table.language import instructions


class InstructionsTest(absltest.TestCase):

  def test_block4_count_and_examples(self):
    sentences = instructions.block2block_instructions(
        blocks.LanguageTableBlockVariants.BLOCK_4)
    # 4 verbs x 4 prepositions x 12 ordered pairs x 3 x 3 names.
    self.assertLen(sentences, 1728)
    self.assertEqual(sentences, sorted(set(sentences)))
    self.assertIn('push the red moon to the blue cube', sentences)
    self.assertIn('move the star next to the yellow block', sentences)

  def test_every_sampled_instruction_is_listed(self):
    sentences = set(instructions.block2block_instructions(
        blocks.LanguageTableBlockVariants.BLOCK_4))
    env = language_table.LanguageTable(
        block_mode=blocks.LanguageTableBlockVariants.BLOCK_4,
        reward_factory=block2block.BlockToBlockReward, seed=0)
    for _ in range(100):
      obs = env.reset()
      self.assertIn(env.decode_instruction(obs['instruction']), sentences)


if __name__ == '__main__':
  absltest.main()
