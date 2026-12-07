"""Every instruction a Language-Table task can give, e.g. for caching their T5 embeddings."""

import itertools

from language_table.environments import blocks
from language_table.environments.rewards import synonyms


def block2block_instructions(block_mode):
  """All block2block instructions of a block mode, sorted.

  BlockToBlockReward (and its dense version) sample a verb, a name of the
  block to push, a preposition and a name of the target block, with names
  from synonyms.get_block_synonyms given the blocks on the table.

  Args:
    block_mode: a blocks.LanguageTableBlockVariants.

  Returns:
    The sentences, sorted.
  """
  sentences = set()
  subsets = []
  for training in (True, False):
    subsets += blocks.get_all_block_subsets(block_mode, training)
  for blocks_on_table in subsets:
    names = {
        block: synonyms.get_block_synonyms(block, blocks_on_table)
        for block in blocks_on_table
    }
    for start, target in itertools.permutations(blocks_on_table, 2):
      for verb, preposition in itertools.product(synonyms.PUSH_VERBS,
                                                 synonyms.PREPOSITIONS):
        for start_name, target_name in itertools.product(names[start],
                                                         names[target]):
          sentences.add(f'{verb} {start_name} {preposition} {target_name}')
  return sorted(sentences)
