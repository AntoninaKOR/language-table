"""Writes the T5 cache of a task's instructions.

The cache has multi_object_fetch's language/embeds.pkl format, a pickled
(token_cache, embed_cache, token_str_cache) of {sentence: T5-small token ids
(without the end token)}, {sentence: T5-small encoder outputs (num_ids, 512)}
and {sentence: the ids' text pieces}, each with a '<pad>' entry, e.g.:

  python -m language_table.language.embed_t5 --block_mode BLOCK_4

writes block4_block2block_t5.pkl and block4_block2block.txt here. Needs torch,
transformers and sentencepiece.
"""

import argparse
import os
import pickle

from language_table.environments import blocks
from language_table.language import instructions


def embed(sentences):
  """The three caches of sentences, as multi_object_fetch's."""
  import torch  # pylint: disable=g-import-not-at-top
  from transformers import T5EncoderModel, T5Tokenizer  # pylint: disable=g-import-not-at-top

  tokenizer = T5Tokenizer.from_pretrained('t5-small', legacy=False)
  model = T5EncoderModel.from_pretrained('t5-small').eval()
  token_cache, embed_cache, token_str_cache = {}, {}, {}
  for sentence in sentences:
    tokens = tokenizer(sentence, return_tensors='pt', add_special_tokens=False)
    ids = tokens['input_ids'][0].numpy()
    with torch.no_grad():
      embed_cache[sentence] = model(**tokens).last_hidden_state[0].numpy()
    token_cache[sentence] = ids
    pieces, previous = [], ''
    for end in range(1, len(ids) + 1):
      text = tokenizer.decode(ids[:end])
      pieces.append(text[len(previous):] if text.startswith(previous) else text)
      previous = text
    token_str_cache[sentence] = pieces
  token_cache['<pad>'] = tokenizer.pad_token_id
  token_str_cache['<pad>'] = ['<pad>']
  pad = tokenizer('<pad>', add_special_tokens=False, return_tensors='pt')
  with torch.no_grad():
    embed_cache['<pad>'] = model(**pad).last_hidden_state[0][0].numpy()
  return token_cache, embed_cache, token_str_cache


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--block_mode', default='BLOCK_4',
                      choices=[mode.name for mode in blocks.LanguageTableBlockVariants])
  parser.add_argument('--outdir', default=os.path.dirname(__file__))
  args = parser.parse_args()
  sentences = instructions.block2block_instructions(
      blocks.LanguageTableBlockVariants[args.block_mode])
  if not sentences:
    raise ValueError(f'{args.block_mode} has no block2block instructions '
                     '(it needs at least 2 blocks).')
  stem = os.path.join(args.outdir, f'{args.block_mode.lower().replace("_", "")}_block2block')
  with open(f'{stem}.txt', 'w') as f:
    f.write('\n'.join(sentences) + '\n')
  caches = embed(sentences)
  with open(f'{stem}_t5.pkl', 'wb') as f:
    pickle.dump(caches, f)
  lengths = [len(ids) for sentence, ids in caches[0].items() if sentence != '<pad>']
  print(f'{len(sentences)} sentences, at most {max(lengths)} T5 ids -> {stem}_t5.pkl')


if __name__ == '__main__':
  main()
