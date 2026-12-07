"""Greedy decoding with the semantics of ``transformers==4.21.0`` ``GenerationMixin.greedy_search`` (PORT.md C1).

Upstream QA calls ``model.generate(do_sample=False, num_beams=1, no_repeat_ngram_size=3,
min_length=L, max_length=L, pad_token_id=0, eos_token_id=1, ...)`` on a plain
``nn.Module`` that inherits ``GenerationMixin``. Modern ``generate()`` rejects that
module (no ``generation_config``/``can_generate``, kwargs validation, Cache API), so
this module re-implements exactly the path 4.21 takes for those arguments:

* logits processors in 4.21 order: ``NoRepeatNGramLogitsProcessor`` then
  ``MinLengthLogitsProcessor`` (repetition penalty 1, diversity 0 and
  ``remove_invalid_values=False`` add nothing);
* ``MaxLengthCriteria(max_length)``; at least one token is always generated;
* finished sequences are padded with ``pad_token_id``;
* ``RetroModelLMHead`` returns no ``past_key_values``, so 4.21 sets ``past=None`` and
  re-runs the full sequence each step; ``neighbour_ids`` are not carried between
  steps (the retriever cache serves repeated chunks).
"""

from __future__ import annotations

from typing import Any

import torch


def _get_ngrams(ngram_size: int, prev_input_ids: torch.Tensor, num_hypos: int):
    generated_ngrams = [{} for _ in range(num_hypos)]
    for idx in range(num_hypos):
        gen_tokens = prev_input_ids[idx].tolist()
        generated_ngram = generated_ngrams[idx]
        for ngram in zip(*[gen_tokens[i:] for i in range(ngram_size)]):
            prev_ngram_tuple = tuple(ngram[:-1])
            generated_ngram[prev_ngram_tuple] = generated_ngram.get(prev_ngram_tuple, []) + [ngram[-1]]
    return generated_ngrams


def _get_generated_ngrams(banned_ngrams, prev_input_ids, ngram_size: int, cur_len: int):
    start_idx = cur_len + 1 - ngram_size
    ngram_idx = tuple(prev_input_ids[start_idx:cur_len].tolist())
    return banned_ngrams.get(ngram_idx, [])


def calc_banned_ngram_tokens(ngram_size: int, prev_input_ids: torch.Tensor, num_hypos: int, cur_len: int):
    if cur_len + 1 < ngram_size:
        return [[] for _ in range(num_hypos)]
    generated_ngrams = _get_ngrams(ngram_size, prev_input_ids, num_hypos)
    return [
        _get_generated_ngrams(generated_ngrams[hypo_idx], prev_input_ids[hypo_idx], ngram_size, cur_len)
        for hypo_idx in range(num_hypos)
    ]


def no_repeat_ngram(input_ids: torch.Tensor, scores: torch.Tensor, ngram_size: int) -> torch.Tensor:
    if ngram_size <= 0:
        return scores
    num_batch_hypotheses = scores.shape[0]
    cur_len = input_ids.shape[-1]
    for i, banned_tokens in enumerate(calc_banned_ngram_tokens(ngram_size, input_ids, num_batch_hypotheses, cur_len)):
        scores[i, banned_tokens] = -float("inf")
    return scores


def min_length(input_ids: torch.Tensor, scores: torch.Tensor, length: int, eos_token_id: int) -> torch.Tensor:
    if length > 0 and input_ids.shape[-1] < length:
        scores[:, eos_token_id] = -float("inf")
    return scores


@torch.no_grad()
def greedy_generate(
    model,
    input_ids: torch.LongTensor,
    *,
    min_length_: int,
    max_length: int,
    no_repeat_ngram_size: int = 3,
    pad_token_id: int = 0,
    eos_token_id: int = 1,
    **model_kwargs: Any,
) -> torch.LongTensor:
    unfinished_sequences = input_ids.new(input_ids.shape[0]).fill_(1)
    while True:
        model_inputs = model.prepare_inputs_for_generation(input_ids, **model_kwargs)
        outputs = model(**model_inputs, return_dict=True, output_attentions=False, output_hidden_states=False)
        next_token_logits = outputs.logits[:, -1, :]
        scores = no_repeat_ngram(input_ids, next_token_logits, no_repeat_ngram_size)
        scores = min_length(input_ids, scores, min_length_, eos_token_id)
        next_tokens = torch.argmax(scores, dim=-1)
        next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        unfinished_sequences = unfinished_sequences.mul((next_tokens != eos_token_id).long())
        if unfinished_sequences.max() == 0 or input_ids.shape[-1] >= max_length:
            break
    return input_ids
