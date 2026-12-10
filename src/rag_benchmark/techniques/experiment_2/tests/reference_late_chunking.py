"""Verbatim reference code from jina-ai/late-chunking @ 1d3bb02 (Apache-2.0), used only by tests.

``chunk_by_sentences`` and ``chunked_pooling`` come from ``chunked_pooling/__init__.py``.
``embed_with_overlap`` and ``extend_special_tokens`` are the bodies of
``AbsTaskChunkedRetrieval._embed_with_overlap`` and ``_extend_special_tokens`` in
``chunked_pooling/mteb_chunked_eval.py``, with ``self.*`` attributes turned into
arguments. Copyright Jina AI GmbH.
"""

import torch


def chunk_by_sentences(input_text: str, tokenizer: callable):
    inputs = tokenizer(input_text, return_tensors='pt', return_offsets_mapping=True)
    punctuation_mark_id = tokenizer.convert_tokens_to_ids('.')
    sep_id = tokenizer.convert_tokens_to_ids('[SEP]')
    token_offsets = inputs['offset_mapping'][0]
    token_ids = inputs['input_ids'][0]
    chunk_positions = [
        (i, int(start + 1))
        for i, (token_id, (start, end)) in enumerate(zip(token_ids, token_offsets))
        if token_id == punctuation_mark_id
        and (
            token_offsets[i + 1][0] - token_offsets[i][1] > 0
            or token_ids[i + 1] == sep_id
        )
    ]
    chunks = [
        input_text[x[1] : y[1]]
        for x, y in zip([(1, 0)] + chunk_positions[:-1], chunk_positions)
    ]
    span_annotations = [
        (x[0], y[0]) for (x, y) in zip([(1, 0)] + chunk_positions[:-1], chunk_positions)
    ]
    return chunks, span_annotations


def chunked_pooling(
    model_output: 'BatchEncoding', span_annotation: list, max_length=None
):
    token_embeddings = model_output[0]
    outputs = []
    for embeddings, annotations in zip(token_embeddings, span_annotation):
        if (
            max_length is not None
        ):  # remove annotations which go bejond the max-length of the model
            annotations = [
                (start, min(end, max_length - 1))
                for (start, end) in annotations
                if start < (max_length - 1)
            ]
        pooled_embeddings = [
            embeddings[start:end].sum(dim=0) / (end - start)
            for start, end in annotations
            if (end - start) >= 1
        ]
        pooled_embeddings = [
            embedding.float().detach().cpu().numpy() for embedding in pooled_embeddings
        ]
        outputs.append(pooled_embeddings)

    return outputs


def embed_with_overlap(model, model_inputs, long_late_chunking_embed_size, long_late_chunking_overlap_size):
    len_tokens = len(model_inputs["input_ids"][0])

    if len_tokens > long_late_chunking_embed_size:
        indices = []
        for i in range(
            0,
            len_tokens,
            long_late_chunking_embed_size
            - long_late_chunking_overlap_size,
        ):
            start = i
            end = min(i + long_late_chunking_embed_size, len_tokens)
            indices.append((start, end))
    else:
        indices = [(0, len_tokens)]

    outputs = []
    for start, end in indices:
        batch_inputs = {k: v[:, start:end] for k, v in model_inputs.items()}

        with torch.no_grad():
            model_output = model(**batch_inputs)

        if start > 0:
            outputs.append(
                model_output[0][:, long_late_chunking_overlap_size :]
            )
        else:
            outputs.append(model_output[0])

    return torch.cat(outputs, dim=1)


def extend_special_tokens(
    annotations, n_instruction_tokens=0, include_prefix=True, include_sep=True
):
    new_annotations = []
    for i in range(len(annotations)):
        add_left_offset = 1 if (not include_prefix) or int(i > 0) else 0
        left_offset = 1 + n_instruction_tokens
        left = (
            annotations[i][0] + add_left_offset * left_offset
        )  # move everything by one for [CLS]

        add_sep = 1 if include_sep and ((i + 1) == len(annotations)) else 0
        right_offset = left_offset + add_sep
        right = (
            annotations[i][1] + right_offset
        )  # move everything by one for [CLS] and the last one for [SEP]

        new_annotations.append((left, right))
    return new_annotations
