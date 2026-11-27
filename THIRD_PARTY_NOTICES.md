# Third-party notices

## RETRO

Model architecture and evaluation conventions originate from
[TobiasNorlund/retro](https://github.com/TobiasNorlund/retro), commit `6945cdd`,
licensed under Apache License 2.0. Model weights are supplied separately and
are not redistributed by this repository.

## PipeRAG

The RETRO/PipeRAG model, QA, perplexity, performance-model and latency code is
vendored from [amazon-science/piperag](https://github.com/amazon-science/piperag),
commit `b6eb158`, licensed under Apache License 2.0, under `src/rag_benchmark/techniques/piperag/`
together with its `LICENSE`, `NOTICE` and `ATTRIBUTION.txt`. The changes are
limited to the patches listed in `src/rag_benchmark/techniques/piperag/PATCHES.md`. That file and
`PATCHES.diff` are the notice of each changed file. The source files carry no
added comments. `qa/faiss_retrieval.py` is a reconstruction of a module that
upstream references but did not publish.

PipeRAG citation: *PipeRAG: Fast Retrieval-Augmented Generation via Algorithm-
System Co-design* (Amazon Science). No PipeRAG or RETRO checkpoint is included.
