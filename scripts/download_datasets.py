"""Download C4 realnewslike, Wikipedia 20231101.en and NQ-open into dataset/.

Usage:
    uv run --no-sync --with "pyarrow>=17,<22" --with hf_xet python scripts/download_datasets.py --dataset all

huggingface_hub is already installed through sentence-transformers. pyarrow reads the
Wikipedia parquet shards and comes from --with, so uv.lock does not change.
pyarrow 22+ needs NumPy 2, but the benchmark pins NumPy 1.x. hf_xet makes downloads faster.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_benchmark.data_download import main  # noqa: E402

if __name__ == "__main__":
    main()
