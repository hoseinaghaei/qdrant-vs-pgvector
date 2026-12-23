"""Add a generated integer payload field `label` (0..99) to every subset and
compute exact filtered ground truth for the filter `label < p`.

Each label value is given to exactly 1% of the rows (seeded permutation), so
`label < p` matches exactly p% of the vectors. The vectors stay the real
DBpedia-OpenAI embeddings; only this filter field is generated, the same way
VectorDBBench and Qdrant's filtered benchmark build their filter cases.

Input  (datasets/<name>/): orig_ids.npy, test.parquet + datasets/raw/vectors.npy
Output (datasets/<name>/): labels.npy (id -> label),
                           neighbors_label_lt{p}.parquet (id, neighbors_id)

usage: python scripts/make_filters.py [sizes...]   e.g. 10k 500k 1m   (default: 1k 10k 100k 500k)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from make_subsets import CHUNK, K, OUT, RAW, SEED
from sizes import DEFAULT, dataset_dir, parse

PERCENTS = (1, 10, 50, 90)


def make_labels(n):
    """Exactly n/100 rows per label value 0..99, randomly placed."""
    return (np.random.default_rng(SEED).permutation(n) * 100 // n).astype(np.int32)


def filtered_ground_truth(queries, vectors, rows, labels):
    """Exact top-K among rows with label < p, for every p in PERCENTS in one pass."""
    best = {p: (np.full((len(queries), K), -np.inf, dtype=np.float32),
                np.full((len(queries), K), -1, dtype=np.int64)) for p in PERCENTS}
    for start in range(0, len(rows), CHUNK):
        block = np.ascontiguousarray(vectors[rows[start:start + CHUNK]])
        scores = queries @ block.T
        ids = np.arange(start, start + len(block))
        for p in PERCENTS:
            keep = labels[start:start + len(block)] < p
            if not keep.any():
                continue
            s = np.concatenate([best[p][0], scores[:, keep]], axis=1)
            i = np.concatenate([best[p][1], np.broadcast_to(ids[keep], (len(queries), keep.sum()))], axis=1)
            top = np.argpartition(-s, K - 1, axis=1)[:, :K] if s.shape[1] > K else np.argsort(-s, axis=1)[:, :K]
            best[p] = (np.take_along_axis(s, top, axis=1), np.take_along_axis(i, top, axis=1))
    out = {}
    for p, (s, i) in best.items():
        order = np.argsort(-s, axis=1)
        s, i = np.take_along_axis(s, order, axis=1), np.take_along_axis(i, order, axis=1)
        # Fewer than K matching rows (e.g. 1% of 1K = 10): keep only real neighbours.
        out[p] = [row[np.isfinite(sc)] for row, sc in zip(i, s)]
    return out


def main():
    vectors = np.load(RAW / "vectors.npy", mmap_mode="r")
    for name in (dataset_dir(n) for n in sorted({parse(t)[1] for t in sys.argv[1:] or DEFAULT})):
        t0 = time.time()
        d = OUT / name
        rows = np.load(d / "orig_ids.npy")
        test = pq.read_table(d / "test.parquet")
        queries = np.stack(test.column("emb").to_numpy(zero_copy_only=False)).astype(np.float32)

        labels = make_labels(len(rows))
        np.save(d / "labels.npy", labels)
        for p, gt in filtered_ground_truth(queries, vectors, rows, labels).items():
            pq.write_table(pa.table({"id": pa.array(np.arange(len(queries), dtype=np.int64)),
                                     "neighbors_id": pa.array(gt, type=pa.list_(pa.int64()))}),
                           d / f"neighbors_label_lt{p}.parquet")
        print(f"{name}: labels + filtered top-{K} GT for label < {PERCENTS} in {time.time() - t0:.1f}s",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
