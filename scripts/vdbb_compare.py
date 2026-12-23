"""Cross-check: VectorDBBench's own results vs ours (scripts/bench.py).

Both use the same data, HNSW parameters (m=16, ef_construct=200, ef_search=128,
k=100), 4 GB DB containers and concurrency levels 1/5/10/20 x 30 s, unfiltered.
Matching case: VectorDBBench's Qdrant client creates an integer payload index
on `id` before loading, so it corresponds to our `full_pidx`; its pgvector
client has no extra index, so it corresponds to our `full`.

Input : results/QdrantLocal/*.json, results/PgVector/*.json (scripts/run_vdbb.sh)
        results/bench/<engine>/<size>/{full_pidx,full}_b0.json
Output: results/vdbb_crosscheck.md
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ENGINES = {"qdrant": "QdrantLocal", "pgvector": "PgVector"}
OUR_CASE = {"qdrant": "full_pidx", "pgvector": "full"}


def sizes():
    """Sizes with a VectorDBBench result (from its file names), smallest first."""
    found = {re.search(r"-(\d+[km]?)-\d{8}-", f.name)[1] for f in RES.glob("*/result_*.json")}
    unit = {"k": 1e3, "m": 1e6}
    return sorted(found, key=lambda s: float(s.rstrip("km")) * unit.get(s[-1], 1))


def vdbb(engine, size):
    """Latest VectorDBBench result for this engine and size."""
    files = sorted((RES / ENGINES[engine]).glob(f"result_*_{engine}-{size}-*.json"))
    if not files:
        return None
    m = json.loads(files[-1].read_text())["results"][0]["metrics"]
    conc = dict(zip(m["conc_num_list"], m["conc_qps_list"]))
    return {"insert_s": m["insert_duration"], "optimize_s": m["optimize_duration"], "recall": m["recall"],
            "p50": m["serial_latency_p50"] * 1000, "p95": m["serial_latency_p95"] * 1000,
            "p99": m["serial_latency_p99"] * 1000, "qps": conc}


def ours(engine, size):
    f = RES / "bench" / engine / size / f"{OUR_CASE[engine]}_b0.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    runs = d["serial"]["unfiltered"][1:]  # first run dropped
    avg = lambda k: sum(r[k] for r in runs) / len(runs)
    return {"insert_s": d["upload_s"], "optimize_s": d["index_build_s"], "recall": avg("recall_at_100"),
            "p50": avg("p50_ms"), "p95": avg("p95_ms"), "p99": avg("p99_ms"),
            "qps": {c["concurrency"]: c["qps"] for c in d["concurrent"]}}


def main():
    rows = ["| Engine | Size | Source | Insert s | Optimize s | Recall@100 | p50 ms | p95 ms | p99 ms "
            "| QPS 1 / 5 / 10 / 20 clients |", "|---|---|---|---|---|---|---|---|---|---|"]
    for engine in ENGINES:
        for size in sizes():
            for name, r in (("VectorDBBench", vdbb(engine, size)), (f"ours ({OUR_CASE[engine]})", ours(engine, size))):
                if r is None:
                    continue
                qps = " / ".join(f"{r['qps'].get(n, float('nan')):,.0f}" for n in (1, 5, 10, 20))
                rows.append(f"| {engine} | {size} | {name} | {r['insert_s']:.1f} | {r['optimize_s']:.1f} | "
                            f"{r['recall']:.4f} | {r['p50']:.2f} | {r['p95']:.2f} | {r['p99']:.2f} | {qps} |")
    out = RES / "vdbb_crosscheck.md"
    out.write_text("# VectorDBBench cross-check (unfiltered)\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
