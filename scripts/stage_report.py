"""Compact report of one finished stage (engine + size), printed by run_benchmark.sh
between stages so the run can be followed and sanity-checked while it goes.

usage: python scripts/stage_report.py <engine> <size>
"""
import json
import sys
from pathlib import Path

from sizes import parse

ROOT = Path(__file__).resolve().parent.parent
CASES = ("full", "full_pidx", "sq_pidx", "bq_pidx")
SETS = ("unfiltered", "label_lt1", "label_lt10", "label_lt50", "label_lt90")


def kept(runs):
    runs = runs[1:] or runs  # first run is the warm-up
    return {k: sum(r[k] for r in runs) / len(runs) for k in ("recall_at_100", "avg_ms", "p99_ms")}


def main():
    engine, (size, n) = sys.argv[1], parse(sys.argv[2])
    d = ROOT / "results" / "bench" / engine / size
    files = {c: d / f"{c}_b0.json" for c in CASES}
    print(f"  {engine} {size} ({n:,} vectors): {sum(f.exists() for f in files.values())}/{len(CASES)} cases done")
    print(f"  {'case':<10} {'upload s':>9} {'HNSW s':>9} {'disk MB':>9} {'ready':>6}   "
          + "  ".join(f"{s.replace('label_lt', '<') + '%' if s != 'unfiltered' else 'unfilt.':>18}" for s in SETS))
    print(f"  {'':<10} {'':>9} {'':>9} {'':>9} {'':>6}   " + "  ".join(f"{'recall / avg ms':>18}" for _ in SETS))
    for case, f in files.items():
        if not f.exists():
            print(f"  {case:<10} (missing)")
            continue
        r = json.loads(f.read_text())
        ready = r["ready"]["fully_indexed"] and r.get("ready_after_concurrent", {}).get("fully_indexed", True)
        cells = []
        for s in SETS:
            k = kept(r["serial"][s])
            cells.append(f"{k['recall_at_100']:.3f} / {k['avg_ms']:8.2f}")
        print(f"  {case:<10} {r['upload_s']:9.1f} {r['index_build_s']:9.1f} {r['disk']['total_mb']:9.0f} "
              f"{'yes' if ready else 'NO':>6}   " + "  ".join(f"{c:>18}" for c in cells))


if __name__ == "__main__":
    main()
