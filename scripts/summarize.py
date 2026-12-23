"""Aggregate results/bench/**.json into tables and charts.

Repetition rule: inside each build the first serial run of every query set is
a warm-up and dropped; the remaining runs are averaged (mean, plus std over
runs). If a case was built more than once, the first build is dropped too.

Output: results/bench/summary.md, summary_{build,query,conc}.csv, charts/*.png
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "bench"
CHARTS = RES / "charts"
SIZES = {}  # size name -> vectors, filled from the results found (sorted by size)
ENGINES = ("qdrant", "pgvector")
CASES = ("full", "full_pidx", "sq_pidx", "bq_pidx")
CASE_LABEL = {"full": "no quantization, no payload index", "full_pidx": "no quantization + payload index",
              "sq_pidx": "scalar quantization + payload index", "bq_pidx": "binary quantization + payload index"}
QSETS = ("unfiltered", "label_lt1", "label_lt10", "label_lt50", "label_lt90")
LAT = ("avg_ms", "p50_ms", "p75_ms", "p95_ms", "p99_ms")
MEM_PHASES = ("upload", "payload_index", "index_build", "query_concurrent", "query_unfiltered")

# Reference categorical palette, slots 1-2 (validated pair); text in neutral ink.
COLOR = {"qdrant": "#2a78d6", "pgvector": "#eb6834"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load():
    runs = defaultdict(list)
    for f in RES.glob("*/*/*.json"):
        r = json.loads(f.read_text())
        runs[(r["engine"], r["size"], r["case"])].append(r)
    SIZES.update(sorted({r["size"]: r["n"] for v in runs.values() for r in v}.items(), key=lambda kv: kv[1]))
    # Drop the warm-up build when there is more than one.
    return {k: sorted(v, key=lambda r: r["build"])[1:] or v for k, v in runs.items()}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else np.nan


def tables(data):
    build, query, conc = [], [], []
    for (eng, size, case), builds in sorted(data.items()):
        key = {"engine": eng, "size": size, "n": SIZES[size], "case": case, "builds_kept": len(builds),
               "queries": builds[0].get("queries", 1000), "runs": builds[0].get("runs", 4),
               "reused_table": bool(builds[0].get("reused"))}
        row = key | {m: mean([b.get(m) for b in builds])
                     for m in ("upload_s", "payload_index_s", "index_build_s", "settle_s", "load_s")}
        row["fully_indexed_all"] = all(b.get("ready", {}).get("fully_indexed") for b in builds)
        for part in ("vectors_mb", "vector_index_mb", "payload_index_mb", "quantized_mb", "wal_mb", "total_mb"):
            row[f"disk_{part}"] = mean([b["disk"].get(part) for b in builds])
        for ph in MEM_PHASES:
            row[f"mem_{ph}_peak_mb"] = mean([b["memory"].get(ph, {}).get("used_peak_mb") for b in builds])
            # usage incl. inactive page cache: how close the container is to its 4 GB limit
            row[f"mem_{ph}_usage_peak_mb"] = mean([b["memory"].get(ph, {}).get("usage_peak_mb") for b in builds])
        build.append(row)

        for qs in QSETS:
            rs = [r for b in builds for r in (b["serial"][qs][1:] or b["serial"][qs])]
            q = key | {"query_set": qs, "runs_kept": len(rs)}
            for m in ("recall_at_10", "recall_at_100", "qps", *LAT):
                vals = [r[m] for r in rs]
                q[m], q[f"{m}_std"] = float(np.mean(vals)), float(np.std(vals))
            plans = [b["plans"][qs] for b in builds if b["plans"].get(qs)]
            q["pg_access_path"] = plans[0]["access"] if plans else ""
            query.append(q)

        levels = defaultdict(list)
        for b in builds:
            for c in b["concurrent"]:
                levels[c["concurrency"]].append(c)
        for n, cs in sorted(levels.items()):
            conc.append(key | {"concurrency": n, "qps": mean([c["qps"] for c in cs])}
                        | {m: mean([c[m] for c in cs]) for m in LAT})
    return pd.DataFrame(build), pd.DataFrame(query), pd.DataFrame(conc)


def growth_exponent(df, col):
    """Slope of log(metric) vs log(n): ~1 linear, <1 sub-linear, >1 super-linear."""
    df = df[df["n"] >= 10_000].dropna(subset=[col])
    if len(df) < 2 or (df[col] <= 0).any():
        return np.nan
    return float(np.polyfit(np.log(df["n"]), np.log(df[col]), 1)[0])


# ---------------------------------------------------------------- charts

def style(ax, title, ylabel, logx=True, logy=False):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(list(SIZES.values()), list(SIZES))
        ax.set_xlim(min(SIZES.values()) * 0.7, max(SIZES.values()) * 1.5)
        ax.minorticks_off()
    if logy:
        # 1-2-5 ticks with plain labels, so a range inside one decade still has labels.
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def line(ax, df, x, y, eng, label=True):
    d = df[df.engine == eng].sort_values(x)
    if d.empty:
        return
    ax.plot(d[x], d[y], color=COLOR[eng], linewidth=2, marker="o", markersize=5,
            markeredgecolor=SURFACE, markeredgewidth=2, label=eng if label else None)


def figure(nrows, ncols, title, w=4.2, h=3.0):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 0.6), squeeze=False,
                             facecolor=SURFACE)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    return fig, axes


def save(fig, axes, name):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(CHARTS / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def charts(build, query, conc):
    CHARTS.mkdir(parents=True, exist_ok=True)
    cases = [c for c in CASES if c in set(build.case)]

    # Load phases vs size.
    fig, axes = figure(1, 3, "Load phases vs dataset size (no quantization + payload index)")
    b = build[build.case == "full_pidx"]
    for ax, (col, t) in zip(axes[0], (("upload_s", "Upload"), ("payload_index_s", "Payload index build"),
                                      ("index_build_s", "HNSW index build"))):
        style(ax, t, "seconds (log)", logy=True)
        for e in ENGINES:
            line(ax, b, "n", col, e)
    save(fig, axes, "load_phases.png")

    # Index build per case.
    fig, axes = figure(1, len(cases), "HNSW index build time by case")
    for ax, c in zip(axes[0], cases):
        style(ax, CASE_LABEL[c], "seconds (log)", logy=True)
        for e in ENGINES:
            line(ax, build[build.case == c], "n", "index_build_s", e)
    save(fig, axes, "index_build_by_case.png")

    # Unfiltered latency percentiles and recall per case.
    for metric, label, logy in (("avg_ms", "average latency, ms", True), ("p99_ms", "p99 latency, ms", True),
                                ("recall_at_100", "recall@100", False), ("qps", "serial QPS", True)):
        fig, axes = figure(1, len(cases), f"Unfiltered search: {label} vs dataset size")
        for ax, c in zip(axes[0], cases):
            style(ax, CASE_LABEL[c], label, logy=logy)
            for e in ENGINES:
                line(ax, query[(query.case == c) & (query.query_set == "unfiltered")], "n", metric, e)
        save(fig, axes, f"unfiltered_{metric}.png")

    # All latency percentiles, unfiltered, no quantization.
    fig, axes = figure(1, len(LAT), "Unfiltered latency percentiles (no quantization + payload index)", w=3.4)
    q = query[(query.case == "full_pidx") & (query.query_set == "unfiltered")]
    for ax, m in zip(axes[0], LAT):
        style(ax, m.replace("_ms", ""), "ms (log)", logy=True)
        for e in ENGINES:
            line(ax, q, "n", m, e)
    save(fig, axes, "latency_percentiles.png")

    # Filtered search: latency and recall vs selectivity, with / without payload index.
    f = query[query.query_set != "unfiltered"].copy()
    f["pct"] = f.query_set.str.replace("label_lt", "").astype(int)
    sizes = [s for s in SIZES if s in set(f["size"])]
    for metric, label, logy in (("avg_ms", "average latency, ms", True), ("p99_ms", "p99 latency, ms", True),
                                ("recall_at_100", "recall@100", False)):
        fig, axes = figure(len(sizes), 2, f"Filtered search: {label} vs % of rows matching the filter")
        for r, s in enumerate(sizes):
            for col, c in enumerate(("full", "full_pidx")):
                ax = axes[r][col]
                style(ax, f"{s} · {'with' if c == 'full_pidx' else 'without'} payload index", label,
                      logx=False, logy=logy)
                ax.set_xscale("log")
                ax.set_xticks([1, 10, 50, 90], ["1%", "10%", "50%", "90%"])
                ax.minorticks_off()
                for e in ENGINES:
                    line(ax, f[(f["size"] == s) & (f.case == c)], "pct", metric, e)
        save(fig, axes, f"filtered_{metric}.png")

    # Memory per phase.
    fig, axes = figure(1, len(MEM_PHASES), "DB container memory, peak per phase (limit 4 GB)", w=3.4)
    for ax, ph in zip(axes[0], MEM_PHASES):
        style(ax, ph.replace("_", " "), "MB")
        ax.axhline(4096, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        for e in ENGINES:
            line(ax, b, "n", f"mem_{ph}_peak_mb", e)
    save(fig, axes, "memory_phases.png")

    # Disk footprint per case.
    fig, axes = figure(1, len(cases), "On-disk size (total) by case")
    for ax, c in zip(axes[0], cases):
        style(ax, CASE_LABEL[c], "MB (log)", logy=True)
        for e in ENGINES:
            line(ax, build[build.case == c], "n", "disk_total_mb", e)
    save(fig, axes, "disk_total.png")

    # Throughput vs concurrency.
    sizes = [s for s in SIZES if s in set(conc["size"])]
    fig, axes = figure(len(cases), len(sizes), "Throughput vs concurrent clients", w=3.4, h=2.6)
    for r, c in enumerate(cases):
        for col, s in enumerate(sizes):
            ax = axes[r][col]
            style(ax, f"{s} · {c}", "QPS", logx=False)
            for e in ENGINES:
                line(ax, conc[(conc.case == c) & (conc["size"] == s)], "concurrency", "qps", e)
    save(fig, axes, "qps_concurrency.png")


# ---------------------------------------------------------------- markdown

def fmt(v, nd=2):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{nd}f}"


def markdown(build, query, conc):
    out = ["# Benchmark summary", "",
           "Generated by `scripts/summarize.py`. One build per case; every query set ran 4 times, the first "
           "run dropped and the rest averaged. Latencies in ms, times in s, sizes in MB.", ""]

    out += [f"## Growth with dataset size (log-log slope, 10K → {list(SIZES)[-1].upper()})", "",
            "≈1 means linear growth, <1 sub-linear, >1 super-linear.", "",
            "| Engine | Case | Upload | HNSW build | Avg latency (unfiltered) | p99 latency (unfiltered) |",
            "|---|---|---|---|---|---|"]
    for e in ENGINES:
        for c in CASES:
            b, q = build[(build.engine == e) & (build.case == c)], query[
                (query.engine == e) & (query.case == c) & (query.query_set == "unfiltered")]
            if b.empty:
                continue
            out.append(f"| {e} | {c} | {fmt(growth_exponent(b, 'upload_s'))} | "
                       f"{fmt(growth_exponent(b, 'index_build_s'))} | {fmt(growth_exponent(q, 'avg_ms'))} | "
                       f"{fmt(growth_exponent(q, 'p99_ms'))} |")
    out.append("")

    for s in SIZES:
        b = build[build["size"] == s]
        if b.empty:
            continue
        out += [f"## {s} ({SIZES[s]:,} vectors)", "", "### Load, disk and memory", "",
                "| Engine | Case | Queries × runs | Reused table | Upload s | Payload idx s | HNSW build s | Total load s | Payload idx MB "
                "| HNSW idx MB | Quantized MB | Disk total MB | Mem peak upload | Mem peak build | Mem peak query |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in b.sort_values(["case", "engine"]).iterrows():
            out.append(f"| {r.engine} | {r.case} | {r.queries} × {r.runs} | {'yes' if r.reused_table else ''} | "
                       f"{fmt(r.upload_s)} | {fmt(r.payload_index_s)} | "
                       f"{fmt(r.index_build_s)} | {fmt(r.load_s)} | {fmt(r.disk_payload_index_mb)} | "
                       f"{fmt(r.disk_vector_index_mb)} | {fmt(r.disk_quantized_mb)} | {fmt(r.disk_total_mb)} | "
                       f"{fmt(r.mem_upload_peak_mb, 0)} | {fmt(r.mem_index_build_peak_mb, 0)} | "
                       f"{fmt(r.mem_query_unfiltered_peak_mb, 0)} |")
        out += ["", "### Serial search (k = 100)", "",
                "| Engine | Case | Query set | Recall@10 | Recall@100 | Avg | p50 | p75 | p95 | p99 | QPS | pg plan |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        q = query[query["size"] == s]
        for _, r in q.sort_values(["case", "query_set", "engine"]).iterrows():
            out.append(f"| {r.engine} | {r.case} | {r.query_set} | {fmt(r.recall_at_10, 4)} | "
                       f"{fmt(r.recall_at_100, 4)} | {fmt(r.avg_ms)} | {fmt(r.p50_ms)} | {fmt(r.p75_ms)} | "
                       f"{fmt(r.p95_ms)} | {fmt(r.p99_ms)} | {fmt(r.qps, 0)} | {r.pg_access_path} |")
        out += ["", "### Concurrent search (unfiltered, 30 s per level)", "",
                "| Engine | Case | Clients | QPS | Avg | p95 | p99 |", "|---|---|---|---|---|---|---|"]
        c = conc[conc["size"] == s]
        for _, r in c.sort_values(["case", "engine", "concurrency"]).iterrows():
            out.append(f"| {r.engine} | {r.case} | {r.concurrency} | {fmt(r.qps, 0)} | {fmt(r.avg_ms)} | "
                       f"{fmt(r.p95_ms)} | {fmt(r.p99_ms)} |")
        out.append("")
    out += ["## Charts", ""] + [f"![{p.stem}](charts/{p.name})" for p in sorted(CHARTS.glob("*.png"))]
    (RES / "summary.md").write_text("\n".join(out) + "\n")


def html(build, query, conc):
    """Same content as summary.md as one HTML page (tables + charts) for a browser."""
    def table(df, cols, names, nd):
        df = df[cols].rename(columns=dict(zip(cols, names)))
        return df.to_html(index=False, na_rep="–", border=0, classes="t",
                          float_format=lambda v: f"{v:,.{nd}f}")

    parts = [f"<h2>Growth with dataset size</h2><p>Log-log slope from 10K to {list(SIZES)[-1].upper()}: ≈1 linear, &lt;1 sub-linear, "
             "&gt;1 super-linear (needs at least two sizes ≥ 10K).</p>"]
    rows = []
    for e in ENGINES:
        for c in CASES:
            b = build[(build.engine == e) & (build.case == c)]
            q = query[(query.engine == e) & (query.case == c) & (query.query_set == "unfiltered")]
            if not b.empty:
                rows.append({"engine": e, "case": c, "upload": growth_exponent(b, "upload_s"),
                             "HNSW build": growth_exponent(b, "index_build_s"),
                             "avg latency": growth_exponent(q, "avg_ms"), "p99 latency": growth_exponent(q, "p99_ms")})
    if rows:
        g = pd.DataFrame(rows)
        parts.append(table(g, list(g.columns), list(g.columns), 2))
    for s in SIZES:
        b, q, c = build[build["size"] == s], query[query["size"] == s], conc[conc["size"] == s]
        if b.empty:
            continue
        parts.append(f"<h2>{s} — {SIZES[s]:,} vectors</h2><h3>Load, disk and memory</h3>")
        parts.append(table(b.sort_values(["case", "engine"]),
                           ["engine", "case", "queries", "runs", "reused_table", "upload_s", "payload_index_s",
                            "index_build_s", "settle_s", "load_s",
                            "disk_payload_index_mb", "disk_vector_index_mb", "disk_quantized_mb", "disk_total_mb",
                            "mem_upload_peak_mb", "mem_index_build_peak_mb", "mem_query_unfiltered_peak_mb"],
                           ["engine", "case", "queries", "runs", "reused table", "upload s", "payload idx s",
                            "HNSW build s", "settle s", "total load s",
                            "payload idx MB", "HNSW idx MB", "quantized MB", "disk total MB",
                            "mem peak upload MB", "mem peak build MB", "mem peak query MB"], 2))
        parts.append("<h3>Serial search (k = 100)</h3>")
        parts.append(table(q.sort_values(["case", "query_set", "engine"]),
                           ["engine", "case", "query_set", "recall_at_10", "recall_at_100", *LAT, "qps", "pg_access_path"],
                           ["engine", "case", "query set", "recall@10", "recall@100", "avg ms", "p50 ms", "p75 ms",
                            "p95 ms", "p99 ms", "QPS", "pg plan"], 3))
        parts.append("<h3>Concurrent search (unfiltered, 30 s per level)</h3>")
        parts.append(table(c.sort_values(["case", "engine", "concurrency"]),
                           ["engine", "case", "concurrency", "qps", "avg_ms", "p95_ms", "p99_ms"],
                           ["engine", "case", "clients", "QPS", "avg ms", "p95 ms", "p99 ms"], 2))
    parts.append("<h2>Charts</h2>" + "".join(f'<figure><img src="charts/{p.name}" alt="{p.stem}"></figure>'
                                             for p in sorted(CHARTS.glob("*.png"))))
    done = ", ".join(f"{e} {s}" for s in SIZES for e in ENGINES
                     if not build[(build.engine == e) & (build["size"] == s)].empty)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Qdrant vs pgvector results</title>
<style>
:root {{ --bg:#fcfcfb; --fg:#0b0b0b; --muted:#52514e; --line:#e4e3df; --head:#f3f2ef; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#1a1a19; --fg:#f0efec; --muted:#c3c2b7; --line:#3a3936; --head:#242422; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.5 -apple-system, system-ui, sans-serif; margin:0 auto; padding:24px 16px; max-width:1400px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:18px; margin:32px 0 8px; border-top:1px solid var(--line); padding-top:16px; }}
h3 {{ font-size:15px; margin:20px 0 6px; color:var(--muted); }} p {{ color:var(--muted); margin:4px 0 12px; }}
.wrap {{ overflow-x:auto; }} table.t {{ border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:12.5px; }}
table.t th, table.t td {{ padding:4px 10px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }}
table.t th {{ background:var(--head); position:sticky; top:0; }} table.t td:nth-child(-n+3), table.t th:nth-child(-n+3) {{ text-align:left; }}
figure {{ margin:16px 0; }} img {{ max-width:100%; border:1px solid var(--line); border-radius:6px; background:#fcfcfb; }}
</style></head><body>
<h1>Qdrant vs pgvector — benchmark results</h1>
<p>DBpedia-OpenAI (1536-d, cosine). HNSW m=16, ef_construct=200, ef_search=128, k=100; quantized cases oversample 3× and rescore.
Both DBs 4 GB / 4 CPUs. One build per case; each query set ran 4 times, first dropped, rest averaged.</p>
<p><strong>Finished so far:</strong> {done}.</p>
{"".join(f'<div class="wrap">{x}</div>' if x.startswith("<table") else x for x in parts)}
</body></html>"""
    (RES / "summary.html").write_text(page)


def main():
    build, query, conc = tables(load())
    build.to_csv(RES / "summary_build.csv", index=False)
    query.to_csv(RES / "summary_query.csv", index=False)
    conc.to_csv(RES / "summary_conc.csv", index=False)
    charts(build, query, conc)
    markdown(build, query, conc)
    html(build, query, conc)
    print(f"{len(build)} build rows, {len(query)} query rows -> {RES / 'summary.md'}")


if __name__ == "__main__":
    main()
