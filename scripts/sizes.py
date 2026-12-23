"""Dataset sizes: '10k', '500K', '1m', '250000' -> (name, n).

The source set has 975,000 vectors, so '1m' means all of them. Sizes must be a
multiple of 100, so that every filter `label < p` matches exactly p% of rows.
"""
import re

TOTAL = 975_000
DEFAULT = ("1k", "10k", "100k", "500k")


def parse(token):
    """'10K' -> ('10k', 10000); '1m' -> ('1m', 975000); 'dbpedia_openai_100k' works too."""
    t = re.sub(r"^dbpedia_openai_", "", str(token).strip().lower())
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([km]?)", t)
    if not m:
        raise ValueError(f"bad size {token!r}: use e.g. 1k, 10k, 100k, 500k, 1m")
    n = int(float(m[1]) * {"": 1, "k": 1_000, "m": 1_000_000}[m[2]])
    if n == 1_000_000:
        n = TOTAL  # "1M" = the whole dataset
    if not 100 <= n <= TOTAL or n % 100:
        raise ValueError(f"size {token!r} = {n}: must be a multiple of 100 between 100 and {TOTAL:,}")
    return name(n), n


def name(n):
    if n == TOTAL:
        return "1m"
    if n % 1_000_000 == 0:
        return f"{n // 1_000_000}m"
    return f"{n // 1000}k" if n % 1000 == 0 else str(n)


def dataset_dir(n):
    return f"dbpedia_openai_{name(n)}"
