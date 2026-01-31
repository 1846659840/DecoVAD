import math
import multiprocessing as mp

try:
    import pyfpgrowth
except Exception:  # pragma: no cover
    pyfpgrowth = None


def mcp_fp(transactions, min_support=0.02, min_confidence=0.7, num_workers=None):
    if pyfpgrowth is None:
        raise ImportError("pyfpgrowth is required for MCP-FP.")

    n = len(transactions)
    if n == 0:
        return []
    min_support_count = max(1, int(math.ceil(min_support * n)))

    workers = num_workers or max(1, mp.cpu_count() - 1)
    shards = _split(transactions, workers)
    with mp.Pool(processes=workers) as pool:
        local_patterns = pool.map(
            _mine_local, [(s, min_support_count) for s in shards]
        )

    merged = {}
    for patterns in local_patterns:
        for itemset, count in patterns.items():
            merged[itemset] = merged.get(itemset, 0) + count

    frequent = {k: v for k, v in merged.items() if v >= min_support_count}
    rules = pyfpgrowth.generate_association_rules(frequent, min_confidence)
    return _format_rules(rules)


def _mine_local(args):
    transactions, min_support_count = args
    patterns = pyfpgrowth.find_frequent_patterns(transactions, min_support_count)
    return patterns


def _split(transactions, workers):
    if workers <= 1:
        return [transactions]
    size = math.ceil(len(transactions) / workers)
    return [transactions[i : i + size] for i in range(0, len(transactions), size)]


def _format_rules(rules):
    out = []
    for antecedent, (consequent, _conf) in rules.items():
        left = " ".join(f"[{a}]" for a in antecedent)
        right = " ".join(f"[{c}]" for c in consequent)
        out.append(f"{left} -> {right}")
    return out
