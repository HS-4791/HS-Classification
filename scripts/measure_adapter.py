"""A linear adapter over frozen embeddings: can the schedule be searched directly?

The architecture this tests. The schedule and its notes are the law; the
rulings are evidence about how it is applied. The system as shipped inverted
that - it retrieves from 18,253 ruling descriptions and uses the schedule only
for provision text and validity - because precedent scores 59.00% top-1 at six
digits against 14.50% for flat dense search of the schedule. Two things weaken
that evidence:

* the 200 test cases **are** CBP rulings, so retrieving from rulings is scored
  on home turf and the schedule path gets no such advantage;
* the schedule path has never been trained on anything. Measured separately:
  the gold heading's own cosine is 0.636 against the winner's 0.690 - a median
  gap of **0.042** with a median of **7** headings ahead of it - and the
  headings that beat it are *fabrics beating garments*. The model understands
  the words. It does not know that the HS separates a material from an article
  made of that material.

That is a missing axis, not a missing vocabulary, and there are 18,253
labelled examples of the axis. So: use the rulings to learn the mapping and
the schedule to produce the answer, which is the role the rulings were
designed for.

Fine-tuning the encoder needs gradients and torch does not load here (see
CLAUDE.md). This is the cheap version that does not: one 384x384 matrix W
fitted by ridge regression so that ``normalise(q @ W)`` lands near the vector
of the provision the ruling was actually classified under. It is a stage-2
change and nothing in stage 3 moves.

**What is searched, and two corrections a cold read forced.**

*First*, searching only the standalone six-digit nodes looks right and is not.
The tree holds 961 headings, **2,093** six-digit subheadings, 6,858 tariff
lines and 19,949 statistical suffixes, while **5,756** distinct six-digit
subheadings exist across all of them: a six-digit code often has no row of its
own, because the table goes straight from ``6102.30`` to ``6102.30.05``.
Restricted to standalone nodes, only 125 of the 200 test answers were
reachable and the other 75 were unwinnable for every arm. So this searches
every node at six digits or deeper and truncates the winner to six, which is
what the precedent measurement does with ten-digit ruling codes.

*Second*, **chapters 98 and 99 must be excluded, and leaving them in inflated
the first result by a third.** CLAUDE.md: they are US special provisions that
re-describe goods classified elsewhere, "exempt from the structural rules and
counted separately - explicitly, never by silently skipping them". Silently
*including* them breaks the same rule. They are 3,615 of the nodes, **no test
gold lives in them**, and the unadapted baseline put **44 of its 200** top-1
predictions into chapter 99 alone. Excluding them for both arms moves the
baseline and not the adapter, so the honest delta is **+13 cases, not +19**.
Learning to avoid a decoy that should never have been a candidate is not worth
an adapter; it is worth a filter.

**The check, stated before the result exists.** Against the same search with
no adapter, measured here rather than quoted:

* top-1 at six digits must improve, and the improvement must survive a
  **paired** test on the same cases rather than a difference of two rates;
* the depth-50 pool must improve too. If only top-1 moves, the adapter
  reordered a fixed pool rather than changing what is retrieved;
* a W fitted on **shuffled** targets must not reproduce the gain, or the gain
  is an artefact of projecting queries into the node subspace;
* the leakage-free 160 is the column that counts. 40 test descriptions appear
  verbatim in train and 36 of those rulings are in the rows W is fitted on, so
  the all-200 column is contaminated by construction here.

**There is no tie-break noise floor in this measurement and the published one
does not apply.** The 6-cases-on-200 figure comes from sampling legal BM25
tie-breaks in ``measure_precedent.py``; a cold read found **zero** ties here,
at rank 1 or on the depth-50 cut, so that variance source does not exist. The
variance that does exist is reported instead: exact McNemar on the paired
outcomes, a bootstrap interval on the delta, and the spread across dev-split
seeds.

Usage: ``python -u scripts/measure_adapter.py``. Costs nothing; a few minutes.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hsclass.config import get_settings  # noqa: E402
from hsclass.data.atlas import load_split  # noqa: E402
from hsclass.pipeline.traversal import candidates_at_every_level  # noqa: E402
from hsclass.retrieval.embedder import get_embedder  # noqa: E402
from hsclass.retrieval.index import StaleIndex, VectorIndex  # noqa: E402
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "data" / "raw" / "atlas"

#: US special provisions. Excluded from the candidate space explicitly, and
#: counted below, because CLAUDE.md forbids both silently skipping them and -
#: as a cold read established here - silently including them.
SPECIAL_CHAPTERS = ("98", "99")

#: Ridge penalties tried. Chosen on a dev slice of train, never on test.
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)

DEV_SIZE = 2000
SEED = 20261205

#: Further dev splits, to report how much the penalty choice moves the answer.
STABILITY_SEEDS = (20261205, 1, 2, 3, 4)

DEPTH = 50

#: Deepest first. Measured as a **wash**, not as an advantage: refitting with
#: a six-digit-first target changes 14,503 of the 17,925 targets and moves the
#: leakage-free top-1 by one case in the other direction (41 against 40). The
#: earlier claim here - that the deepest row "is the row whose text actually
#: describes the goods" - asserted a reason the measurement does not support.
WIDTHS = (10, 8, 6)

CHUNK = 256


def say(line: str) -> None:
    sys.stdout.buffer.write((line + "\n").encode("utf-8", "replace"))
    sys.stdout.flush()


def digits(code: str) -> str:
    return "".join(c for c in code if c.isdigit())


def fit_ridge(queries: np.ndarray, targets: np.ndarray, penalty: float) -> np.ndarray:
    """W minimising ||QW - P||^2 + penalty*||W||^2, in closed form.

    384 dimensions, so the normal equations are a 384x384 solve rather than
    anything iterative. float64 throughout: the Gram matrix of 16k unit
    vectors accumulates enough error in float32 to change the chosen penalty.
    """
    q = np.asarray(queries, dtype=np.float64)
    p = np.asarray(targets, dtype=np.float64)
    gram = q.T @ q + penalty * np.eye(q.shape[1])
    return np.linalg.solve(gram, q.T @ p)


def normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def predict(queries: np.ndarray, nodes: np.ndarray, six: np.ndarray) -> np.ndarray:
    """The winning node's six-digit code, per query."""
    out = np.empty(queries.shape[0], dtype=six.dtype)
    for start in range(0, queries.shape[0], CHUNK):
        sims = queries[start : start + CHUNK] @ nodes.T
        out[start : start + CHUNK] = six[np.argmax(sims, axis=1)]
    return out


def in_pool(queries: np.ndarray, nodes: np.ndarray, six: np.ndarray,
            gold: np.ndarray) -> np.ndarray:
    """Whether the gold subheading is among the depth-50 nearest nodes."""
    hits = np.zeros(queries.shape[0], dtype=bool)
    for start in range(0, queries.shape[0], CHUNK):
        sims = queries[start : start + CHUNK] @ nodes.T
        near = np.argpartition(-sims, kth=DEPTH - 1, axis=1)[:, :DEPTH]
        for offset in range(sims.shape[0]):
            row = start + offset
            hits[row] = np.any(six[near[offset]] == gold[row])
    return hits


def mcnemar(gains: int, losses: int) -> float:
    """Exact two-sided McNemar, for a paired win/lose count."""
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) * 0.5**n
    return min(1.0, 2 * tail)


def bootstrap(before: np.ndarray, after: np.ndarray, draws: int = 10000,
              seed: int = 7) -> tuple[float, int, int, float]:
    """Mean, 95% interval and P(delta<=0) for the paired per-case delta."""
    delta = after.astype(np.int8) - before.astype(np.int8)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(delta), size=(draws, len(delta)))
    totals = delta[picks].sum(axis=1)
    return (
        float(totals.mean()),
        int(np.percentile(totals, 2.5)),
        int(np.percentile(totals, 97.5)),
        float(np.mean(totals <= 0)),
    )


def main() -> int:
    settings = get_settings()
    revision = settings.require_revision()
    embedder = get_embedder(settings.embedding_backend, settings.embedding_model)

    say(f"revision {revision}, embedder {settings.embedding_model}")
    say("loading the schedule ...")
    tree = build_from_export(load_export(settings.processed_dir / "pdf-rows.json"), revision)
    try:
        index = VectorIndex.load(
            settings.processed_dir / "index-levels",
            expecting=candidates_at_every_level(tree),
        )
    except StaleIndex as stale:
        say(f"the cached schedule index is stale: {stale}")
        return 1

    all_codes = [digits(c.code) for c in index.candidates]
    deep = [i for i, c in enumerate(all_codes) if len(c) >= 6]
    special = [i for i in deep if all_codes[i][:2] in SPECIAL_CHAPTERS]
    rows = [i for i in deep if all_codes[i][:2] not in SPECIAL_CHAPTERS]
    nodes = normalise(np.asarray(index.vectors, dtype=np.float32)[rows])
    node_codes = [all_codes[i] for i in rows]
    node_six = np.array([c[:6] for c in node_codes])
    by_code = {code: position for position, code in enumerate(node_codes)}
    say(f"  {len(index.candidates)} nodes; {len(deep)} at six digits or deeper")
    say(f"  excluding {len(special)} nodes in chapters {'/'.join(SPECIAL_CHAPTERS)} "
        f"(US special provisions; no test gold lives in them)")
    say(f"  searching {len(nodes)} nodes over {len(set(node_six))} distinct subheadings")

    cache = settings.processed_dir / "precedent-vectors.npy"
    if not cache.exists():
        say(f"no cached ruling vectors at {cache}; run measure_precedent.py --dense first")
        return 1
    train, _ = load_split(ATLAS / "train.jsonl")
    train_vectors = np.load(cache)
    if len(train_vectors) != len(train):
        say(f"cached vectors are {len(train_vectors)} for {len(train)} rulings; rebuild them")
        return 1

    def target_for(code: str) -> int | None:
        for width in WIDTHS:
            position = by_code.get(code[:width])
            if position is not None:
                return position
        return None

    pairs: list[tuple[int, int]] = []
    for row, example in enumerate(train):
        position = target_for(digits(example.code))
        if position is not None:
            pairs.append((row, position))
    dropped = len(train) - len(pairs)
    say(f"  {len(pairs)} training pairs, {dropped} dropped "
        f"({dropped / len(train):.1%} cite a code this revision has at no width, "
        f"chapters 98/99 included)")

    def split(seed: int) -> tuple[list, list]:
        order = np.random.default_rng(seed).permutation(len(pairs))
        return [pairs[i] for i in order[DEV_SIZE:]], [pairs[i] for i in order[:DEV_SIZE]]

    fit_rows, dev_rows = split(SEED)
    say(f"  fitting on {len(fit_rows)}, choosing the penalty on {len(dev_rows)}")

    fit_q = train_vectors[[r for r, _ in fit_rows]]
    fit_p = nodes[[n for _, n in fit_rows]]
    dev_q = train_vectors[[r for r, _ in dev_rows]]
    dev_gold = np.array([node_six[n] for _, n in dev_rows])

    say("\nchoosing the ridge penalty on the dev slice (never on test):")
    best_penalty, best_hits, best_w = None, -1, None
    for penalty in LAMBDAS:
        started = time.perf_counter()
        w = fit_ridge(fit_q, fit_p, penalty)
        hits = int(np.sum(predict(normalise(dev_q @ w), nodes, node_six) == dev_gold))
        say(f"  lambda {penalty:>7}  dev top1@6 {hits:>5}/{len(dev_rows)} "
            f"({hits / len(dev_rows):>6.2%})   {time.perf_counter() - started:.0f}s")
        if hits > best_hits:
            best_penalty, best_hits, best_w = penalty, hits, w
    assert best_w is not None and best_penalty is not None
    penalty_chosen: float = best_penalty
    say(f"  chosen: lambda {penalty_chosen}")

    # ---------------------------------------------------------------- test
    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code)[:6] for e in test])

    searchable = set(node_six)
    reachable_all = int(np.sum([g in searchable for g in gold]))
    reachable_clean = int(np.sum([gold[i] in searchable for i in clean]))
    say(f"\nreachable golds: {reachable_all}/{len(test)} overall, "
        f"{reachable_clean}/{len(clean)} on the leakage-free slice")
    say("  (a gold whose subheading is absent from this revision cannot be "
        "scored right by any arm; the clean denominator is not a ceiling)")

    say(f"embedding {len(test)} test descriptions ...")
    plain = normalise(np.asarray(embedder.encode([e.description for e in test]),
                                 dtype=np.float32))
    adapted = normalise(plain @ best_w)

    outcomes = {}
    for label, queries in (("baseline", plain), ("adapter", adapted)):
        picked = predict(queries, nodes, node_six)
        outcomes[label] = {
            "top1": picked == gold,
            "pool": in_pool(queries, nodes, node_six, gold),
            "picked": picked,
        }

    def report_metric(metric: str) -> dict:
        b, a = outcomes["baseline"][metric], outcomes["adapter"][metric]
        out = {}
        for slice_name, rows_ in (("all", np.arange(len(test))), ("clean", clean)):
            before, after = b[rows_], a[rows_]
            gains = int(np.sum(~before & after))
            losses = int(np.sum(before & ~after))
            mean, low, high, p_none = bootstrap(before, after)
            out[slice_name] = {
                "n": len(rows_),
                "baseline": int(before.sum()),
                "adapter": int(after.sum()),
                "delta": int(after.sum() - before.sum()),
                "gains": gains,
                "losses": losses,
                "mcnemar_p": mcnemar(gains, losses),
                "bootstrap_mean": mean,
                "bootstrap_95": [low, high],
                "p_delta_not_positive": p_none,
            }
        return out

    results = {"top1@6": report_metric("top1"), f"pool@{DEPTH}": report_metric("pool")}

    say("\n" + "=" * 70)
    say(f"FLAT DENSE SEARCH OVER {len(nodes)} SCHEDULE NODES, SCORED AT SIX DIGITS")
    say("=" * 70)
    for metric, table in results.items():
        say(f"\n  {metric}")
        for slice_name in ("all", "clean"):
            r = table[slice_name]
            say(f"    {slice_name:<6} n={r['n']:<4} baseline {r['baseline']:>4} "
                f"({r['baseline'] / r['n']:>6.2%})   adapter {r['adapter']:>4} "
                f"({r['adapter'] / r['n']:>6.2%})   delta {r['delta']:>+4}")
            say(f"    {'':<6} paired: +{r['gains']} / -{r['losses']}, "
                f"McNemar p = {r['mcnemar_p']:.2g}, "
                f"bootstrap 95% [{r['bootstrap_95'][0]}, {r['bootstrap_95'][1]}]")

    # ------------------------------------------------- controls and limits
    say("\ncontrol: W refitted on shuffled targets ...")
    shuffled = np.random.default_rng(SEED).permutation(len(fit_rows))
    w_shuffled = fit_ridge(fit_q, fit_p[shuffled], penalty_chosen)
    shuffled_hits = int(np.sum(
        predict(normalise(plain[clean] @ w_shuffled), nodes, node_six) == gold[clean]
    ))
    say(f"  shuffled-target W, leakage-free top1@6: {shuffled_hits}/{len(clean)} "
        f"(real adapter {int(outcomes['adapter']['top1'][clean].sum())}, "
        f"baseline {int(outcomes['baseline']['top1'][clean].sum())})")

    say("\nstability: the same lambda over other dev splits ...")
    spread = []
    for seed in STABILITY_SEEDS:
        rows_, _ = split(seed)
        w = fit_ridge(train_vectors[[r for r, _ in rows_]],
                      nodes[[n for _, n in rows_]], penalty_chosen)
        hits = int(np.sum(
            predict(normalise(plain[clean] @ w), nodes, node_six) == gold[clean]
        ))
        spread.append(hits)
        say(f"  seed {seed:>9}: leakage-free top1@6 {hits}/{len(clean)}")

    # Does the gain reach codes the rulings never covered? This is the whole
    # architectural claim - the schedule covers every good, the rulings cover
    # 18,253 - so it is measured rather than asserted.
    covered: dict[str, int] = {}
    for _, position in fit_rows:
        subheading = str(node_six[position])
        covered[subheading] = covered.get(subheading, 0) + 1
    bands = {"absent": (0, 0), "seen 1-4": (1, 4), "seen 5+": (5, 10**9)}
    say(f"\ngeneralisation: the fit ever targets {len(covered)} of "
        f"{len(searchable)} searchable subheadings "
        f"({len(covered) / len(searchable):.1%})")
    coverage = {}
    for name, (low, high) in bands.items():
        rows_ = [i for i in clean if low <= covered.get(str(gold[i]), 0) <= high]
        hits = int(outcomes["adapter"]["top1"][rows_].sum()) if rows_ else 0
        base = int(outcomes["baseline"]["top1"][rows_].sum()) if rows_ else 0
        coverage[name] = {"n": len(rows_), "baseline": base, "adapter": hits}
        say(f"  gold {name:<9} n={len(rows_):>3}   baseline {base:>3}   adapter {hits:>3}")

    diversity = {
        label: int(len(set(outcomes[label]["picked"].tolist())))
        for label in ("baseline", "adapter")
    }
    say(f"\ndistinct six-digit predictions: baseline {diversity['baseline']}, "
        f"adapter {diversity['adapter']}  (a sharper prior is part of the gain)")

    report = {
        "revision": revision,
        "embedding_model": settings.embedding_model,
        "what": "linear adapter over frozen embeddings, flat search of the schedule",
        "special_chapters_excluded": list(SPECIAL_CHAPTERS),
        "nodes_excluded_as_special": len(special),
        "nodes_searched": len(nodes),
        "distinct_subheadings": len(searchable),
        "training_pairs": len(pairs),
        "dropped_pairs": dropped,
        "dev_size": len(dev_rows),
        "seed": SEED,
        "lambdas_tried": list(LAMBDAS),
        "lambda_chosen": penalty_chosen,
        "dev_top1_at_6": best_hits / len(dev_rows),
        "n": len(test),
        "leakage_free_n": len(clean),
        "reachable_golds": {"all": reachable_all, "clean": reachable_clean},
        "depth": DEPTH,
        "results": results,
        "shuffled_target_control_clean_top1": shuffled_hits,
        "dev_seed_spread_clean_top1": spread,
        "subheadings_covered_by_fit": len(covered),
        "generalisation_by_coverage": coverage,
        "distinct_predictions": diversity,
        "comparable_published_arm": {
            "report": "ablation-1-vector-only-test-200.json",
            "what": "flat dense search, no adapter",
            "top1@6": 0.145,
            "note": "ablation-4's 0.150 is hierarchical traversal with BM25/dense "
                    "fusion - a different method that agrees with this baseline on "
                    "only 62 of 200 predictions, so it is not a cross-check. No "
                    "published schedule arm has a leakage-free figure, so the clean "
                    "column here has no comparator.",
        },
        "precedent_for_scale": {"fused_top1@6_clean": 0.5312, "bm25_top1@6_clean": 0.4625},
    }
    out = ROOT / "reports" / "adapter-test-200.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
