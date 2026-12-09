"""Does the retrieved pool know the heading better than its best single node?

``descent-viability-test-200.json`` priced the repairs on the leakage-free
160: a perfect chapter router buys 9 cases, a perfect heading router buys 38
(61 -> 99). And ``finetune-test-200.json`` says the gold six-digit code is
inside the fine-tuned encoder's top 50 for 125 of 160 while only 61 win the
top slot. The failure is picking, not finding.

Nothing in the pipeline uses the fact that the *pool* has an opinion. The
answer is the single highest-scoring node, so a heading represented by twelve
plausible lines loses to a heading represented by one slightly better line.
Reading the pool as evidence about the heading is a count, not a model.

**Why this is not the designs already closed.**

* It is not the cross-encoder reranker, closed twice on two unrelated pools:
  it buys top-5 and never top-1, and it needs a model.
* It is not hierarchical descent, which ``measure_descent`` estimated at
  35.5% against flat search's 38.1%. Nothing is re-searched here; the same 50
  candidates are reordered.
* It is not precedent voting on the heading, which scored 45% against
  precedent's own 53% - but it is the same *shape* of mechanism, and the
  docstring said otherwise before a cold read corrected it. The difference is
  narrower than "not that design": the votes come from the schedule's own
  pool rather than from rulings, and there is no second search inside the
  chosen heading and therefore no fallback when no node carries it. The
  voting arithmetic is the same.

**The prior, stated accurately.** Rank-weighted fusion is the nearest thing
to a mechanism that has worked here, and it is a weaker prior than it first
looks. Fusing BM25 with dense rankings of the rulings took precedent top-1
from 74 to 85 of 160, +6.9 points. The 15% -> 52% jump often quoted beside it
was the *corpus switch* from schedule to rulings, not the fusion. And shipped
fusion combines two rankings of the **same** items, while this sums rank
weights as votes across **groups**.

**The check, stated before running it.** On the leakage-free 160, over the
same deep-node space that produced the published 61/160:

1. **What the pool contains** - the gold six-digit code, and the gold
   heading, among the top 50. These bound every possible reranking of this
   pool, so they are reported before any reranking result.
2. **Heading accuracy after consensus**, against the published flat 93/160,
   paired per case. Heading selection is the thing this design claims to fix,
   so it gets its own significance test and not only a column.
3. **Six-digit accuracy after consensus**, against the published flat 61/160,
   paired per case.
4. **Two ceilings, which are different numbers.** Any reranking of this pool
   is capped by the gold code being in it at all. Any *heading-first*
   reranking is capped lower: restrict the pool to the gold heading's members
   and take the best. Both are reported, because conflating them is how a
   design gets abandoned for the wrong reason.

**The decision rule, fixed before the numbers.** The headline is RRF
weighting at ``RRF_K = 10``, fixed in advance. Consensus wins only if
six-digit top-1 exceeds 61 *and* exact McNemar on the paired flat-against-
consensus counts gives p < 0.05. The alternative weightings and the sweep
over ``RRF_K`` are reported as sensitivity and robustness, never promoted to
the headline: picking the best of them on the test slice is selection on
test, and this project has retracted three differences for less.

If the headline loses, the pool's heading mass is not evidence that
reordering can reach, and the heading has to be attacked by the Section and
Chapter notes instead - which is what GRI 1 says decides it anyway.

Three numbers in the run are guards, not results: flat top-1 must reproduce
61/160 at six digits and 93/160 at four, and the whole-heading oracle this
design is compared against must still read 99/160. All three live in
``descent-viability-test-200.json`` for this encoder and this space; the
oracle is read from that file rather than quoted, because a figure printed
from a literal goes stale without tripping anything.

Usage::

    python -u scripts/measure_consensus.py path/to/bge-hs-finetuned-onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "src"))

from measure_adapter import (  # noqa: E402
    DEPTH,
    SPECIAL_CHAPTERS,
    bootstrap,
    digits,
    mcnemar,
    normalise,
    say,
)
from measure_descent import cached_vectors  # noqa: E402

from hsclass.config import get_settings  # noqa: E402
from hsclass.data.atlas import load_split  # noqa: E402
from hsclass.pipeline.traversal import candidates_at_every_level  # noqa: E402
from hsclass.retrieval.embedder import OnnxEmbedder  # noqa: E402
from hsclass.retrieval.index import StaleIndex, VectorIndex  # noqa: E402
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402

ROOT = SCRIPTS.parent
ATLAS = ROOT / "data" / "raw" / "atlas"
DESCENT_REPORT = ROOT / "reports" / "descent-viability-test-200.json"
OUT = ROOT / "reports" / "consensus-rerank-test-200.json"

#: Published for this encoder and this candidate space in
#: reports/descent-viability-test-200.json. Guards, not results.
GUARDS = {"top1@6": 61, "top1@4": 93}

#: Fixed in advance so the headline is not chosen after seeing the
#: weightings. It is the constant ``measure_combination.py`` used for its
#: heading vote, over 0-based ranks - **not** the shipped fusion's, which is
#: ``RRF_K = 60`` over 1-based average ranks in ``retrieval/lexical.py``. The
#: original comment here claimed it was the shipped constant. It is not, and
#: the sweep covers 60 so the shipped value is on the record too.
RRF_K = 10
HEADLINE = "rrf"

#: Reported as sensitivity only.
WEIGHTINGS = ("rrf", "count", "score")

#: Robustness, not candidates. 60 is the shipped fusion's constant; at this
#: pool depth 0-based and 1-based ranks differ by 1/60 against 1/61 and do
#: not separate.
K_SWEEP = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 60.0)


def rrf_weights(scores: np.ndarray, k: float = RRF_K) -> np.ndarray:
    """Rank-decayed vote weight. ``scores`` arrives score-descending."""
    return 1.0 / (k + np.arange(len(scores), dtype=np.float64))


def pool_weights(kind: str, scores: np.ndarray) -> np.ndarray:
    if kind == "rrf":
        return rrf_weights(scores)
    if kind == "count":
        return np.ones(len(scores), dtype=np.float64)
    if kind == "score":
        # No clip. An earlier version clipped at zero on the theory that a
        # negative cosine would vote against its own heading; measured, 0 of
        # the 200x50 pool scores are negative (min 0.465), because the
        # top-50 cut removes every negative one. The guard was inert and the
        # comment asserted a condition that does not occur.
        return scores.astype(np.float64)
    raise ValueError(f"unknown weighting {kind!r}")


def consensus_pick(headings: np.ndarray, weights: np.ndarray) -> int:
    """Pool position of the best member of the heaviest heading.

    Ties on mass fall to the earlier pool position, which is the better
    score, so this degrades to flat search rather than to an arbitrary pick.
    """
    mass: dict[str, float] = {}
    for heading, weight in zip(headings, weights, strict=True):
        mass[heading] = mass.get(heading, 0.0) + float(weight)
    return max(range(len(headings)), key=lambda i: (mass[headings[i]], -i))


def heaviest_mass(headings: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    mass: dict[str, float] = {}
    for heading, weight in zip(headings, weights, strict=True):
        mass[heading] = mass.get(heading, 0.0) + float(weight)
    return mass


def counts(hits: np.ndarray, clean: np.ndarray) -> dict[str, int]:
    return {"all": int(hits.sum()), "clean": int(hits[clean].sum())}


class Paired(TypedDict):
    """One paired comparison, as both a printable row and a report payload."""

    delta: int
    gains: int
    losses: int
    mcnemar_p: float
    bootstrap_mean: float
    bootstrap_95: list[int]
    p_no_better: float


def paired(before: np.ndarray, after: np.ndarray) -> Paired:
    """Gains, losses, exact McNemar and a bootstrap interval, on one slice."""
    gains = int((after & ~before).sum())
    losses = int((~after & before).sum())
    mean, low, high, worse = bootstrap(before, after)
    return {
        "delta": int(after.sum() - before.sum()),
        "gains": gains,
        "losses": losses,
        "mcnemar_p": mcnemar(gains, losses),
        "bootstrap_mean": mean,
        "bootstrap_95": [low, high],
        "p_no_better": worse,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="does the retrieved pool know the heading?"
    )
    parser.add_argument("model", help="directory with model.onnx and tokenizer.json")
    parser.add_argument("--model-file", default="model.onnx")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--note", default="")
    arguments = parser.parse_args()
    destination = Path(arguments.out)

    settings = get_settings()
    revision = settings.require_revision()
    encoder = OnnxEmbedder(arguments.model, model_file=arguments.model_file)
    say(f"revision {revision}; {encoder.name}")

    # The oracle this design is measured against, read rather than quoted.
    descent = json.loads(DESCENT_REPORT.read_text(encoding="utf-8"))
    oracle_heading = int(
        descent["results"]["finetuned"]["oracle_heading_top1@6"]["clean"]
    )

    tree = build_from_export(
        load_export(settings.processed_dir / "pdf-rows.json"), revision
    )
    try:
        index = VectorIndex.load(
            settings.processed_dir / "index-levels",
            expecting=candidates_at_every_level(tree),
        )
    except StaleIndex as stale:
        say(f"the cached schedule index is stale: {stale}")
        return 1

    codes = [digits(c.code) for c in index.candidates]
    texts = [c.text for c in index.candidates]
    ordinary = np.array([c[:2] not in SPECIAL_CHAPTERS for c in codes])
    deep_enough = np.array([len(c) >= 6 for c in codes])
    deep = np.where(ordinary & deep_enough)[0]
    excluded = int((~ordinary & deep_enough).sum())
    say(f"  {len(deep)} candidates at six digits or deeper; "
        f"{excluded} removed as chapters {'/'.join(SPECIAL_CHAPTERS)}")

    say("\nnode vectors ...")
    space = normalise(cached_vectors(
        encoder, texts,
        settings.processed_dir / f"node-vectors-{encoder.name.replace(':', '-')}.npy",
    ))
    node_code = np.array(codes)
    deep_six = np.array([c[:6] for c in node_code[deep]])
    deep_head = np.array([c[:4] for c in node_code[deep]])

    train, _ = load_split(ATLAS / "train.jsonl")
    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code) for e in test])
    gold_six = np.array([g[:6] for g in gold])
    gold_head = np.array([g[:4] for g in gold])
    special_golds = int(sum(g[:2] in SPECIAL_CHAPTERS for g in gold))
    say(f"\n{len(test)} test cases, {len(clean)} leakage-free; "
        f"{special_golds} golds in the excluded chapters")

    queries = normalise(
        np.asarray(encoder.encode([e.description for e in test]), dtype=np.float32)
    )
    sims = queries @ space[deep].T
    # Stable, so an exact score tie resolves by node order on every machine
    # rather than by whatever the sort happened to do. Measured: 0 of 200
    # rows have a tie at rank 1 or at the depth cut, so this is a precaution
    # with nothing to act on.
    pools = np.argsort(-sims, axis=1, kind="stable")[:, :DEPTH]
    pool_six = deep_six[pools]
    pool_head = deep_head[pools]
    pool_scores = np.take_along_axis(sims, pools, axis=1)

    total = len(test)
    flat_hit6 = pool_six[:, 0] == gold_six
    flat_hit4 = pool_head[:, 0] == gold_head

    def evaluate(weigher: Callable[[np.ndarray], np.ndarray]) -> dict[str, np.ndarray]:
        """Per-case consensus pick under one weighting."""
        position = np.array([
            consensus_pick(pool_head[row], weigher(pool_scores[row]))
            for row in range(total)
        ])
        rows = np.arange(total)
        return {
            "position": position,
            "hit6": pool_six[rows, position] == gold_six,
            "hit4": pool_head[rows, position] == gold_head,
        }

    # ------------------------------------------------- what the pool contains
    six_in_pool = (pool_six == gold_six[:, None]).any(axis=1)
    head_in_pool = (pool_head == gold_head[:, None]).any(axis=1)
    # Heading-first ceiling: best member of the gold heading that reached the
    # pool. Scores are non-increasing along the pool, so "first member of the
    # gold heading" is also the best-scoring one.
    ceiling = np.zeros(total, dtype=bool)
    for row in range(total):
        inside = np.where(pool_head[row] == gold_head[row])[0]
        if len(inside):
            ceiling[row] = pool_six[row, inside[0]] == gold_six[row]

    arms = {kind: evaluate(lambda s, k=kind: pool_weights(k, s))
            for kind in WEIGHTINGS}

    n = len(clean)
    results: dict[str, dict] = {
        "pool": {
            "gold_six_in_pool": counts(six_in_pool, clean),
            "gold_heading_in_pool": counts(head_in_pool, clean),
            "best_gold_heading_member": counts(ceiling, clean),
        },
        "flat": {"top1@6": counts(flat_hit6, clean), "top1@4": counts(flat_hit4, clean)},
        "consensus": {},
        "k_sweep": {},
    }

    say("\n" + "=" * 72)
    say("REGRESSION GUARDS - published, not results")
    say("=" * 72)
    stale = False
    for key, published in GUARDS.items():
        got = results["flat"][key]["clean"]
        ok = got == published
        stale = stale or not ok
        say(f"  flat {key:<8} leakage-free {got:>4}/{n}   "
            f"published {published:>4}   {'ok' if ok else 'MOVED'}")
    oracle_ok = oracle_heading == 99
    stale = stale or not oracle_ok
    say(f"  whole-heading oracle       {oracle_heading:>4}/{n}   "
        f"published   99   {'ok' if oracle_ok else 'MOVED'}")
    if stale:
        say("\n  a guard moved: this run is not comparable with the published")
        say("  numbers, so no verdict is drawn.")

    say("\n" + "=" * 72)
    say(f"WHAT THE TOP {DEPTH} CONTAINS - two different ceilings")
    say("=" * 72)
    for key, label in (
        ("gold_six_in_pool", "gold code in the pool: caps ANY reranking"),
        ("gold_heading_in_pool", "gold heading in the pool"),
        ("best_gold_heading_member", "caps any HEADING-FIRST reranking"),
    ):
        value = results["pool"][key]["clean"]
        say(f"  {label:<48}{value:>5}/{n}  {value / n:>4.0%}")

    say("\n" + "=" * 72)
    say("CONSENSUS RERANKING OF THE SAME POOL")
    say("=" * 72)
    say(f"  {'weighting':<13}{'heading@4':>18}{'top1@6':>18}{'McNemar@6':>11}")
    say(f"  {'flat (none)':<13}"
        f"{int(flat_hit4[clean].sum()):>8} {flat_hit4[clean].sum() / n:>4.0%}"
        f"{'':5}{int(flat_hit6[clean].sum()):>8} {flat_hit6[clean].sum() / n:>4.0%}"
        f"{'':5}{'-':>11}")
    for kind in WEIGHTINGS:
        arm = arms[kind]
        six = paired(flat_hit6[clean], arm["hit6"][clean])
        four = paired(flat_hit4[clean], arm["hit4"][clean])
        results["consensus"][kind] = {
            "top1@6": counts(arm["hit6"], clean),
            "top1@4": counts(arm["hit4"], clean),
            "vs_flat_clean@6": six,
            "vs_flat_clean@4": four,
        }
        marker = "  <- headline" if kind == HEADLINE else ""
        say(f"  {kind:<13}"
            f"{arm['hit4'][clean].sum():>8} {arm['hit4'][clean].sum() / n:>4.0%}"
            f"  (+{four['gains']}/-{four['losses']})"
            f"{arm['hit6'][clean].sum():>8} {arm['hit6'][clean].sum() / n:>4.0%}"
            f"  (+{six['gains']}/-{six['losses']})"
            f"{six['mcnemar_p']:>11.3g}{marker}")
    say("\n  heading selection is what this design claims to fix, so it is")
    say("  tested too: " + ", ".join(
        f"{k} p={results['consensus'][k]['vs_flat_clean@4']['mcnemar_p']:.3g}"
        for k in WEIGHTINGS
    ))

    # ``score`` and ``count`` are near-duplicates, not independent probes:
    # the pool's cosines are too tightly bunched for magnitude to reorder
    # much. Measured rather than asserted.
    agree = int((arms["score"]["position"] == arms["count"]["position"]).sum())
    spread = float(np.median(pool_scores[:, 0] / pool_scores[:, -1]))
    say(f"\n  'score' and 'count' pick the same node on {agree}/{total} cases "
        f"(median pool\n  score spread {spread:.3f}x), so these rows are two "
        "behaviours, not three:\n  rank-decayed and flat-count.")

    say("\n" + "=" * 72)
    say("ROBUSTNESS OVER RRF_K - reported, never promoted")
    say("=" * 72)
    say(f"  {'k':>6}{'top1@6':>12}{'vs flat':>10}{'McNemar':>11}")
    significant = []
    for k in K_SWEEP:
        arm = evaluate(lambda s, kk=k: rrf_weights(s, kk))
        stats = paired(flat_hit6[clean], arm["hit6"][clean])
        got = int(arm["hit6"][clean].sum())
        results["k_sweep"][str(k)] = {"top1@6_clean": got, "vs_flat_clean@6": stats}
        if got > GUARDS["top1@6"] and stats["mcnemar_p"] < 0.05:
            significant.append(k)
        say(f"  {k:>6}{got:>8}/{n}{stats['delta']:>+10}"
            f"{stats['mcnemar_p']:>11.3g}"
            f"{'  <- headline' if k == RRF_K else ''}")
    say(f"\n  significant wins over flat {GUARDS['top1@6']}/{n}: "
        f"{significant if significant else 'none at any k'}")

    say("\n" + "=" * 72)
    say("WHY IT LOSES - the mechanism, measured")
    say("=" * 72)
    block = np.array([
        max(heaviest_mass(pool_head[row], np.ones(DEPTH)).values())
        for row in range(total)
    ])
    outvoted = np.zeros(total, dtype=bool)
    for row in range(total):
        if not head_in_pool[row]:
            continue
        mass = heaviest_mass(pool_head[row], rrf_weights(pool_scores[row]))
        outvoted[row] = mass[gold_head[row]] < max(mass.values())
    results["mechanism"] = {
        "largest_heading_block_median": int(np.median(block)),
        "largest_heading_block_max": int(block.max()),
        "gold_heading_outvoted": counts(outvoted, clean),
        "score_count_agreement": agree,
        "pool_score_spread_median": spread,
    }
    say(f"  the largest four-digit block in a top-{DEPTH} pool holds a median of")
    say(f"  {int(np.median(block))} lines and up to {int(block.max())}.")
    say(f"  the gold heading is in the pool but outvoted in "
        f"{int(outvoted[clean].sum())}/{n} cases.")
    say("  mass in a dense pool tracks how many lines a heading happens to")
    say("  have, not whether the goods belong there.")

    say("\n" + "=" * 72)
    say("THE DECISION RULE, APPLIED")
    say("=" * 72)
    headline = results["consensus"][HEADLINE]
    got = headline["top1@6"]["clean"]
    p = float(headline["vs_flat_clean@6"]["mcnemar_p"])
    beat = got > GUARDS["top1@6"] and p < 0.05
    verdict = "ship it" if beat else "consensus reranking does not pay"
    if stale:
        verdict = "guard moved, no verdict"
        say("  a guard moved; no verdict.")
    else:
        say(f"  headline {HEADLINE} at k={RRF_K}: {got}/{n} against flat "
            f"{GUARDS['top1@6']}/{n}, McNemar p = {p:.3g}")
        if beat:
            say("  both conditions met -> reorder stage 2's ranking by heading")
            say("  consensus and re-run the ablations.")
        else:
            say("  the pool's heading mass is not evidence that reordering can")
            say("  reach. The heading has to be attacked by the Section and")
            say("  Chapter notes instead, which is what GRI 1 says decides it.")
        heading_first = results["pool"]["best_gold_heading_member"]["clean"]
        any_rerank = results["pool"]["gold_six_in_pool"]["clean"]
        say(f"\n  this closes HEADING-FIRST reranking of the pool, which is "
            f"capped at\n  {heading_first}/{n} anyway - below the "
            f"{oracle_heading}/{n} whole-heading oracle, because that oracle")
        say("  could search a whole heading rather than only the part of it that")
        say(f"  reached the pool. It does not close reranking: a chooser not\n"
            f"  organised around headings still has {any_rerank}/{n} in the pool.")

    report = {
        "revision": revision,
        "what": "does reordering the top-50 by heading consensus beat taking "
                "its best single node",
        "model": encoder.name,
        "model_dir": Path(arguments.model).resolve().name,
        "note": arguments.note,
        "n": total,
        "leakage_free_n": n,
        "nodes_deep": len(deep),
        "nodes_excluded_as_special": excluded,
        "special_chapters_excluded": list(SPECIAL_CHAPTERS),
        "test_golds_in_special_chapters": special_golds,
        "depth": DEPTH,
        "rrf_k": RRF_K,
        "rrf_k_provenance": "measure_combination.py's heading vote, 0-based "
                            "ranks; the shipped fusion uses 60 over 1-based",
        "headline_weighting": HEADLINE,
        "weightings_tried": list(WEIGHTINGS),
        "k_sweep_tried": list(K_SWEEP),
        "guards": {**GUARDS, "whole_heading_oracle": 99},
        "guards_held": not stale,
        "whole_heading_oracle": oracle_heading,
        "whole_heading_oracle_source": DESCENT_REPORT.name,
        "results": results,
        "decision_rule": {
            "rule": "headline top1@6 > flat 61 and exact McNemar p < 0.05",
            "selection_caveat": "the headline weighting and k were fixed "
                                "before the run; the other weightings and "
                                "the k sweep are sensitivity and robustness, "
                                "not candidates",
            "significant_k": significant,
            "verdict": verdict,
        },
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
