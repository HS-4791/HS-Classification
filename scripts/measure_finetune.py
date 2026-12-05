"""Does fine-tuning the encoder beat a linear adapter, and does it generalise?

The architectural question behind this is the schedule's. The HTS describes
every good that exists; the rulings describe 18,253 that were argued about. If
the schedule is searched well enough, retrieval should reach goods precedent
has never seen - and precedent's coverage ceiling is the reason to care.

Two attempts at searching it well, both measured here:

* a 384x384 ridge adapter over the frozen base vectors, which took flat
  schedule search from 27 to 43 of the leakage-free 160 (``measure_adapter``);
* fine-tuning the encoder itself on the same pairs, trained on Colab because
  torch does not load here, and brought back as ONNX.

The adapter already answered the architectural question negatively: its whole
gain landed on subheadings the rulings cover (0 of 8 absent, 42 of 130 seen
five or more times), which a linear map of frozen vectors cannot avoid, since
it can only recombine axes the encoder already had. Fine-tuning changes the
encoder, so it has a mechanism for learning an axis the base model lacks - the
material-against-article distinction the HS is built on. Whether it used that
mechanism or merely sharpened the same prior is what the coverage breakdown
below decides.

**The check, stated before running it.** Correct means the top-1 node's first
six digits equal the gold's, over the same candidate space as the adapter run:
nodes at six digits or deeper, chapters 98 and 99 excluded. Reported on all
200 test cases and on the leakage-free slice separately.

Two of the numbers printed are not results. They are regression guards:

    leakage-free top1@6     baseline   27/160      published
                            adapter    43/160      published

Both are recomputed here rather than quoted. If either moves, the harness has
drifted from the one that produced the published figures and nothing else in
the run is interpretable - so the run says so loudly and records it.

The statistics are *imported* from ``measure_adapter`` rather than copied,
because a reimplemented McNemar that differs subtly would make the comparison
meaningless while still printing a plausible p-value.

Usage::

    python -u scripts/measure_finetune.py path/to/bge-hs-finetuned-onnx

The directory needs ``model.onnx`` and ``tokenizer.json``; where the export
wrote weights to a sibling ``model.onnx.data``, that file has to be beside it.
Expect a few minutes - 25,285 node texts through a 33M-parameter encoder on
CPU is the bulk of it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "src"))

from measure_adapter import (  # noqa: E402
    DEPTH,
    DEV_SIZE,
    SEED,
    SPECIAL_CHAPTERS,
    WIDTHS,
    bootstrap,
    digits,
    fit_ridge,
    in_pool,
    mcnemar,
    normalise,
    predict,
    say,
)

from hsclass.config import get_settings  # noqa: E402
from hsclass.data.atlas import load_split  # noqa: E402
from hsclass.pipeline.traversal import candidates_at_every_level  # noqa: E402
from hsclass.retrieval.embedder import OnnxEmbedder, get_embedder  # noqa: E402
from hsclass.retrieval.index import StaleIndex, VectorIndex  # noqa: E402
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402

ROOT = SCRIPTS.parent
ATLAS = ROOT / "data" / "raw" / "atlas"
ADAPTER_REPORT = ROOT / "reports" / "adapter-test-200.json"
OUT = ROOT / "reports" / "finetune-test-200.json"

#: The published leakage-free top-1 counts these arms have to reproduce.
GUARDS = {"baseline": 27, "adapter": 43}

ARMS = ("baseline", "adapter", "finetuned")

#: Which pairs get a significance test. Against the baseline for the headline,
#: and against the adapter because that is the arm the fine-tune has to beat -
#: a fine-tune that only matches a one-second least-squares fit has not earned
#: the round trip.
COMPARISONS = (("baseline", "finetuned"), ("adapter", "finetuned"))


def compare(before: np.ndarray, after: np.ndarray) -> dict:
    gains = int(np.sum(~before & after))
    losses = int(np.sum(before & ~after))
    mean, low, high, p_none = bootstrap(before, after)
    return {
        "n": len(before),
        "before": int(before.sum()),
        "after": int(after.sum()),
        "delta": int(after.sum() - before.sum()),
        "gains": gains,
        "losses": losses,
        "mcnemar_p": mcnemar(gains, losses),
        "bootstrap_mean": mean,
        "bootstrap_95": [low, high],
        "p_delta_not_positive": p_none,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="directory with model.onnx and tokenizer.json")
    parser.add_argument(
        "--model-file", default="model.onnx",
        help="the weights file inside that directory. Pointing this at "
             "fastembed's own cached model_optimized.onnx makes the fine-tuned "
             "arm a copy of the baseline, which is how this harness is "
             "self-tested: the delta must then be exactly zero.",
    )
    parser.add_argument(
        "--out", default=str(OUT),
        help="where to write the report. The self-test writes elsewhere, so a "
             "run whose third arm is the base model cannot be mistaken for a "
             "fine-tune result.",
    )
    parser.add_argument(
        "--note", default="",
        help="recorded verbatim in the report. Use it to say what a run was "
             "for, so a self-test is never read as a result.",
    )
    arguments = parser.parse_args()
    destination = Path(arguments.out)

    settings = get_settings()
    revision = settings.require_revision()
    baseline_embedder = get_embedder(settings.embedding_backend, settings.embedding_model)

    say(f"revision {revision}")
    say(f"  baseline embedder  {baseline_embedder.name}")
    finetuned = OnnxEmbedder(arguments.model, model_file=arguments.model_file)
    say(f"  fine-tuned         {finetuned.name}  dim={finetuned.dimensions}")
    if finetuned.dimensions != baseline_embedder.dimensions:
        say(f"the two embedders disagree on dimensions "
            f"({finetuned.dimensions} against {baseline_embedder.dimensions})")
        return 1

    if not ADAPTER_REPORT.exists():
        say(f"no {ADAPTER_REPORT.relative_to(ROOT)}; run measure_adapter.py first, "
            "since the adapter's chosen penalty is read from it rather than "
            "re-tuned here")
        return 1
    published = json.loads(ADAPTER_REPORT.read_text(encoding="utf-8"))
    penalty = float(published["lambda_chosen"])
    say(f"  adapter penalty    lambda {penalty} (from the published report, not re-tuned)")

    # ------------------------------------------------- the candidate space
    say("\nloading the schedule ...")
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
    node_codes = [all_codes[i] for i in rows]
    node_six = np.array([c[:6] for c in node_codes])
    node_text = [index.candidates[i].text for i in rows]
    by_code = {code: position for position, code in enumerate(node_codes)}
    searchable = set(node_six)
    say(f"  {len(rows)} nodes over {len(searchable)} distinct subheadings "
        f"({len(special)} chapter {'/'.join(SPECIAL_CHAPTERS)} nodes excluded)")
    if len(rows) != published["nodes_searched"]:
        say(f"  WARNING: the adapter run searched {published['nodes_searched']} "
            f"nodes, this one {len(rows)}. The comparison is not sound.")

    #: Baseline node vectors come from the cached index, which is what the
    #: adapter run used - so the baseline arm here is the published one rather
    #: than a re-encoding of it.
    base_nodes = normalise(np.asarray(index.vectors, dtype=np.float32)[rows])

    say(f"\nembedding {len(node_text)} node texts with the fine-tuned encoder ...")
    started = time.perf_counter()
    tuned_nodes = normalise(np.asarray(finetuned.encode(node_text), dtype=np.float32))
    say(f"  {time.perf_counter() - started:.0f}s "
        f"({len(node_text) / max(time.perf_counter() - started, 1e-9):.0f} texts/s)")

    # ------------------------------------------------------- the adapter
    cache = settings.processed_dir / "precedent-vectors.npy"
    if not cache.exists():
        say(f"no cached ruling vectors at {cache}")
        return 1
    train, _ = load_split(ATLAS / "train.jsonl")
    train_vectors = np.load(cache)
    if len(train_vectors) != len(train):
        say(f"cached vectors are {len(train_vectors)} for {len(train)} rulings")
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
    order = np.random.default_rng(SEED).permutation(len(pairs))
    fit_rows = [pairs[i] for i in order[DEV_SIZE:]]
    say(f"\n{len(pairs)} pairs, fitting the adapter on {len(fit_rows)} "
        f"(the same split the fine-tune trained on, seed {SEED})")
    if len(pairs) != published["training_pairs"]:
        say(f"  WARNING: the adapter run had {published['training_pairs']} pairs.")

    weights = fit_ridge(
        train_vectors[[r for r, _ in fit_rows]],
        base_nodes[[n for _, n in fit_rows]],
        penalty,
    )

    # ------------------------------------------------------------- scoring
    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code)[:6] for e in test])
    descriptions = [e.description for e in test]
    reachable = {
        "all": int(np.sum([g in searchable for g in gold])),
        "clean": int(np.sum([gold[i] in searchable for i in clean])),
    }
    say(f"\n{len(test)} test cases, {len(clean)} leakage-free; reachable golds "
        f"{reachable['all']}/{len(test)} and {reachable['clean']}/{len(clean)}")

    say("embedding the test descriptions ...")
    base_queries = normalise(
        np.asarray(baseline_embedder.encode(descriptions), dtype=np.float32)
    )
    queries = {
        "baseline": (base_queries, base_nodes),
        "adapter": (normalise(base_queries @ weights), base_nodes),
        "finetuned": (
            normalise(np.asarray(finetuned.encode(descriptions), dtype=np.float32)),
            tuned_nodes,
        ),
    }

    outcomes = {}
    for arm in ARMS:
        vectors, space = queries[arm]
        picked = predict(vectors, space, node_six)
        outcomes[arm] = {
            "top1": picked == gold,
            "pool": in_pool(vectors, space, node_six, gold),
            "picked": picked,
        }

    # ------------------------------------------------- the regression guards
    say("\n" + "=" * 72)
    say("REGRESSION GUARDS - these are published, not results")
    say("=" * 72)
    drifted = {}
    for arm, expected in GUARDS.items():
        got = int(outcomes[arm]["top1"][clean].sum())
        ok = got == expected
        drifted[arm] = None if ok else got
        say(f"  {arm:<9} leakage-free top1@6 {got:>3}/{len(clean)}   "
            f"published {expected:>3}   {'ok' if ok else 'DRIFTED'}")
    if any(v is not None for v in drifted.values()):
        say("\n  The harness no longer reproduces the published arms. Everything")
        say("  below is recorded but should not be compared to anything.")

    # ------------------------------------------------------------- results
    say("\n" + "=" * 72)
    say(f"FLAT DENSE SEARCH OVER {len(rows)} SCHEDULE NODES, SCORED AT SIX DIGITS")
    say("=" * 72)
    results: dict[str, dict] = {}
    for metric in ("top1", "pool"):
        label = "top1@6" if metric == "top1" else f"pool@{DEPTH}"
        say(f"\n  {label}")
        say(f"    {'':<10}{'all 200':>18}{'leakage-free ' + str(len(clean)):>22}")
        for arm in ARMS:
            hits = outcomes[arm][metric]
            a, c = int(hits.sum()), int(hits[clean].sum())
            say(f"    {arm:<10}{a:>8} ({a / len(test):>6.2%}){c:>12} "
                f"({c / len(clean):>6.2%})")
        results[label] = {
            "arms": {
                arm: {
                    "all": int(outcomes[arm][metric].sum()),
                    "clean": int(outcomes[arm][metric][clean].sum()),
                }
                for arm in ARMS
            },
            "comparisons": {},
        }
        for before_arm, after_arm in COMPARISONS:
            before = outcomes[before_arm][metric]
            after = outcomes[after_arm][metric]
            pair = {
                slice_name: compare(before[where], after[where])
                for slice_name, where in
                (("all", np.arange(len(test))), ("clean", clean))
            }
            results[label]["comparisons"][f"{before_arm}->{after_arm}"] = pair
            r = pair["clean"]
            say(f"      {before_arm} -> {after_arm}, leakage-free: "
                f"{r['delta']:+d}  (+{r['gains']}/-{r['losses']}, "
                f"McNemar p = {r['mcnemar_p']:.2g}, "
                f"bootstrap 95% [{r['bootstrap_95'][0]}, {r['bootstrap_95'][1]}])")

    # --------------------------------------------- the generalisation row
    covered: dict[str, int] = {}
    for _, position in fit_rows:
        subheading = str(node_six[position])
        covered[subheading] = covered.get(subheading, 0) + 1
    bands = {"absent": (0, 0), "seen 1-4": (1, 4), "seen 5+": (5, 10**9)}
    say("\n" + "=" * 72)
    say("GENERALISATION - the row this run exists to produce")
    say("=" * 72)
    say(f"  the training pairs ever target {len(covered)} of {len(searchable)} "
        f"searchable subheadings ({len(covered) / len(searchable):.1%})")
    say(f"\n  {'gold subheading':<17}{'n':>5}" + "".join(f"{a:>12}" for a in ARMS))
    coverage = {}
    for name, (low, high) in bands.items():
        where = [i for i in clean if low <= covered.get(str(gold[i]), 0) <= high]
        hits = {
            arm: int(outcomes[arm]["top1"][where].sum()) if where else 0
            for arm in ARMS
        }
        coverage[name] = {"n": len(where), **hits}
        say(f"  {name:<17}{len(where):>5}" + "".join(f"{hits[a]:>12}" for a in ARMS))
    say("\n  'absent' is the architectural question: a subheading no ruling in")
    say("  the fit ever pointed at. Precedent retrieval cannot reach those at")
    say("  all, so a schedule-first path only earns the name if it can.")

    diversity = {
        arm: int(len(set(outcomes[arm]["picked"].tolist()))) for arm in ARMS
    }
    say("\n  distinct six-digit predictions over the 200: "
        + ", ".join(f"{arm} {diversity[arm]}" for arm in ARMS))

    report = {
        "revision": revision,
        "what": "fine-tuned encoder against a linear adapter and the base model, "
                "flat dense search of the schedule, six-digit scoring",
        "finetuned_model": finetuned.name,
        # The folder name and weights file, not the absolute path: this report
        # is committed, and an absolute path would publish a home directory.
        "finetuned_model_dir": Path(arguments.model).resolve().name,
        "finetuned_weights_file": arguments.model_file,
        "note": arguments.note,
        "baseline_embedder": baseline_embedder.name,
        "adapter_lambda": penalty,
        "special_chapters_excluded": list(SPECIAL_CHAPTERS),
        "nodes_searched": len(rows),
        "distinct_subheadings": len(searchable),
        "training_pairs": len(pairs),
        "fit_rows": len(fit_rows),
        "seed": SEED,
        "n": len(test),
        "leakage_free_n": len(clean),
        "reachable_golds": reachable,
        "depth": DEPTH,
        "regression_guards": {
            "published": GUARDS,
            "reproduced": {a: GUARDS[a] if drifted[a] is None else drifted[a]
                           for a in GUARDS},
            "drifted": [a for a, v in drifted.items() if v is not None],
        },
        "results": results,
        "subheadings_covered_by_fit": len(covered),
        "generalisation_by_coverage": coverage,
        "distinct_predictions": diversity,
        "colab_dev_result": "see finetune-dev-result.json in the model directory; "
                            "that is the 2,000-case dev slice, this is the "
                            "200-case test split",
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
