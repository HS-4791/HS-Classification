"""Is a legal descent viable now, or does it still lock in errors?

``ablation-2`` measured hierarchical traversal at 13.5% top-1 against flat
search's 14.5%, and top-5 at 21.0% against 28.0%. Traversal lost, and that
has stood as a published negative result since.

It was measured on the base encoder, and there is a specific reason to think
it is stale. The base model's failure was diagnosed precisely: the gold
heading scores 0.636 against the winner's 0.690, a median gap of 0.042, with
a median of seven rivals ahead of it - and the rivals are *fabrics and
polymers beating garments*. Those rivals sit in other chapters. Flat search
puts chapter 39 polymers in direct competition with chapter 61 garments; a
descent that has committed to chapter 61 never sees them.

So flat search's dominant error is exactly the one descent removes, and
descent's dominant error - one wrong turn at the top kills everything below -
is exactly the one the fine-tune attacked, since the material-against-article
axis is what chapter choice depends on. Whether the trade now favours descent
is an empirical question nothing in this project has measured: **no report
here has ever scored accuracy at two or four digits.**

**The check, stated before running it.** On the leakage-free 160:

* flat top-1 truncated to 2, 4 and 6 digits - is the best node at least in
  the right chapter, the right heading;
* heading-level search - the best among 4-digit nodes only, which is literally
  descent's first step, since ``LEVELS = (4, 6, 8, 10)`` and the walk picks a
  heading from all of them at once with no chapter step;
* oracle restriction - given the right chapter, and given the right heading,
  top-1 at six digits inside it. That is the ceiling descent could reach if
  its earlier steps were perfect.

**The decision rule, fixed before the numbers.** Expected descent accuracy is
about *P(chapter right) x P(six digits right | restricted to that chapter)*.
If that exceeds flat search's measured 38.12%, the traversal ablation is
worth re-running on this encoder. If it does not, the recoverable accuracy is
in reranking the flat top-50 instead, and this script says so.

That product is an approximation and is reported as one. A real descent picks
a chapter by its own criterion rather than by containing the best node, and
the two steps are not independent - a query the model places confidently in
the right chapter is likelier to be resolved correctly inside it, which makes
the product a *conservative* estimate rather than an upper bound.

Node vectors are cached, because encoding 25,285 texts takes about 16 minutes
and every follow-up question about this model would otherwise pay it again.

Usage::

    python -u scripts/measure_descent.py path/to/bge-hs-finetuned-onnx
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
    DEV_SIZE,
    SEED,
    SPECIAL_CHAPTERS,
    WIDTHS,
    digits,
    fit_ridge,
    normalise,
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
OUT = ROOT / "reports" / "descent-viability-test-200.json"

#: What descent has to beat, measured in reports/finetune-test-200.json on the
#: same slice and the same candidate space.
FLAT_TOP1_CLEAN = 61 / 160

ARMS = ("baseline", "adapter", "finetuned")


def cached_vectors(embedder, texts: list[str], cache: Path) -> np.ndarray:
    """Encode once per model, then reuse.

    Keyed by the cache path, which the caller derives from the model's name.
    The row count is checked rather than assumed, because a stale cache from a
    different candidate space would silently misalign every code.
    """
    if cache.exists():
        vectors = np.load(cache)
        if len(vectors) == len(texts):
            say(f"  reusing {cache.name} ({len(vectors)} vectors)")
            return vectors
        say(f"  {cache.name} holds {len(vectors)} vectors for {len(texts)} texts; "
            "re-encoding")
    started = time.perf_counter()
    vectors = np.asarray(embedder.encode(texts), dtype=np.float32)
    elapsed = time.perf_counter() - started
    say(f"  encoded {len(texts)} texts in {elapsed:.0f}s "
        f"({len(texts) / max(elapsed, 1e-9):.0f}/s)")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vectors)
    return vectors


def best_in(queries: np.ndarray, space: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Index (into ``rows``) of the best-scoring row for each query."""
    return np.asarray(np.argmax(queries @ space[rows].T, axis=1))


def main() -> int:
    parser = argparse.ArgumentParser(description="is descent viable on this encoder?")
    parser.add_argument("model", help="directory with model.onnx and tokenizer.json")
    parser.add_argument("--model-file", default="model.onnx")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--note", default="")
    arguments = parser.parse_args()
    destination = Path(arguments.out)

    settings = get_settings()
    revision = settings.require_revision()
    baseline_embedder = get_embedder(settings.embedding_backend, settings.embedding_model)
    finetuned = OnnxEmbedder(arguments.model, model_file=arguments.model_file)
    say(f"revision {revision}; fine-tuned {finetuned.name}")

    tree = build_from_export(load_export(settings.processed_dir / "pdf-rows.json"), revision)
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
    deep = np.where(ordinary & np.array([len(c) >= 6 for c in codes]))[0]
    headings = np.where(ordinary & np.array([len(c) == 4 for c in codes]))[0]
    say(f"  {len(index.candidates)} candidates: {len(deep)} at six digits or "
        f"deeper, {len(headings)} headings, chapters "
        f"{'/'.join(SPECIAL_CHAPTERS)} excluded from both")

    say("\nnode vectors ...")
    base_space = normalise(np.asarray(index.vectors, dtype=np.float32))
    tuned_space = normalise(cached_vectors(
        finetuned, texts,
        settings.processed_dir / f"node-vectors-{finetuned.name.replace(':', '-')}.npy",
    ))

    # ---------------------------------------------------------- the adapter
    published = json.loads(ADAPTER_REPORT.read_text(encoding="utf-8"))
    penalty = float(published["lambda_chosen"])
    train, _ = load_split(ATLAS / "train.jsonl")
    train_vectors = np.load(settings.processed_dir / "precedent-vectors.npy")
    by_code = {code: position for position, code in enumerate(codes)}

    def target_for(code: str) -> int | None:
        for width in WIDTHS:
            position = by_code.get(code[:width])
            if position is not None and ordinary[position] and len(codes[position]) >= 6:
                return position
        return None

    pairs = [(row, position) for row, example in enumerate(train)
             if (position := target_for(digits(example.code))) is not None]
    order = np.random.default_rng(SEED).permutation(len(pairs))
    fit_rows = [pairs[i] for i in order[DEV_SIZE:]]
    weights = fit_ridge(
        train_vectors[[r for r, _ in fit_rows]],
        base_space[[n for _, n in fit_rows]],
        penalty,
    )
    say(f"  adapter refitted on {len(fit_rows)} pairs at lambda {penalty}")

    # ---------------------------------------------------------------- queries
    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code) for e in test])
    say(f"\n{len(test)} test cases, {len(clean)} leakage-free")

    base_queries = normalise(
        np.asarray(baseline_embedder.encode([e.description for e in test]),
                   dtype=np.float32)
    )
    tuned_queries = normalise(
        np.asarray(finetuned.encode([e.description for e in test]), dtype=np.float32)
    )
    arms = {
        "baseline": (base_queries, base_space),
        "adapter": (normalise(base_queries @ weights), base_space),
        "finetuned": (tuned_queries, tuned_space),
    }

    node_code = np.array(codes)
    # Prefixes of the deep nodes, computed once. Masking on these is the
    # difference between a vectorised comparison and 30 million Python string
    # comparisons across the arms.
    deep_code = node_code[deep]
    deep_prefix = {
        width: np.array([c[:width] for c in deep_code]) for width in (2, 4, 6)
    }
    results: dict[str, dict] = {}

    for arm in ARMS:
        queries, space = arms[arm]
        row = {}

        # 1. flat search over the deep nodes, winner truncated.
        picked = node_code[deep[best_in(queries, space, deep)]]
        for width in (2, 4, 6):
            hit = np.array([p[:width] == g[:width]
                            for p, g in zip(picked, gold, strict=True)])
            row[f"flat_top1@{width}"] = {
                "all": int(hit.sum()), "clean": int(hit[clean].sum())
            }

        # 2. descent's first step as implemented: headings only.
        chosen = node_code[headings[best_in(queries, space, headings)]]
        hit = np.array([c[:4] == g[:4] for c, g in zip(chosen, gold, strict=True)])
        row["heading_search_top1@4"] = {
            "all": int(hit.sum()), "clean": int(hit[clean].sum())
        }

        # 3. oracle restrictions: the ceiling each descent step could reach.
        for label, width in (("oracle_chapter_top1@6", 2), ("oracle_heading_top1@6", 4)):
            hits = np.zeros(len(test), dtype=bool)
            reachable = np.zeros(len(test), dtype=bool)
            for position in range(len(test)):
                inside = deep[deep_prefix[width] == gold[position][:width]]
                if len(inside) == 0:
                    # No node in this revision carries the gold's chapter or
                    # heading, so no descent could reach it. Counted, not
                    # silently dropped: it bounds every arm equally.
                    continue
                reachable[position] = True
                winner = inside[int(np.argmax(queries[position] @ space[inside].T))]
                hits[position] = node_code[winner][:6] == gold[position][:6]
            row[label] = {
                "all": int(hits.sum()), "clean": int(hits[clean].sum()),
                "reachable_clean": int(reachable[clean].sum()),
            }
        results[arm] = row

    # ------------------------------------------------------------- reporting
    n = len(clean)
    say("\n" + "=" * 74)
    say(f"LEAKAGE-FREE {n}: WHERE THE DESCENT WOULD BREAK")
    say("=" * 74)
    labels = [
        ("flat_top1@2", "flat top-1, right chapter"),
        ("flat_top1@4", "flat top-1, right heading"),
        ("flat_top1@6", "flat top-1, right subheading"),
        ("heading_search_top1@4", "heading-level search, right heading"),
        ("oracle_chapter_top1@6", "given the chapter, right subheading"),
        ("oracle_heading_top1@6", "given the heading, right subheading"),
    ]
    say(f"  {'':40}" + "".join(f"{a:>11}" for a in ARMS))
    for key, label in labels:
        say(f"  {label:<40}" + "".join(
            f"{results[a][key]['clean']:>7} {results[a][key]['clean'] / n:>3.0%}"
            for a in ARMS
        ))

    say("\n" + "=" * 74)
    say("THE DECISION RULE, APPLIED")
    say("=" * 74)
    verdicts = {}
    for arm in ARMS:
        chapter = results[arm]["flat_top1@2"]["clean"] / n
        inside = results[arm]["oracle_chapter_top1@6"]["clean"] / n
        estimate = chapter * inside
        verdicts[arm] = {
            "chapter_accuracy": chapter,
            "given_chapter_top1@6": inside,
            "estimated_descent_top1@6": estimate,
        }
        say(f"  {arm:<11} chapter {chapter:>5.1%}  x  given-chapter "
            f"{inside:>5.1%}  =  {estimate:>5.1%}")
    flat = results["finetuned"]["flat_top1@6"]["clean"] / n
    estimate = verdicts["finetuned"]["estimated_descent_top1@6"]
    say(f"\n  fine-tuned flat search measured at {flat:.1%} "
        f"({results['finetuned']['flat_top1@6']['clean']}/{n})")
    if estimate > flat:
        say(f"  estimated descent {estimate:.1%} EXCEEDS it -> the traversal "
            "ablation is worth re-running on this encoder.")
    else:
        say(f"  estimated descent {estimate:.1%} does NOT exceed it -> the "
            "recoverable accuracy is in reranking")
        say("  the flat top-50, not in walking the tree.")
    say("\n  The product is conservative, not an upper bound: the two steps are")
    say("  not independent, and a query placed confidently in the right chapter")
    say("  is likelier to resolve correctly inside it.")

    report = {
        "revision": revision,
        "what": "where a legal descent would break, by level, on the fine-tuned "
                "encoder and its two comparators",
        "finetuned_model": finetuned.name,
        "finetuned_model_dir": Path(arguments.model).resolve().name,
        "note": arguments.note,
        "n": len(test),
        "leakage_free_n": n,
        "nodes_deep": len(deep),
        "nodes_headings": len(headings),
        "special_chapters_excluded": list(SPECIAL_CHAPTERS),
        "flat_top1@6_to_beat": FLAT_TOP1_CLEAN,
        "results": results,
        "decision_rule": {
            "formula": "P(chapter right) * P(six right | restricted to chapter)",
            "caveat": "conservative: the steps are not independent",
            "per_arm": verdicts,
            "verdict": "re-run traversal" if estimate > flat else "rerank the flat top-50",
        },
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
