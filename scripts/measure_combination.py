"""Are the schedule and the rulings right about different cases?

The architecture argument says the schedule is the source of law and
precedent is evidence about it, so the schedule should answer and the
rulings should inform. The accuracy table has said the opposite all along -
precedent 53.12% on the leakage-free 160, the fine-tuned schedule 38.12% -
and that has been read as settling it.

It settles nothing unless the schedule is right about a *subset* of what
precedent is right about. Nobody has checked with this encoder.

**The check, stated before running it.**

1. **Complementarity at six digits.** Of the cases precedent gets wrong, how
   many does the fine-tuned schedule get right? That is the headroom a
   chooser between them could reach.

2. **Complementarity at four digits.** This matters more. ``measure_descent``
   priced the repairs: a perfect chapter router buys 9 cases, a perfect
   heading router buys 38 (61 -> 99 of 160). The heading is where the
   accuracy is, and the heading is GRI 1.

3. **Precedent voting on the heading, the schedule answering.** For each
   query the nearest rulings vote for a four-digit heading; the schedule then
   picks the six-digit answer *inside* that heading, using its own vectors.
   The schedule stays the source of the code and precedent is used for what
   it legally is - evidence about which heading the goods fall in. The
   oracle row in ``descent-viability-test-200.json`` bounds this design at
   99 of 160, so there is a ceiling to compare against as well as a floor.

**The decision rule, fixed before the numbers.** On "only the schedule is
right" at six digits: under 10 cases, the mix is noise and the schedule
path's value is its coverage ceiling rather than its accuracy. At 15 or
more, a two-stage system has real headroom and is worth building.

Two numbers in the run are guards, not results: precedent must reproduce
85/160 and the fine-tuned schedule 61/160, both published. If either moves,
the run is not comparable and says so.

Usage::

    python -u scripts/measure_combination.py path/to/bge-hs-finetuned-onnx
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
from hsclass.retrieval.embedder import OnnxEmbedder, get_embedder  # noqa: E402
from hsclass.retrieval.index import StaleIndex, VectorIndex  # noqa: E402
from hsclass.retrieval.precedent import Precedent, PrecedentIndex  # noqa: E402
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402

ROOT = SCRIPTS.parent
ATLAS = ROOT / "data" / "raw" / "atlas"
OUT = ROOT / "reports" / "combination-test-200.json"

#: Published, on the leakage-free 160. Guards, not results.
GUARDS = {"precedent": 85, "schedule": 61}

#: The ceiling for the voted-heading design, from descent-viability: given the
#: right heading, the fine-tuned encoder resolves 99 of 160 at six digits.
ORACLE_HEADING = 99

#: How many neighbouring rulings vote. One is "copy the nearest ruling's
#: heading"; the wider ones let a cluster outvote a single close-but-wrong
#: match.
VOTERS = (1, 3, 5, 10, 20)

#: Reciprocal-rank weighting, the same shape the project's fusion uses, so a
#: rank-2 ruling counts meaningfully less than rank 1 without vanishing.
RRF_K = 10


def main() -> int:
    parser = argparse.ArgumentParser(description="do the two paths fail differently?")
    parser.add_argument("model", help="directory with model.onnx and tokenizer.json")
    parser.add_argument("--model-file", default="model.onnx")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--note", default="")
    arguments = parser.parse_args()
    destination = Path(arguments.out)

    settings = get_settings()
    revision = settings.require_revision()
    base_embedder = get_embedder(settings.embedding_backend, settings.embedding_model)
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
    node_code = np.array(codes)
    deep_code = node_code[deep]
    deep_heading = np.array([c[:4] for c in deep_code])
    say(f"  {len(deep)} schedule nodes at six digits or deeper")

    tuned_space = normalise(cached_vectors(
        finetuned, texts,
        settings.processed_dir / f"node-vectors-{finetuned.name.replace(':', '-')}.npy",
    ))

    # ------------------------------------------------------- the two paths
    train, _ = load_split(ATLAS / "train.jsonl")
    precedent = PrecedentIndex(
        [Precedent(e.description, e.code) for e in train],
        vectors=np.load(settings.processed_dir / "precedent-vectors.npy"),
        # The BASE embedder on purpose: that is the configuration the
        # published 53.12% was measured with, and this arm is a guard.
        embedder=base_embedder,
    )
    say(f"  {len(train)} rulings indexed, fused={precedent.fused}")

    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code) for e in test])
    descriptions = [e.description for e in test]
    say(f"\n{len(test)} test cases, {len(clean)} leakage-free")

    tuned_queries = normalise(
        np.asarray(finetuned.encode(descriptions), dtype=np.float32)
    )
    schedule_pick = deep_code[
        np.asarray(np.argmax(tuned_queries @ tuned_space[deep].T, axis=1))
    ]

    say("searching precedent ...")
    started = time.perf_counter()
    precedent_pick, voted = [], {k: [] for k in VOTERS}
    for position, description in enumerate(descriptions):
        found = precedent.codes(description, digits=6)
        precedent_pick.append(found[0] if found else "")
        neighbours = precedent.neighbours(description)
        for width in VOTERS:
            tally: dict[str, float] = {}
            for rank, (row, _) in enumerate(neighbours[:width]):
                heading = digits(train[row].code)[:4]
                tally[heading] = tally.get(heading, 0.0) + 1.0 / (RRF_K + rank)
            voted[width].append(max(tally, key=lambda h: tally[h]) if tally else "")
        if (position + 1) % 50 == 0:
            say(f"  {position + 1}/{len(test)}")
    precedent_pick = np.array(precedent_pick)
    say(f"  {time.perf_counter() - started:.0f}s")

    def hits(picked: np.ndarray, width: int) -> np.ndarray:
        return np.array([p[:width] == g[:width]
                         for p, g in zip(picked, gold, strict=True)])

    # ------------------------------------------- 1 and 2: complementarity
    n = len(clean)
    results: dict[str, dict] = {}
    say("\n" + "=" * 72)
    say(f"COMPLEMENTARITY ON THE LEAKAGE-FREE {n}")
    say("=" * 72)
    for width in (6, 4):
        p, s = hits(precedent_pick, width)[clean], hits(schedule_pick, width)[clean]
        both = int(np.sum(p & s))
        only_p = int(np.sum(p & ~s))
        only_s = int(np.sum(~p & s))
        neither = int(np.sum(~p & ~s))
        results[f"complementarity@{width}"] = {
            "precedent": int(p.sum()), "schedule": int(s.sum()),
            "both": both, "only_precedent": only_p, "only_schedule": only_s,
            "neither": neither, "perfect_chooser": both + only_p + only_s,
        }
        say(f"\n  at {width} digits:   precedent {int(p.sum()):>3}/{n}   "
            f"schedule {int(s.sum()):>3}/{n}")
        say(f"    both right            {both:>3}")
        say(f"    only precedent right  {only_p:>3}")
        say(f"    only the schedule     {only_s:>3}   <- the headroom")
        say(f"    neither               {neither:>3}")
        say(f"    a perfect chooser     {both + only_p + only_s:>3}/{n} "
            f"({(both + only_p + only_s) / n:.1%})")

    # ------------------------------- 3: precedent votes, schedule answers
    say("\n" + "=" * 72)
    say("PRECEDENT VOTES ON THE HEADING, THE SCHEDULE ANSWERS INSIDE IT")
    say("=" * 72)
    say(f"  {'voters':>7}{'heading right':>16}{'top1@6':>12}{'fell back':>12}")
    vote_rows = {}
    for width in VOTERS:
        chosen = np.array(voted[width])
        heading_ok = hits(chosen, 4)
        answer, fell_back = [], 0
        for position in range(len(test)):
            inside = deep[deep_heading == chosen[position]]
            if len(inside) == 0:
                # No node carries that heading in this revision: fall back to
                # the unrestricted schedule answer rather than returning
                # nothing, and count it, because a silent fallback would make
                # this arm look like the flat one.
                fell_back += 1
                answer.append(schedule_pick[position])
                continue
            winner = inside[int(np.argmax(
                tuned_queries[position] @ tuned_space[inside].T
            ))]
            answer.append(node_code[winner])
        resolved = hits(np.array(answer), 6)
        vote_rows[width] = {
            "heading_right_clean": int(heading_ok[clean].sum()),
            "top1@6_clean": int(resolved[clean].sum()),
            "top1@6_all": int(resolved.sum()),
            "fell_back": fell_back,
        }
        say(f"  {width:>7}{int(heading_ok[clean].sum()):>9} "
            f"{heading_ok[clean].sum() / n:>5.0%}"
            f"{int(resolved[clean].sum()):>8} {resolved[clean].sum() / n:>4.0%}"
            f"{fell_back:>12}")
    results["precedent_voted_heading"] = vote_rows

    best_width = max(VOTERS, key=lambda w: vote_rows[w]["top1@6_clean"])
    best = vote_rows[best_width]["top1@6_clean"]
    say(f"\n  reference points on the same {n}:")
    say(f"    schedule alone                {GUARDS['schedule']:>3} "
        f"({GUARDS['schedule'] / n:.1%})")
    say(f"    precedent alone               {GUARDS['precedent']:>3} "
        f"({GUARDS['precedent'] / n:.1%})")
    say(f"    precedent-voted heading       {best:>3} ({best / n:.1%})  "
        f"at {best_width} voters")
    say(f"    given the RIGHT heading       {ORACLE_HEADING:>3} "
        f"({ORACLE_HEADING / n:.1%})   <- the ceiling for this design")

    schedule_clean = hits(schedule_pick, 6)[clean]
    precedent_clean = hits(precedent_pick, 6)[clean]

    # ----------------------------------------------------------- the guards
    say("\n" + "=" * 72)
    say("REGRESSION GUARDS - published, not results")
    say("=" * 72)
    reproduced = {
        "precedent": results["complementarity@6"]["precedent"],
        "schedule": results["complementarity@6"]["schedule"],
    }
    drifted = [a for a, value in reproduced.items() if value != GUARDS[a]]
    for arm, expected in GUARDS.items():
        got = reproduced[arm]
        say(f"  {arm:<10} leakage-free top1@6 {got:>3}/{n}   published "
            f"{expected:>3}   {'ok' if got == expected else 'DRIFTED'}")
    if drifted:
        say("\n  The harness no longer reproduces the published arms; everything")
        say("  above is recorded but should not be compared to anything.")

    # ------------------------------------------------------ the decision
    only_schedule = results["complementarity@6"]["only_schedule"]
    say("\n" + "=" * 72)
    say("THE DECISION RULE, APPLIED")
    say("=" * 72)
    if only_schedule >= 15:
        verdict = "build the two-stage system"
        say(f"  only the schedule is right in {only_schedule} cases (>= 15), so a")
        say("  two-stage system has real headroom and is worth building.")
    elif only_schedule < 10:
        verdict = "the schedule's value is coverage, not accuracy"
        say(f"  only the schedule is right in {only_schedule} cases (< 10), so the")
        say("  mix is noise. The schedule path's value is its coverage ceiling,")
        say("  not its accuracy on this distribution.")
    else:
        verdict = "inconclusive, between the two thresholds"
        say(f"  only the schedule is right in {only_schedule} cases, between the")
        say("  thresholds set before the run. Inconclusive, as stated.")

    gains = int(np.sum(~schedule_clean & precedent_clean))
    losses = int(np.sum(schedule_clean & ~precedent_clean))
    mean, low, high, p_none = bootstrap(schedule_clean, precedent_clean)
    results["schedule_to_precedent"] = {
        "gains": gains, "losses": losses,
        "mcnemar_p": mcnemar(gains, losses),
        "bootstrap_95": [low, high], "bootstrap_mean": mean,
        "p_delta_not_positive": p_none,
    }

    report = {
        "revision": revision,
        "what": "do the schedule and the rulings fail on different cases, and "
                "can precedent choose the heading while the schedule answers",
        "finetuned_model": finetuned.name,
        "finetuned_model_dir": Path(arguments.model).resolve().name,
        "note": arguments.note,
        "precedent_embedder": base_embedder.name,
        "rulings_indexed": len(train),
        "nodes_searched": len(deep),
        "n": len(test),
        "leakage_free_n": n,
        "voters_tried": list(VOTERS),
        "rrf_k": RRF_K,
        "oracle_heading_ceiling": ORACLE_HEADING,
        "regression_guards": {"published": GUARDS, "reproduced": reproduced,
                              "drifted": drifted},
        "results": results,
        "decision_rule": {
            "thresholds": "only_schedule >= 15 build; < 10 noise",
            "only_schedule": only_schedule,
            "verdict": verdict,
        },
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
