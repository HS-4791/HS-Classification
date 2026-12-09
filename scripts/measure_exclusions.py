"""Can an exclusion note act on a candidate without deleting the right answer?

GRI 1 says the heading is determined by its terms **and any relative Section
or Chapter Note**. This project parses 3,318 notes, builds an exclusion graph
over them, cites them in every trace - and never lets one decide anything.
``GriEngine._excluded`` returns citations, by design, because acting on an
unevaluated condition is the confident-but-wrong behaviour the project
exists to avoid.

The reason it stayed that way is a measurement: acting on exclusions deleted
the gold answer in 41% of cases. That number was produced by ``_mentions``,
which fires when the description and the whole note text share *any* word of
five or more letters. "Articles" and "other" are words of five or more
letters. So the 41% measured the crudest possible evaluator, not the idea,
and the idea has been shelved on its strength ever since.

**What is actually being tested.** For a candidate code, take its chapter,
take the binding exclusions that chapter and its Section carry, and ask
whether the goods answer the description of what those notes push out. If
they do, the candidate is legally wrong and dropping it is GRI 1 working.
Every false exclusion, though, is a guaranteed miss: the gold chapter is the
one CBP actually chose, so excluding it cannot be right.

Three evaluators, which differ in two independent ways so the measurement
says which change does the work:

1. ``mentions`` - the shipped evaluator. Any 5+ letter term, whole note text.
   This is the mechanism behind the 41%, re-measured here rather than quoted.
2. ``clause`` - any 5+ letter term, but only against the clause that follows
   "does not cover". A note's *object* is what it pushes out; the rest of the
   note names the chapter it sits in and is not evidence about the goods.
3. ``clause+rare`` - the clause, restricted to terms that discriminate:
   document frequency across the 3,318 notes at or below ``MAX_DF``. A term
   in hundreds of notes carries no information about which note applies.

**The check, stated before running it.** On the leakage-free 160, over the
fine-tuned encoder's top-50 pool - the same space that produced the
published 61/160:

1. **False-exclusion rate** - how often the arm excludes the chapter holding
   the gold code. This is the number that shelved the idea, and it is pure
   damage.
2. **Work done** - what share of the *wrong* chapters in the pool the arm
   excludes. An evaluator that excludes nothing is safe and useless.
3. **Net top-1 at six digits** after filtering the pool, paired against flat
   search's 61/160.
4. **All-excluded cases** - where every pool member's chapter is excluded.
   The engine would escalate; this script reports the count and falls back to
   the unfiltered winner so the accuracy column stays comparable.

**The decision rule, fixed before the numbers.** The headline is
``clause+rare`` at ``MAX_DF = 20``, fixed in advance. It is usable only if
the false-exclusion rate is **under 10%** - above that, the filter costs more
certain misses than any ranking gain could repay. If it clears 10% and net
top-1 beats 61 with exact McNemar p < 0.05, the filter should act in
``_excluded``. If it clears 10% but top-1 does not move, the finding is that
the mechanism is safe and does not discriminate between the candidates
retrieval actually proposes, which is still a result and still worth
publishing.

The ``MAX_DF`` sweep is robustness, never promoted to the headline.

**Added after the run, and labelled as such.** The closing paragraph bounds
the whole chapter-level family against ``oracle_chapter_top1@6`` from the
descent report. That framing was not pre-registered - it was written once the
arms had all returned zero gains, to establish whether the failure is this
evaluator or the instrument. It uses a published number and no new choice on
the test slice, but it is reasoning after the fact and is marked so rather
than presented as part of the original check.

**Not in this batch, and not silently.** Whether the layer cites the *same*
note the officer named - the judgement oracle - is a separate measurement.
Only 19 of the 200 test rulings name a Note in their reasoning, against
1,794 of the 18,253 train rulings, so it needs the train slice for power and
a reference parser of its own. It is the next batch, not a row here.

Two numbers in this run are guards, not results: flat top-1 must reproduce
61/160 at six digits and 93/160 at four, both published in
``descent-viability-test-200.json`` for this encoder and this space.

Usage::

    python -u scripts/measure_exclusions.py path/to/bge-hs-finetuned-onnx
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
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
from hsclass.schedule.exclusions import (  # noqa: E402
    EXCLUDES_RE,
    build_exclusion_graph,
    is_exclusion,
)
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402
from hsclass.schedule.notes import load_notes  # noqa: E402

ROOT = SCRIPTS.parent
ATLAS = ROOT / "data" / "raw" / "atlas"
DESCENT_REPORT = ROOT / "reports" / "descent-viability-test-200.json"
OUT = ROOT / "reports" / "exclusion-filter-test-200.json"

#: Published for this encoder and this candidate space in
#: reports/descent-viability-test-200.json. Guards, not results.
GUARDS = {"top1@6": 61, "top1@4": 93}

#: A term used in this many notes or fewer counts as discriminating. Fixed
#: before the run at roughly 0.6% of the 3,318 provisions. The sweep below
#: reports the rest.
MAX_DF = 20
DF_SWEEP = (5, 10, 20, 50, 100, 1_000_000)

ARMS = ("mentions", "clause", "clause+rare")
HEADLINE = "clause+rare"

#: The false-exclusion rate above which the filter is not worth having,
#: whatever it gains: every false exclusion is a certain miss.
DAMAGE_CEILING = 0.10

TERM_RE = re.compile(r"[a-z]{5,}")


class Paired(TypedDict):
    delta: int
    gains: int
    losses: int
    mcnemar_p: float
    bootstrap_mean: float
    bootstrap_95: list[int]
    p_no_better: float


def terms(text: str) -> set[str]:
    return set(TERM_RE.findall(text.lower()))


def exclusion_clause(text: str) -> str:
    """What the note pushes out, rather than where it sits.

    Two shapes occur, and both have to yield a clause. "This chapter does
    not cover articles of ..." carries the trigger and the objects in one
    string, so the clause is the tail after the trigger. "This chapter does
    not cover:" sits in the *lead-in* with the objects enumerated in the note
    text, so the whole text is the clause - an ``Edge`` keeps only the text,
    and returning nothing for those would silently disable every exclusion
    written in that shape, which is the common one.

    A third shape exists and a cold read caught it: Chapter 28 Note 3 reads
    "Subject to the provisions of note 1 to section VI, this chapter does not
    cover:" and enumerates its objects in child provisions, so the tail after
    the trigger is empty. Returning that empty string would disable the
    chapter's main exclusion, so an empty tail falls back to the whole text.
    """
    match = EXCLUDES_RE.search(text)
    if match:
        tail = text[match.end():].strip(" :;,")
        if tail:
            return tail
    return text


def paired(before: np.ndarray, after: np.ndarray) -> Paired:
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


def counts(hits: np.ndarray, clean: np.ndarray) -> dict[str, int]:
    return {"all": int(hits.sum()), "clean": int(hits[clean].sum())}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="can an exclusion note act without deleting the answer?"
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

    # The ceiling on every chapter-level mechanism, read rather than quoted:
    # restrict the pool to the gold's own chapter and take the best. A filter
    # that excludes chapters cannot do better than one that excludes all the
    # wrong ones.
    descent = json.loads(DESCENT_REPORT.read_text(encoding="utf-8"))
    chapter_ceiling = int(
        descent["results"]["finetuned"]["oracle_chapter_top1@6"]["clean"]
    )

    # ------------------------------------------------- the notes and the graph
    notes = load_notes(settings.processed_dir / "notes.json")
    graph = build_exclusion_graph(notes)

    # Two document-frequency bases, because which one is used decides the
    # headline and a cold read showed it is load-bearing. "all_notes" is what
    # the check pre-registered: a term is rare if few of the 3,318 provisions
    # use it. "edges" is the corpus actually being discriminated among - the
    # distinct exclusion texts - and over 464 documents almost nothing clears
    # a threshold of 20, so the rare filter stops filtering. Both are run.
    frequencies: dict[str, Counter[str]] = {"all_notes": Counter(), "edges": Counter()}
    for note in notes:
        frequencies["all_notes"].update(terms(note.text))
    distinct_texts = {edge.text for edge in graph.edges}
    for text in distinct_texts:
        frequencies["edges"].update(terms(text))

    # What the graph can and cannot see. An exclusion with no destination
    # produces no edge at all, so "the exclusions a chapter carries" is
    # narrower than it sounds and the verdict has to say by how much.
    binding_exclusions = [n for n in notes if n.is_binding and is_exclusion(n)]
    cited = {edge.citation for edge in graph.edges}
    without_edge = sum(1 for n in binding_exclusions if n.citation not in cited)
    say(f"  {len(notes)} notes, {len(graph)} exclusion edges over "
        f"{len(graph.chapters)} chapters")
    say(f"  {len(graph)} edges are {len(distinct_texts)} distinct texts and "
        f"{len(cited)} distinct citations,")
    say("  because one note emits one edge per destination it names.")
    say(f"  {without_edge} of {len(binding_exclusions)} binding exclusions name "
        "no destination, so they\n  produce no edge and can never fire.")

    # Per edge, the term sets an arm matches against, keyed by the edge's
    # identity so the graph is walked once rather than per query.
    whole_terms: dict[int, frozenset[str]] = {}
    clause_terms: dict[int, frozenset[str]] = {}
    lead_in_shaped = 0
    for edge in graph.edges:
        whole_terms[id(edge)] = frozenset(terms(edge.text))
        clause_terms[id(edge)] = frozenset(terms(exclusion_clause(edge.text)))
        if not EXCLUDES_RE.search(edge.text):
            lead_in_shaped += 1
    say(f"  {lead_in_shaped} of {len(graph.edges)} edges carry the trigger in "
        "a lead-in, so their whole text is the clause")

    # The edges each chapter carries, resolved once.
    chapter_edges = {
        chapter: graph.excluded_from(chapter) for chapter in sorted(graph.chapters)
    }

    def arm_terms(
        arm: str, cap: int, basis: str = "all_notes"
    ) -> dict[int, frozenset[str]]:
        """Term set per edge for one evaluator, built once per arm."""
        if arm == "mentions":
            return whole_terms
        if arm == "clause":
            return clause_terms
        frequency = frequencies[basis]
        return {
            key: frozenset(t for t in value if frequency[t] <= cap)
            for key, value in clause_terms.items()
        }

    # ------------------------------------------------------ the candidate pool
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
    excluded_special = int((~ordinary & deep_enough).sum())
    say(f"  {len(deep)} candidates at six digits or deeper; "
        f"{excluded_special} removed as chapters {'/'.join(SPECIAL_CHAPTERS)}")

    say("\nnode vectors ...")
    space = normalise(cached_vectors(
        encoder, texts,
        settings.processed_dir / f"node-vectors-{encoder.name.replace(':', '-')}.npy",
    ))
    node_code = np.array(codes)
    deep_six = np.array([c[:6] for c in node_code[deep]])
    deep_chapter = np.array([c[:2] for c in node_code[deep]])

    train, _ = load_split(ATLAS / "train.jsonl")
    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code) for e in test])
    gold_six = np.array([g[:6] for g in gold])
    gold_chapter = np.array([g[:2] for g in gold])
    descriptions = [e.description for e in test]
    say(f"\n{len(test)} test cases, {len(clean)} leakage-free")

    queries = normalise(
        np.asarray(encoder.encode(descriptions), dtype=np.float32)
    )
    sims = queries @ space[deep].T
    pools = np.argsort(-sims, axis=1, kind="stable")[:, :DEPTH]
    pool_six = deep_six[pools]
    pool_chapter = deep_chapter[pools]

    total = len(test)
    # The only cases a chapter-level mechanism could ever repair.
    chapter_errors = pool_chapter[:, 0] != gold_chapter
    flat_hit6 = pool_six[:, 0] == gold_six

    # The ceiling of THIS family, computed rather than borrowed: a filter that
    # excludes exactly the wrong chapters, over the same top-50 pool. It is
    # lower than ``oracle_chapter_top1@6``, which could reach gold-chapter
    # nodes the pool never retrieved, and where no pool member carries the
    # gold chapter even the perfect filter escalates - scored as a miss, the
    # same way every other row here is scored.
    perfect = np.zeros(total, dtype=bool)
    perfect_escalates = np.zeros(total, dtype=bool)
    for row in range(total):
        inside = np.where(pool_chapter[row] == gold_chapter[row])[0]
        if len(inside):
            perfect[row] = pool_six[row, inside[0]] == gold_six[row]
        else:
            perfect_escalates[row] = True
    flat_hit4 = np.array([p[:4] == g[:4] for p, g in
                          zip(pool_six[:, 0], gold_six, strict=True)])
    query_terms = [frozenset(terms(d)) for d in descriptions]

    def evaluate(
        arm: str, cap: int = MAX_DF, basis: str = "all_notes"
    ) -> dict[str, np.ndarray]:
        """Per-case damage, work and filtered accuracy for one evaluator."""
        lookup = arm_terms(arm, cap, basis)

        def fires(chapter: str, seen: frozenset[str]) -> bool:
            """Does any exclusion this chapter carries answer to these goods?"""
            return any(
                lookup[id(edge)] & seen
                for edge in chapter_edges.get(chapter, ())
            )

        gold_hit = np.zeros(total, dtype=bool)
        wrong_share = np.zeros(total, dtype=float)
        all_gone = np.zeros(total, dtype=bool)
        hit6 = np.zeros(total, dtype=bool)
        for row in range(total):
            seen = query_terms[row]
            present = set(pool_chapter[row]) | {gold_chapter[row]}
            verdict = {c: fires(c, seen) for c in present}
            gold_hit[row] = verdict[gold_chapter[row]]
            # Distinct wrong chapters, not candidate slots. The pool holds 50
            # slots over a mean of 2.5 distinct wrong chapters, so a slot-
            # weighted share answers a different question from the one the
            # label asks.
            wrong = {c for c in pool_chapter[row] if c != gold_chapter[row]}
            wrong_share[row] = (
                sum(verdict[c] for c in wrong) / len(wrong) if wrong else 0.0
            )
            keep = np.array([not verdict[c] for c in pool_chapter[row]])
            if keep.any():
                hit6[row] = pool_six[row, int(np.argmax(keep))] == gold_six[row]
            else:
                # Every candidate excluded, so the engine escalates. CLAUDE.md
                # is explicit that escalations count as misses in the headline
                # with coverage reported alongside, so hit6 stays False here.
                # Crediting the unfiltered winner - which an earlier version of
                # this script did - hid 3 of the headline's 4 escalations and
                # 17 of mentions' 40, and moved the headline's p-value across
                # its own significance line.
                all_gone[row] = True
        return {
            "gold_chapter_excluded": gold_hit,
            "wrong_chapter_share": wrong_share,
            "all_excluded": all_gone,
            "hit6": hit6,
            "hit6_crediting_flat": np.where(all_gone, flat_hit6, hit6),
        }

    n = len(clean)
    results: dict[str, dict] = {
        "flat": {"top1@6": counts(flat_hit6, clean), "top1@4": counts(flat_hit4, clean)},
        "arms": {},
        "df_sweep": {},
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
    if stale:
        say("\n  a guard moved: this run is not comparable, so no verdict.")

    say("\n" + "=" * 72)
    say("DAMAGE AND WORK, BY EVALUATOR")
    say("=" * 72)
    say(f"  {'evaluator':<13}{'gold ch. excluded':>20}{'wrong ch. excluded':>21}"
        f"{'coverage':>12}")
    arms = {}
    for arm in ARMS:
        outcome = evaluate(arm)
        arms[arm] = outcome
        damage = outcome["gold_chapter_excluded"][clean].mean()
        work = outcome["wrong_chapter_share"][clean].mean()
        gone = int(outcome["all_excluded"][clean].sum())
        marker = "  <- headline" if arm == HEADLINE else ""
        say(f"  {arm:<13}"
            f"{int(outcome['gold_chapter_excluded'][clean].sum()):>13}/{n} "
            f"{damage:>5.0%}"
            f"{work:>20.0%}"
            f"{1 - gone / n:>11.1%}{marker}")
    say("\n  coverage is the share that still had a candidate to answer with.")
    say("  'wrong ch. excluded' counts distinct chapters, not candidate slots.")

    say("\n" + "=" * 72)
    say("NET EFFECT ON TOP-1 AT SIX DIGITS")
    say("=" * 72)
    say("  escalations count as misses, per CLAUDE.md; the last column shows")
    say("  what the number would be if they were credited with the unfiltered")
    say("  winner instead, which is the comparison an earlier version printed.")
    say(f"\n  {'evaluator':<13}{'top1@6':>14}{'vs flat':>10}{'McNemar':>11}"
        f"{'':14}{'if credited':>13}")
    say(f"  {'flat (none)':<13}{int(flat_hit6[clean].sum()):>9}/{n}"
        f"{'-':>10}{'-':>11}{'':14}{'-':>13}")
    for arm in ARMS:
        outcome = arms[arm]
        stats = paired(flat_hit6[clean], outcome["hit6"][clean])
        credited = paired(flat_hit6[clean], outcome["hit6_crediting_flat"][clean])
        gone = int(outcome["all_excluded"][clean].sum())
        results["arms"][arm] = {
            "gold_chapter_excluded": counts(outcome["gold_chapter_excluded"], clean),
            "gold_chapter_excluded_rate_clean": float(
                outcome["gold_chapter_excluded"][clean].mean()
            ),
            "wrong_chapter_share_clean": float(
                outcome["wrong_chapter_share"][clean].mean()
            ),
            "all_excluded": counts(outcome["all_excluded"], clean),
            "coverage_clean": 1 - gone / n,
            "top1@6": counts(outcome["hit6"], clean),
            "vs_flat_clean@6": stats,
            "top1@6_crediting_flat": counts(outcome["hit6_crediting_flat"], clean),
            "vs_flat_clean@6_crediting_flat": credited,
        }
        marker = "  <- headline" if arm == HEADLINE else ""
        say(f"  {arm:<13}{int(outcome['hit6'][clean].sum()):>9}/{n}"
            f"{stats['delta']:>+10}{stats['mcnemar_p']:>11.3g}"
            f"  (+{stats['gains']}/-{stats['losses']})"
            f"{int(outcome['hit6_crediting_flat'][clean].sum()):>8}/{n}{marker}")

    say(f"\n  a perfect chapter filter over this same pool reaches "
        f"{int(perfect[clean].sum())}/{n}, escalating\n  "
        f"{int(perfect_escalates[clean].sum())} cases where no pool member "
        f"carries the gold chapter at all. That is the\n  ceiling of this "
        f"family. The all-node oracle in {DESCENT_REPORT.name} reads "
        f"{chapter_ceiling}/{n},\n  which is higher because it could reach "
        "gold-chapter nodes the pool never\n  retrieved - not a bound on a "
        "filter over the pool.")

    # Do mentions and clause really coincide? They do on the clean totals,
    # and a cold read showed that is luck rather than identity: 745 of 800
    # edges keep the trigger in a lead-in, so the two strings differ for 55
    # edges and the difference has to land somewhere to show up.
    differ_verdict = int(
        (arms["mentions"]["gold_chapter_excluded"]
         != arms["clause"]["gold_chapter_excluded"]).sum()
    )
    differ_answer = int(
        (arms["mentions"]["hit6"] != arms["clause"]["hit6"]).sum()
    )
    say(f"\n  mentions and clause are NOT the same evaluator: they disagree on "
        f"the gold\n  chapter in {differ_verdict} of {total} cases and on the "
        f"final answer in {differ_answer}. The clean\n  totals coincide, which "
        "is where the 55 in-text edges happen to land.")

    say("\n" + "=" * 72)
    say("THE DOCUMENT-FREQUENCY BASIS IS LOAD-BEARING")
    say("=" * 72)
    say("  'rare' was pre-registered as rare across all 3,318 notes. Rarity")
    say("  across the exclusion texts themselves - the corpus actually being")
    say("  discriminated among - is a different and more defensible choice,")
    say("  and it changes the verdict, so both are reported.")
    say(f"\n  {'df basis':<12}{'documents':>11}{'gold ch. excluded':>20}"
        f"{'top1@6':>12}{'coverage':>11}")
    for basis, documents in (("all_notes", len(notes)), ("edges", len(distinct_texts))):
        outcome = evaluate(HEADLINE, MAX_DF, basis)
        damage_here = float(outcome["gold_chapter_excluded"][clean].mean())
        gone = int(outcome["all_excluded"][clean].sum())
        got_here = int(outcome["hit6"][clean].sum())
        results.setdefault("df_basis", {})[basis] = {
            "documents": documents,
            "gold_chapter_excluded_rate_clean": damage_here,
            "top1@6_clean": got_here,
            "coverage_clean": 1 - gone / n,
            "clears_damage_ceiling": damage_here < DAMAGE_CEILING,
        }
        say(f"  {basis:<12}{documents:>11}{damage_here:>19.0%}"
            f"{got_here:>8}/{n}{1 - gone / n:>10.1%}"
            f"{'  <- pre-registered' if basis == 'all_notes' else ''}")
    say("\n  over 464 documents almost every term is rare, so the filter stops")
    say("  filtering and the damage ceiling is breached. The headline's safety")
    say("  is a property of counting 2,800-odd non-exclusion notes in the")
    say("  denominator, which was pre-registered but is not self-evidently right.")

    say("\n" + "=" * 72)
    say(f"ROBUSTNESS OVER MAX_DF for {HEADLINE} - reported, never promoted")
    say("=" * 72)
    say(f"  {'max df':>8}{'gold ch. excluded':>20}{'top1@6':>12}{'gains':>8}"
        f"{'losses':>8}")
    any_gain = 0
    for cap in DF_SWEEP:
        outcome = evaluate(HEADLINE, cap)
        damage = float(outcome["gold_chapter_excluded"][clean].mean())
        got = int(outcome["hit6"][clean].sum())
        stats = paired(flat_hit6[clean], outcome["hit6"][clean])
        any_gain = max(any_gain, stats["gains"])
        results["df_sweep"][str(cap)] = {
            "gold_chapter_excluded_rate_clean": damage,
            "top1@6_clean": got,
            "delta": stats["delta"],
            "gains": stats["gains"],
            "losses": stats["losses"],
            "mcnemar_p": stats["mcnemar_p"],
        }
        label = "no cap" if cap >= len(notes) else str(cap)
        say(f"  {label:>8}{damage:>19.0%}{got:>8}/{n}"
            f"{stats['gains']:>8}{stats['losses']:>8}"
            f"{'  <- headline' if cap == MAX_DF else ''}")
    say(f"\n  the most cases any setting promoted to a correct answer: {any_gain}")

    say("\n" + "=" * 72)
    say("THE DECISION RULE, APPLIED")
    say("=" * 72)
    headline = results["arms"][HEADLINE]
    damage = headline["gold_chapter_excluded_rate_clean"]
    got = headline["top1@6"]["clean"]
    p = headline["vs_flat_clean@6"]["mcnemar_p"]
    safe = damage < DAMAGE_CEILING
    better = got > GUARDS["top1@6"] and p < 0.05
    if stale:
        verdict = "guard moved, no verdict"
        say("  a guard moved; no verdict.")
    elif not safe:
        verdict = "unsafe: deletes the gold chapter too often"
        say(f"  {HEADLINE} excludes the gold chapter in {damage:.0%} of cases, "
            f"over the {DAMAGE_CEILING:.0%} ceiling.")
        say("  Every one of those is a certain miss, so the filter cannot act")
        say("  on this evaluator however much it gains elsewhere.")
    elif better:
        verdict = "act on exclusions in _excluded"
        say(f"  {HEADLINE} is safe ({damage:.0%} < {DAMAGE_CEILING:.0%}) and "
            f"gains: {got}/{n} against {GUARDS['top1@6']}/{n}, p = {p:.3g}.")
        say("  GriEngine._excluded should drop candidates, not only cite them.")
    elif p < 0.05:
        verdict = "safe on the gold chapter, significantly worse overall"
        say(f"  {HEADLINE} clears the damage ceiling ({damage:.0%} < "
            f"{DAMAGE_CEILING:.0%}) and still makes the\n  system "
            f"significantly worse: {got}/{n} against {GUARDS['top1@6']}/{n}, "
            f"p = {p:.3g}, with\n  {headline['vs_flat_clean@6']['gains']} "
            f"gains and {headline['vs_flat_clean@6']['losses']} losses at "
            f"{headline['coverage_clean']:.1%} coverage.")
    else:
        verdict = "safe but never helps"
        say(f"  {HEADLINE} is safe ({damage:.0%} < {DAMAGE_CEILING:.0%}) and "
            f"still loses: {got}/{n} against {GUARDS['top1@6']}/{n}, "
            f"p = {p:.3g}, with {headline['vs_flat_clean@6']['gains']} gains.")

    say(f"\n  WHY, AND IT BOUNDS THE WHOLE FAMILY. An exclusion edge runs "
        f"chapter to\n  chapter, so it can only repair a case whose chapter is "
        f"wrong - "
        f"{int(chapter_errors[clean].sum())} of {n} here.")
    say(f"  A filter that excluded every wrong chapter perfectly reaches "
        f"{int(perfect[clean].sum())}/{n} over\n  this pool, which is +"
        f"{int(perfect[clean].sum()) - GUARDS['top1@6']} over flat. This one "
        f"captures {any_gain} of that at any setting.")
    say("  The 23 points lost between chapter accuracy and heading accuracy are")
    say("  lost INSIDE the right chapter, where a chapter-level exclusion")
    say("  cannot reach by construction. The instrument does not fit the error.")
    say(f"\n  the 41% that shelved this was ``mentions``, re-measured here at "
        f"{results['arms']['mentions']['gold_chapter_excluded_rate_clean']:.0%}, "
        "so that\n  claim was right about its own evaluator and wrong only as a "
        "verdict on\n  the idea. ``clause`` scores the same on the clean "
        f"totals because {lead_in_shaped} of\n  {len(graph.edges)} edges keep "
        "the trigger in a lead-in, leaving clause and whole text\n  the same "
        "string - the same totals, not the same evaluator.")

    report = {
        "revision": revision,
        "what": "whether a parsed exclusion note can filter candidates without "
                "deleting the gold chapter",
        "model": encoder.name,
        "model_dir": Path(arguments.model).resolve().name,
        "note": arguments.note,
        "n": total,
        "leakage_free_n": n,
        "notes_parsed": len(notes),
        "exclusion_edges": len(graph),
        "distinct_edge_texts": len(distinct_texts),
        "distinct_edge_citations": len(cited),
        "binding_exclusions": len(binding_exclusions),
        "binding_exclusions_with_no_edge": without_edge,
        "edges_with_no_term_at_max_df": sum(
            1 for value in arm_terms(HEADLINE, MAX_DF).values() if not value
        ),
        "edges_with_lead_in_trigger": lead_in_shaped,
        "mentions_clause_differ_gold_verdict": differ_verdict,
        "mentions_clause_differ_answer": differ_answer,
        "nodes_deep": len(deep),
        "nodes_excluded_as_special": excluded_special,
        "special_chapters_excluded": list(SPECIAL_CHAPTERS),
        "depth": DEPTH,
        "max_df": MAX_DF,
        "df_sweep_tried": list(DF_SWEEP),
        "arms_tried": list(ARMS),
        "headline_arm": HEADLINE,
        "damage_ceiling": DAMAGE_CEILING,
        "guards": GUARDS,
        "guards_held": not stale,
        "perfect_chapter_filter_over_pool_clean": int(perfect[clean].sum()),
        "perfect_chapter_filter_escalations_clean": int(perfect_escalates[clean].sum()),
        "all_node_chapter_oracle": chapter_ceiling,
        "all_node_chapter_oracle_source": DESCENT_REPORT.name,
        "chapter_errors_clean": int(chapter_errors[clean].sum()),
        "best_gains_at_any_df": any_gain,
        "escalations_scored_as": "miss, per CLAUDE.md; a crediting variant is "
                                 "reported beside each arm",
        "results": results,
        "known_defects_in_exclusion_graph": [
            "12 notes (20 edges) scope their exclusion to a single heading or "
            "subheading but are indexed over the whole chapter, so firing one "
            "can condemn nodes the note does not reach - 1990 node-slots are "
            "wrongly condemnable. Measured impact here: 0 of the drops on the "
            "clean 160 came from a narrow-scope note.",
            "6 section-sourced edges target a chapter inside their own "
            "section, so firing deletes the chapter the note redirects into. "
            "The self-chapter guard in build_exclusion_graph covers chapter "
            "notes only.",
            "Endnote and running-head text is merged into note text by the "
            "parser and becomes trigger vocabulary, and because page "
            "furniture is rare across notes by construction the rare filter "
            "preferentially keeps it. 0 of 200 test descriptions touch such a "
            "term; 65 of 18253 train descriptions do.",
            "Chapter 29 Subheading Note 2 is not a goods exclusion at all - "
            "it disapplies another note - yet it is an edge from chapter 29 "
            "to chapter 99 firing on terms like 'descriptions' and 'footnote'.",
        ],
        "not_measured_here": "whether the layer cites the same note the ruling "
                             "names - the judgement oracle - needs the train "
                             "slice for power (1794 of 18253 name a Note "
                             "against 19 of 200 on test) and a reference "
                             "parser; it is the next batch",
        "decision_rule": {
            "rule": f"headline is usable only if the gold chapter is excluded "
                    f"in under {DAMAGE_CEILING:.0%} of cases; it should act "
                    f"only if it also beats flat {GUARDS['top1@6']} with "
                    f"McNemar p < 0.05",
            "selection_caveat": "the headline evaluator and MAX_DF were fixed "
                                "before the run; the df sweep is robustness, "
                                "not a set of candidates",
            "verdict": verdict,
        },
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
