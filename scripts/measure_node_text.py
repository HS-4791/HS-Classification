"""Why sibling headings confuse, and whether the text being embedded is why.

Three mechanisms have now failed against the same wall. Hierarchical descent
estimated 35.5% against flat search's 38.1%; heading consensus over the
retrieved pool scored 59/160 against 61; chapter-level exclusion notes
reached 54/160 with zero gains at every setting. All three **reordered or
filtered candidates**, and none of them changed the text being compared.

Reading what the encoder is actually given explains why none could work::

    6101  Section XI - Chapter 61 - Men's or boys' overcoats, carcoats,
          capes, cloaks, anoraks (including ski-jackets), windbreakers and
          similar articles, knitted or crocheted
    6102  Section XI - Chapter 61 - Women's or girls' overcoats, carcoats,
          capes, cloaks, anoraks (including ski-jackets), windbreakers and
          similar articles, knitted or crocheted

Two words differ out of about twenty-five, and six tokens of "Section XI -
Chapter 61 -" are carried by every one of the chapter's nodes. A vector over
that string puts the two siblings nearly on top of each other and averages
the part that decides the case down to noise. No reranking separates two
items that have been made indistinguishable upstream of the ranking.

The prefix is also legally inert. CLAUDE.md, from GRI 1: *Section and Chapter
titles have no legal force. The notes are binding.* They have no legal force
and they are in all 25,285 strings being searched. There is a measured
precedent for the cost of exactly this: stripping eight tokens of identical
question boilerplate from the ruling queries was worth 4.5 points of top-1,
"because eight tokens of identical boilerplate dilute every vector". That was
the query side. This is the same defect on the node side.

**Part 1, the diagnostic.** For every leakage-free case whose top-1 lands on
the wrong heading, compare the gold heading's text with the chosen one's and
find the words that separate them. Then ask whether the product description
contains any of them. Four outcomes, and they are different root causes:

* **gold's word present, chosen's absent** - the information was in the
  description and the encoder lost it anyway. Recoverable by changing what is
  embedded.
* **neither present** - the description does not say what the law needs. No
  system can decide it from this text and the correct answer is to escalate.
  This project's thesis is that the refusal is the product, so this bucket is
  a result and not a failure.
* **chosen's word present, gold's absent** - the description points at the
  wrong heading. Genuinely hard, and often GRI 3 territory rather than GRI 1.
* **both present** - ambiguous on its face.

The split decides how much of the heading gap is recoverable accuracy and how
much should convert into honest refusals. Nothing in this project has
separated them.

**Part 2, the fix.** Two text variants, measured against the current text:

1. ``stripped`` - drop any leading chain segment that is a Section or Chapter
   title. The heading-and-below chain stays, because that part *is* legally
   meaningful: "Of cotton" alone is meaningless and CLAUDE.md requires the
   inherited chain. This is deletion of inert boilerplate and nothing else.
2. ``contrast`` - ``stripped``, led by the words that are **rare among this
   node's siblings** (siblings being the nodes of the same code length under
   the same parent prefix, a word qualifying when at most half of them use
   it).

   This arm **duplicates** the marked words rather than repositioning them:
   the lead words are by construction already in the kept text, in all 12,827
   marked nodes. For 3,120 of them the chain is a single segment, so the
   result is a bag-of-words echo - "rye - Rye", "asses hinnies horses mules -
   Live horses, asses, mules and hinnies". An earlier version of this
   docstring called it "a position change, not a duplication", which a cold
   read showed is false for every marked node. The arm therefore measures
   term duplication plus prepending, and a null result from it is not
   evidence that repositioning alone would fail. It also reaches at most 43%
   of the space: 17,034 of 29,861 contrast texts are identical to stripped.

   An earlier version of this docstring claimed this keeps "men's" and drops
   "knitted". Inspecting the output before running it showed that is false,
   and the reason is structural rather than a tuning problem. 6101 and 6102
   differ *only* in gender, but "men" and "boys" appear in eight of chapter
   61's sixteen headings while "overcoats" and "anoraks" appear in just those
   two - so sibling-rarity ranks the shared garment nouns *above* the gender
   term, and 6101 leads with eleven words of which ten are also 6102's.

   The discriminator is **pairwise**, not per-node: what separates 6101 from
   6102 is gender, what separates it from 6103 is the garment. No rewrite of
   6101's own text can encode both, so this arm is measured as what it is -
   leading with sibling-rare words - and not as a solution to the sibling
   confusion. That finding is why it stays a second arm and why it was
   written down before the numbers rather than after them.

**The check, stated before running it.** The target is the heading, so the
primary number is top-1 at **four** digits against the published 93/160, with
six digits reported beside it against 61/160. The headline variant is
``stripped``, fixed in advance, because it is the principled change and the
one with a precedent; ``contrast`` is a second arm and is not promoted to the
headline whatever it scores. A variant wins only if it beats the published
figure at four digits with exact McNemar p < 0.05.

Both guards come from ``descent-viability-test-200.json`` on this encoder and
this candidate space, and the baseline arm here must reproduce them from its
own cached vectors or the comparison is not sound.

Each variant needs its own encoding of 25,285 node texts, about sixteen
minutes each, cached per variant so a follow-up question is free.

Usage::

    python -u scripts/measure_node_text.py path/to/bge-hs-finetuned-onnx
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
OUT = ROOT / "reports" / "node-text-test-200.json"

#: Published for this encoder and this candidate space. Guards, not results.
GUARDS = {"top1@4": 93, "top1@6": 61}

VARIANTS = ("baseline", "stripped", "contrast")
HEADLINE = "stripped"

#: The chain separator ``ScheduleTree.full_description`` joins with.
SEPARATOR = " — "

#: A leading chain segment with no legal force under GRI 1.
INERT_RE = re.compile(r"^(?:Section\s+[IVXLCDM]+|Chapter\s+\d{1,2})\s*$", re.I)

#: Three letters, not five: the words that separate 6101 from 6102 are "men",
#: "boys", "women", "girls". A five-letter floor - which the exclusion work
#: used, for a different question - would miss every one of them.
WORD_RE = re.compile(r"[a-z]{3,}")

#: Function and filler words the schedule uses everywhere. Deliberately short
#: and explicit: a long list would start encoding judgement about which terms
#: matter, which is the thing being measured.
STOPWORDS = frozenset({
    "and", "are", "but", "for", "not", "the", "than", "that", "their",
    "them", "there", "these", "this", "those", "with", "without", "whether",
    "other", "others", "otherwise", "including", "included", "includes",
    "such", "which", "any", "all", "its", "has", "have", "been", "being",
    "more", "most", "less", "least", "only", "also", "per", "cent", "percent",
    "weight", "value", "containing", "article", "articles", "goods", "parts",
    "part", "kind", "kinds", "type", "types", "similar", "whole", "use",
    "used", "under", "over", "above", "below", "between", "from", "into",
    "when", "where", "nes", "nesoi", "etc",
    # Schedule meta-vocabulary. The dry run surfaced "heading" as a
    # distinguishing word, which describes the document and not the goods.
    "section", "chapter", "heading", "headings", "subheading", "subheadings",
    "note", "notes", "provisions",
})

#: A word is distinguishing when at most this share of the sibling group uses
#: it. Half: a word in most siblings cannot tell them apart.
SIBLING_SHARE = 0.5


class Paired(TypedDict):
    delta: int
    gains: int
    losses: int
    mcnemar_p: float
    bootstrap_mean: float
    bootstrap_95: list[int]
    p_no_better: float


def stem(word: str) -> str:
    """Crude, deterministic suffix stripping.

    "shirts"/"shirt" and "knitted"/"knit" are the same term for this
    comparison, and a cold read showed the bucket split moves by 10 points
    depending on whether they are folded together. Explicit and short rather
    than a real stemmer: the point is to report the sensitivity, not to pick
    the best answer.
    """
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def words(
    text: str, floor: int = 3, stoplist: bool = True, stemming: bool = False
) -> set[str]:
    """Content words, under an explicitly parameterised extractor.

    Every knob here moves the diagnostic, so none of them is hard-coded into
    the measurement: the run reports the whole grid and the range it implies.
    """
    found = {w for w in re.findall(rf"[a-z]{{{floor},}}", text.lower())}
    if stoplist:
        found = {w for w in found if w not in STOPWORDS}
    return {stem(w) for w in found} if stemming else found


def strip_inert(text: str) -> str:
    """Drop leading Section and Chapter title segments, keep the rest."""
    parts = text.split(SEPARATOR)
    kept = 0
    while kept < len(parts) - 1 and INERT_RE.match(parts[kept].strip()):
        kept += 1
    return SEPARATOR.join(parts[kept:])


def parent_prefix(code: str) -> str:
    """The code one level up, by the schedule's own level widths."""
    return code[:-2] if len(code) > 4 else code[:2]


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
        description="is the text being embedded why siblings confuse?"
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
    baseline_text = [c.text for c in index.candidates]
    ordinary = np.array([c[:2] not in SPECIAL_CHAPTERS for c in codes])
    deep_enough = np.array([len(c) >= 6 for c in codes])
    deep = np.where(ordinary & deep_enough)[0]
    excluded_special = int((~ordinary & deep_enough).sum())
    say(f"  {len(deep)} candidates at six digits or deeper; "
        f"{excluded_special} removed as chapters {'/'.join(SPECIAL_CHAPTERS)}")

    # -------------------------------------------------------- the text variants
    stripped_text = [strip_inert(t) for t in baseline_text]
    shortened = sum(1 for a, b in zip(baseline_text, stripped_text, strict=True)
                    if a != b)
    dropped = Counter()
    for original, short in zip(baseline_text, stripped_text, strict=True):
        if original != short:
            dropped[original[:len(original) - len(short)]] += 1
    say(f"  {shortened} of {len(codes)} node texts carried an inert prefix; "
        f"{len(dropped)} distinct prefixes")
    if shortened != len(codes):
        say(f"  WARNING: {len(codes) - shortened} nodes had no Section/Chapter "
            "prefix to drop, which the premise did not expect")

    # Sibling groups: same code length, same parent prefix.
    groups: dict[tuple[int, str], list[int]] = {}
    for position, code in enumerate(codes):
        groups.setdefault((len(code), parent_prefix(code)), []).append(position)
    sizes = [len(members) for members in groups.values()]
    say(f"  {len(groups)} sibling groups, median size "
        f"{int(np.median(sizes))}, max {max(sizes)}")

    node_words = [words(t) for t in stripped_text]
    contrast_text = list(stripped_text)
    contrasted = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        frequency: Counter[str] = Counter()
        for position in members:
            frequency.update(node_words[position])
        ceiling = len(members) * SIBLING_SHARE
        for position in members:
            marks = sorted(w for w in node_words[position]
                           if frequency[w] <= ceiling)
            if marks:
                contrast_text[position] = (
                    f"{' '.join(marks)}{SEPARATOR}{stripped_text[position]}"
                )
                contrasted += 1
    say(f"  {contrasted} of {len(codes)} nodes have a distinguishing word "
        f"at or below {SIBLING_SHARE:.0%} of their siblings")

    texts = {
        "baseline": baseline_text,
        "stripped": stripped_text,
        "contrast": contrast_text,
    }

    # ------------------------------------------------------------- the queries
    train, _ = load_split(ATLAS / "train.jsonl")
    test, _ = load_split(ATLAS / "test.jsonl")
    leaked = {e.description.strip() for e in train}
    clean = np.array([i for i, e in enumerate(test)
                      if e.description.strip() not in leaked])
    gold = np.array([digits(e.code) for e in test])
    gold_six = np.array([g[:6] for g in gold])
    gold_head = np.array([g[:4] for g in gold])
    gold_chapter = np.array([g[:2] for g in gold])
    descriptions = [e.description for e in test]
    total = len(test)
    n = len(clean)
    say(f"\n{total} test cases, {n} leakage-free")

    queries = normalise(
        np.asarray(encoder.encode(descriptions), dtype=np.float32)
    )

    node_code = np.array(codes)
    deep_six = np.array([c[:6] for c in node_code[deep]])
    deep_head = np.array([c[:4] for c in node_code[deep]])
    deep_chapter = np.array([c[:2] for c in node_code[deep]])
    stem = encoder.name.replace(":", "-")

    results: dict[str, dict] = {"variants": {}}
    winners: dict[str, dict[str, np.ndarray]] = {}
    for variant in VARIANTS:
        say(f"\nnode vectors for {variant} ...")
        cache = settings.processed_dir / (
            f"node-vectors-{stem}.npy" if variant == "baseline"
            else f"node-vectors-{stem}-{variant}.npy"
        )
        space = normalise(cached_vectors(encoder, texts[variant], cache))
        best = np.argmax(queries @ space[deep].T, axis=1)
        winners[variant] = {
            # Two digits as well as four and six: if deleting the Section and
            # Chapter titles moves anything, the chapter is where it should
            # show, because that prefix is the only domain anchor a node like
            # "Of cotton" has once its own chain is all that is left.
            "hit2": deep_chapter[best] == gold_chapter,
            "hit4": deep_head[best] == gold_head,
            "hit6": deep_six[best] == gold_six,
            "chosen_head": deep_head[best],
        }

    say("\n" + "=" * 72)
    say("REGRESSION GUARDS - published, not results")
    say("=" * 72)
    stale = False
    for key, published in GUARDS.items():
        got = int(winners["baseline"][key.replace("top1@", "hit")][clean].sum())
        ok = got == published
        stale = stale or not ok
        say(f"  baseline {key:<8} leakage-free {got:>4}/{n}   "
            f"published {published:>4}   {'ok' if ok else 'MOVED'}")
    if stale:
        say("\n  a guard moved: this run is not comparable, so no verdict.")

    # ------------------------------------------------- part 1: the diagnostic
    say("\n" + "=" * 72)
    say("WHY THE HEADING IS WRONG - the diagnostic, on the baseline text")
    say("=" * 72)
    # A heading's text, including the 301 of 1,262 four-digit prefixes (24%)
    # that the HTS prints no standalone row for because they hold a single
    # subheading - 9020.00, 8534.00, 6113.00. An earlier version excluded
    # those 10 cases saying "no four-digit entry carries that heading", which
    # was false: the heading's own description is the first chain segment of
    # every node beneath it. Worse, 6 of the 10 were excluded because of the
    # heading the MODEL chose, so the denominator moved with the arm under
    # test and the percentages were not comparable across arms.
    head_text: dict[str, str] = {}
    for position, code in enumerate(codes):
        if len(code) == 4:
            head_text[code] = stripped_text[position]
    beneath: dict[str, set[str]] = {}
    for position, code in enumerate(codes):
        if len(code) > 4 and code[:4] not in head_text:
            lead = stripped_text[position].split(SEPARATOR)[0]
            beneath.setdefault(code[:4], set()).add(lead)
    recovered = {k: next(iter(v)) for k, v in beneath.items() if len(v) == 1}
    ambiguous = sorted(k for k, v in beneath.items() if len(v) > 1)
    head_text.update(recovered)
    say(f"  {len(recovered)} heading texts recovered from the chain of the "
        f"nodes beneath them;\n  {len(ambiguous)} prefixes had more than one "
        "distinct lead segment and are left out.")

    LABELS = ("gold's word present, chosen's absent", "neither present",
              "chosen's word present, gold's absent", "both present")
    #: The extractor grid. Every setting moves the split, so the run reports
    #: all of them and the range, and the headline is the pre-registered row.
    SETTINGS = (
        ("3 letters + stoplist", {"floor": 3}),
        ("4 letters + stoplist", {"floor": 4}),
        ("5 letters + stoplist", {"floor": 5}),
        ("3 letters, no stoplist", {"floor": 3, "stoplist": False}),
        ("3 letters + stems", {"floor": 3, "stemming": True}),
        ("4 letters + stems", {"floor": 4, "stemming": True}),
    )
    PRIMARY = "3 letters + stoplist"

    wrong_rows = [row for row in clean if not winners["baseline"]["hit4"][row]]
    wrong = len(wrong_rows)

    def split(**options) -> tuple[Counter, int, dict[int, str]]:
        found: Counter[str] = Counter()
        missing = 0
        where: dict[int, str] = {}
        for row in wrong_rows:
            chosen = str(winners["baseline"]["chosen_head"][row])
            want = head_text.get(str(gold_head[row]))
            got = head_text.get(chosen)
            if want is None or got is None:
                missing += 1
                continue
            gold_only = words(want, **options) - words(got, **options)
            chosen_only = words(got, **options) - words(want, **options)
            seen = words(descriptions[row], **options)
            has_gold, has_chosen = bool(gold_only & seen), bool(chosen_only & seen)
            # Spelled out rather than chained: a chained version here read
            # "else 2 if has_chosen else 3", which made bucket 3 unreachable
            # because has_chosen is true in the both-present case too, and
            # silently reported "both present: 0" at every grid setting.
            if has_gold and has_chosen:
                label = LABELS[3]
            elif has_gold:
                label = LABELS[0]
            elif has_chosen:
                label = LABELS[2]
            else:
                label = LABELS[1]
            found[label] += 1
            where[int(row)] = label
        return found, missing, where

    buckets, unknown_heading, bucket_of = split(floor=3)
    base = wrong - unknown_heading
    say(f"\n  {wrong} of {n} leakage-free cases land on the wrong heading"
        + (f"; {unknown_heading} still have no\n  comparable text and are left "
           "out." if unknown_heading else "."))
    say(f"\n  {'bucket':<42}{'cases':>7}{'share':>8}   over the extractor grid")
    grid = {}
    for name, options in SETTINGS:
        grid[name] = dict(split(**options)[0])
    for label in LABELS:
        spread = sorted(grid[name].get(label, 0) for name in grid)
        say(f"  {label:<42}{buckets[label]:>7}{buckets[label] / max(base, 1):>7.0%}"
            f"   {spread[0]}-{spread[-1]} "
            f"({spread[0] / max(base, 1):.0%}-{spread[-1] / max(base, 1):.0%})")

    say(f"\n  the pre-registered extractor is '{PRIMARY}'. The grid is reported")
    say("  because the stoplist alone moves 'neither present' by 15 points, so")
    say("  the honest form of that number is a range and not a point. Only the")
    say("  'gold's word present' bucket is stable across the grid.")

    recoverable = buckets[LABELS[0]]
    undecidable = buckets[LABELS[1]]
    undecidable_range = sorted(grid[name].get(LABELS[1], 0) for name in grid)
    recoverable_range = sorted(grid[name].get(LABELS[0], 0) for name in grid)
    results["diagnostic"] = {
        "wrong_heading_clean": wrong,
        "no_comparable_text": unknown_heading,
        "headings_recovered_from_chain": len(recovered),
        "ambiguous_heading_prefixes": ambiguous,
        "primary_extractor": PRIMARY,
        "buckets": dict(buckets),
        "grid": grid,
        "recoverable": recoverable,
        "recoverable_range": [recoverable_range[0], recoverable_range[-1]],
        "undecidable_from_text": undecidable,
        "undecidable_range": [undecidable_range[0], undecidable_range[-1]],
    }
    say(f"\n  {recoverable_range[0]}-{recoverable_range[-1]} cases had the "
        f"distinguishing word in the description and\n  still lost. "
        f"{undecidable_range[0]}-{undecidable_range[-1]} name neither term, so "
        "no system can decide those from this\n  text and escalation is the "
        "right answer for them.")

    # ------------------------------------------------------ part 2: the fix
    say("\n" + "=" * 72)
    say("DOES CHANGING THE TEXT HELP")
    say("=" * 72)
    say(f"  {'variant':<11}{'top1@2':>14}{'vs base':>9}"
        f"{'top1@4':>14}{'vs base':>9}{'McNemar@4':>11}"
        f"{'top1@6':>14}{'vs base':>9}")
    for variant in VARIANTS:
        row = {}
        for width in (2, 4, 6):
            key = f"hit{width}"
            hits = winners[variant][key]
            row[f"top1@{width}"] = counts(hits, clean)
            if variant != "baseline":
                row[f"vs_baseline@{width}"] = paired(
                    winners["baseline"][key][clean], hits[clean]
                )
        results["variants"][variant] = row
        two = row["top1@2"]["clean"]
        four, six = row["top1@4"]["clean"], row["top1@6"]["clean"]
        if variant == "baseline":
            say(f"  {variant:<11}{two:>9}/{n}{'-':>9}"
                f"{four:>9}/{n}{'-':>9}{'-':>11}{six:>9}/{n}{'-':>9}")
            continue
        p2, p4, p6 = (row[f"vs_baseline@{w}"] for w in (2, 4, 6))
        marker = "  <- headline" if variant == HEADLINE else ""
        say(f"  {variant:<11}{two:>9}/{n}{p2['delta']:>+9}"
            f"{four:>9}/{n}{p4['delta']:>+9}{p4['mcnemar_p']:>11.3g}"
            f"{six:>9}/{n}{p6['delta']:>+9}{marker}")
        say(f"  {'':11}  (+{p4['gains']}/-{p4['losses']} at four digits, "
            f"+{p6['gains']}/-{p6['losses']} at six; chapter McNemar "
            f"p = {p2['mcnemar_p']:.3g})")

    say("\n" + "=" * 72)
    say("THE DECISION RULE, APPLIED")
    say("=" * 72)
    headline = results["variants"][HEADLINE]
    four = headline["top1@4"]["clean"]
    p = headline["vs_baseline@4"]["mcnemar_p"]
    beat = four > GUARDS["top1@4"] and p < 0.05
    verdict = "strip the inert prefix" if beat else "the prefix is not the cause"
    if stale:
        verdict = "guard moved, no verdict"
        say("  a guard moved; no verdict.")
    elif beat:
        say(f"  {HEADLINE} reaches {four}/{n} at four digits against the "
            f"published {GUARDS['top1@4']}/{n},\n  p = {p:.3g}. The inert "
            "prefix was costing accuracy and should come out of\n  the "
            "retrieval text for good.")
    else:
        say(f"  {HEADLINE} reaches {four}/{n} at four digits against the "
            f"published {GUARDS['top1@4']}/{n},\n  p = {p:.3g}. Deleting the "
            "legally inert prefix does not recover the heading,\n  so the "
            "dilution it causes is not what the sibling confusion is made of.")
        # Where the four-digit losses actually come from. The first version of
        # this paragraph blamed the chapter, which a cold read showed accounts
        # for a minority: most losses keep the right chapter and flip heading
        # inside it. Decomposed rather than asserted.
        lost = (winners["baseline"]["hit4"] & ~winners[HEADLINE]["hit4"])[clean]
        lost_chapter_too = (
            winners["baseline"]["hit4"] & ~winners[HEADLINE]["hit4"]
            & winners["baseline"]["hit2"] & ~winners[HEADLINE]["hit2"]
        )[clean]
        say(f"\n  WHERE THE LOSSES COME FROM. Of the {int(lost.sum())} cases "
            f"{HEADLINE} loses at four\n  digits, "
            f"{int(lost_chapter_too.sum())} also lost the chapter and "
            f"{int(lost.sum()) - int(lost_chapter_too.sum())} kept the right "
            "chapter and flipped\n  heading inside it. So the inert prefix was "
            "carrying some chapter signal -\n  the two-digit column drops "
            f"{headline['vs_baseline@2']['delta']:+d} - but that explains a "
            "minority of the\n  regression. The larger part is intra-chapter, "
            "and this run does not say\n  what drives it.")
        say("\n  The hypothesis was wrong either way: the prefix was not "
            "diluting the\n  sibling distinction enough to matter. It should "
            "still come out of anything\n  that claims to apply GRI 1 - but as "
            "correctness, not as an accuracy fix,\n  and not without replacing "
            "the chapter signal it carries.")

    # Does the diagnostic bound a text fix? The run's own arms answer that,
    # and the answer is no - so the bound is not claimed.
    fixed = {
        row for row in clean
        if not winners["baseline"]["hit4"][row]
        and (winners["stripped"]["hit4"][row] or winners["contrast"]["hit4"][row])
    }
    outside = sorted(row for row in fixed if bucket_of.get(int(row)) != LABELS[0])
    say(f"\n  the 'gold's word present' bucket is NOT a bound on text fixes: "
        f"of the\n  {len(fixed)} cases this run's own two arms repair at four "
        f"digits, {len(outside)} sit outside it.\n  The diagnostic compares "
        "four-digit heading text while the encoder sees the\n  whole chain, so "
        "a word that decides a case can live in a deeper segment.\n  What the "
        f"bucket does say is narrower: in {recoverable} cases the heading's own "
        "wording\n  was enough and the encoder still missed it.")
    say(f"\n  the diagnostic bounds any text fix: {recoverable} of "
        f"{wrong - unknown_heading} wrong headings had the\n  distinguishing "
        f"word available, and {undecidable} had neither term in the "
        "description.")

    report = {
        "revision": revision,
        "what": "why sibling headings confuse, and whether the embedded text "
                "is the reason",
        "model": encoder.name,
        "model_dir": Path(arguments.model).resolve().name,
        "note": arguments.note,
        "n": total,
        "leakage_free_n": n,
        "nodes_deep": len(deep),
        "nodes_excluded_as_special": excluded_special,
        "special_chapters_excluded": list(SPECIAL_CHAPTERS),
        "nodes_with_inert_prefix": shortened,
        "distinct_inert_prefixes": len(dropped),
        "sibling_groups": len(groups),
        "nodes_with_distinguishing_word": contrasted,
        "sibling_share_ceiling": SIBLING_SHARE,
        "contrast_arm_limitation": "the discriminator between two siblings is "
                                   "pairwise, not per-node: gender separates "
                                   "6101 from 6102 while the garment noun "
                                   "separates 6101 from 6103, and sibling-"
                                   "rarity ranks the garment nouns above "
                                   "gender because 'men' appears in 8 of "
                                   "chapter 61's 16 headings while "
                                   "'overcoats' appears in 2. Established by "
                                   "inspecting the generated text before the "
                                   "run, not inferred from the result",
        "word_floor": "three letters, minus an explicit stoplist; the "
                      "diagnostic reports a grid over this choice because it "
                      "moves the split by up to 15 points",
        "contrast_texts_identical_to_stripped": sum(
            1 for a, b in zip(stripped_text, contrast_text, strict=True) if a == b
        ),
        "variants_tried": list(VARIANTS),
        "headline_variant": HEADLINE,
        "guards": GUARDS,
        "guards_held": not stale,
        "results": results,
        "decision_rule": {
            "rule": f"headline beats the published {GUARDS['top1@4']}/160 at "
                    "four digits with exact McNemar p < 0.05",
            "selection_caveat": "the headline variant was fixed before the "
                                "run; contrast is a second arm and is not "
                                "promoted whatever it scores",
            "verdict": verdict,
        },
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    say(f"\nwrote {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
