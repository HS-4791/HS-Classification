"""Fetch the UK ATaR rulings and check them before anything trusts them.

CLAUDE.md: *Whenever a new component produces data something else will trust,
its oracle is built before it, not after.* This set is about to carry the
project's only independent accuracy claim, and it arrives from a third-party
mirror of a service that publishes no bulk export. So the check comes first.

**The check, stated before running it.** Five questions, each answered by a
count rather than by reading the file:

1. **Does it parse into rulings at all?** Column names are compared against
   the expected header rather than assumed, and every dropped row is counted
   by reason. A mirror that adds or reorders a column shifts every field by
   one and still parses, so the header is checked explicitly.

2. **Are the codes real HS codes?** Every ruling's six-digit prefix is looked
   up in the parsed HTS tree - an independent source, published by a
   different authority, built from a different document. This is the same
   discipline as the parser's 35,746-of-35,805 reconciliation: the check is
   against data, not against the code.

3. **How deep is this set comparable at all?** A UK commodity code is CN8
   plus two national digits; a US code is HS6 plus two plus a statistical
   suffix. They are identical to six digits *by treaty* and diverge after it
   *by construction*. So the depth at which the two sets can be compared is
   measured here, not assumed, because the number decides what the next
   batch is allowed to claim.

4. **How much judgement oracle is there, measured the same way on both
   corpora?** ATLAS's figures are re-measured in this run with the project's
   own grammar rather than quoted, because a number that was not measured is
   not a result - and because the two corpora use different words for the
   same rules.

5. **What else differs between the two sets?** Anything that moves accuracy
   but is not the architecture is a confound, and a confound found after the
   measurement is an excuse. Description length, label-space breadth and
   duplicate product families are all counted here.

**What this script does not establish.** That the mirror is faithful. A
SHA-256 pins what was fetched, and the six-digit check catches corruption
that changes a code, but neither proves the mirror did not drop or alter
rulings upstream. ``scripts/verify_atar.py`` asks HMRC that question.

Usage::

    python -u scripts/fetch_atar.py
    python -u scripts/fetch_atar.py --force           # re-download
    python -u scripts/fetch_atar.py --verify          # re-check the pin
    python -u scripts/fetch_atar.py --sample 12       # references to spot-check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hsclass.config import get_settings  # noqa: E402
from hsclass.data.atar import (  # noqa: E402
    LICENCE,
    MIRROR_ASSET,
    MIRROR_REPO,
    MIRROR_TAG,
    MIRROR_URL,
    OFFICIAL_SERVICE,
    Ruling,
    load_atar,
)
from hsclass.data.atlas import load_split  # noqa: E402
from hsclass.eval.explanation import authorities_in  # noqa: E402
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402

DEST = ROOT / "data" / "raw" / "atar"
MANIFEST = ROOT / "data" / "manifests" / "atar.json"
REPORT = ROOT / "reports" / "atar-ingest.json"
ATLAS_DIR = ROOT / "data" / "raw" / "atlas"

#: Chapters that are national rather than HS. The US schedule's 98 and 99 are
#: already excluded everywhere in this project; a ruling in one of them is not
#: scoreable against the HS. Counted explicitly, never silently skipped.
NON_HS_CHAPTERS = {"98", "99"}

#: Deliberately not ``verify_atar.py``'s seed. Both scripts sample the same
#: 6,197 rows, and ``random.Random(s).sample(pop, 10)`` is the first ten of
#: ``sample(pop, 25)`` for the same ``s`` - so a shared seed made the list
#: printed for a human to check a subset of the list the other script had
#: already checked, and 35 apparent observations were really 25.
SEED = 20261211
WHITESPACE_RE = re.compile(r"\s+")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prefixes_in_tree(tree, width: int) -> set[str]:
    """Every code prefix of this width that exists anywhere in the schedule.

    Built by truncating nodes of *at least* this width, not by taking nodes
    of exactly it: the schedule does not print every level for every heading,
    so most six-digit prefixes have no standalone six-digit row and requiring
    one would leave thousands of rulings looking unmatched.
    """
    found: set[str] = set()
    for node in tree:
        if not node.htsno:
            continue
        code = "".join(c for c in node.htsno if c.isdigit())
        if len(code) >= width:
            found.add(code[:width])
    return found


def families(rulings: list[Ruling]) -> dict[str, int]:
    """How much of the set is near-duplicate products.

    A set of product families is not a set of independent cases. If a sample
    contains two members of one family, the effective n is below the nominal
    n and any confidence interval computed from it is too narrow - and if
    retrieval indexes this set and is also scored on it, a near-identical
    sibling is a free top-1.
    """
    exact = Counter(
        WHITESPACE_RE.sub(" ", r.description).strip().casefold() for r in rulings
    )
    prefix = Counter(
        WHITESPACE_RE.sub(" ", r.description).strip().casefold()[:60]
        for r in rulings
    )
    return {
        "exact_duplicate_texts": sum(1 for n in exact.values() if n > 1),
        "rulings_sharing_an_exact_text": sum(n for n in exact.values() if n > 1),
        "shared_60_char_prefixes": sum(1 for n in prefix.values() if n > 1),
        "rulings_sharing_a_60_char_prefix": sum(
            n for n in prefix.values() if n > 1
        ),
        "largest_family": max(prefix.values()) if prefix else 0,
    }


def oracle_coverage(texts_and_codes) -> dict[str, int]:
    """Rules, notes and *competing* headings named, by one shared grammar.

    "Names a heading" is not the quantity worth counting: nearly every ATaR
    ruling recites the heading it landed on in its GIR 1 sentence, so that
    figure is boilerplate and reads as 99.5%. A heading the officer weighed
    and rejected is what an engine can be scored against.
    """
    rules = notes = competing = total = 0
    for text, code in texts_and_codes:
        authorities = authorities_in(text)
        total += 1
        if authorities.gris:
            rules += 1
        if authorities.notes:
            notes += 1
        own = code[:4]
        if any(h[:4] != own for h in authorities.headings):
            competing += 1
    return {"n": total, "names_a_rule": rules, "names_a_note": notes,
            "names_a_competing_heading": competing}


def printable(text: str) -> str:
    """Make a description safe for this console.

    The corpus carries 9,350 en dashes and characters like U+2011, and a
    Windows console on cp1252 raises UnicodeEncodeError on them. The report
    is already written by the time these lines print, but an exception here
    still exits non-zero, which reads as a failed ingest when nothing about
    the data is wrong. Display only - never applied to what is stored.
    """
    encoding = sys.stdout.encoding or "utf-8"
    return text.encode(encoding, errors="replace").decode(encoding)


def share(part: int, whole: int) -> str:
    """A count with its denominator, and never rounded up to a flat 100%."""
    if not whole:
        return "0/0"
    fraction = part / whole
    if part != whole and fraction > 0.9995:
        return f"{part}/{whole} (>99.9%)"
    return f"{part}/{whole} ({fraction:.1%})"


def main() -> int:
    parser = argparse.ArgumentParser(description="fetch and check the UK ATaR set")
    parser.add_argument("--verify", action="store_true",
                        help="fail if the endpoint no longer serves what is pinned")
    parser.add_argument("--force", action="store_true",
                        help="re-download even if the file is already on disk")
    parser.add_argument("--sample", type=int, default=10,
                        help="how many references to print for hand-checking")
    arguments = parser.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / MIRROR_ASSET

    # ``--verify`` re-downloads, because the question it is asked is whether
    # what the endpoint serves has moved. Checking only the local copy would
    # answer "matches" forever on a warm machine while a clean checkout of
    # the same commit said "MOVED" - two machines, same command, opposite
    # answers, and the reassuring one wrong. GitHub allows a release asset to
    # be replaced in place without a new tag, so this is reachable.
    if arguments.force or arguments.verify or not path.exists():
        print(f"downloading {MIRROR_ASSET} from {MIRROR_REPO} {MIRROR_TAG} ...",
              flush=True)
        request = urllib.request.Request(  # noqa: S310
            MIRROR_URL, headers={"User-Agent": "hsclass-fetch"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            path.write_bytes(response.read())
    checksum = sha256_of(path)
    size = path.stat().st_size
    print(f"{MIRROR_ASSET}  {size / 1e6:.2f} MB  sha256 {checksum[:16]}...")

    if arguments.verify:
        if not MANIFEST.exists():
            print("no manifest to verify against; run without --verify first")
            return 1
        pinned = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = pinned["files"][MIRROR_ASSET]["sha256"]
        if expected != checksum:
            print(f"MOVED: manifest pins {expected[:16]}... but the endpoint "
                  f"now serves {checksum[:16]}...")
            print("accuracy measured on one eval set is not comparable with "
                  "another, so this fails rather than continuing.")
            return 1
        print("the endpoint still serves what the manifest pins.")
        return 0

    # --------------------------------------------------------------- 1: parse
    rulings, dropped = load_atar(path)
    print(f"\n{len(rulings)} rulings parsed; dropped {dict(dropped)}")

    settings = get_settings()
    revision = settings.require_revision()
    tree = build_from_export(
        load_export(settings.processed_dir / "pdf-rows.json"), revision
    )

    national = [r for r in rulings if r.chapter in NON_HS_CHAPTERS]
    scoreable = [r for r in rulings if r.chapter not in NON_HS_CHAPTERS]

    # ------------------------------------------------- 2: are the codes real?
    hs_six = prefixes_in_tree(tree, 6)
    unmatched = [r for r in scoreable if r.six not in hs_six]
    matched = len(scoreable) - len(unmatched)
    print(f"\n{len(hs_six)} distinct six-digit prefixes in {revision}")
    print(f"six-digit prefixes present in the HTS tree: "
          f"{share(matched, len(scoreable))}")
    print(f"  {len(national)} rulings in national chapters "
          f"{'/'.join(sorted(NON_HS_CHAPTERS))}, excluded from the rate")
    if unmatched:
        print(f"  {len(unmatched)} unmatched; read rather than assumed:")
        for ruling in unmatched[:8]:
            print(f"    {ruling.reference:>12}  {ruling.code:<12} "
                  f"{printable(ruling.description[:58])}")
    worst_chapters = Counter(r.chapter for r in unmatched).most_common(5)

    # ----------------------------------------- 3: how deep is it comparable?
    atlas_test_path = ATLAS_DIR / "test.jsonl"
    atlas_test = load_split(atlas_test_path)[0] if atlas_test_path.exists() else []
    comparability: dict[str, dict[str, object]] = {}
    print("\nhow deep the two sets are comparable at all:")
    print(f"  {'':9}{'ATaR':>20}{'ATLAS test':>20}")
    for width in (6, 8, 10):
        present = prefixes_in_tree(tree, width)
        ours = [r.code for r in scoreable if len(r.code) >= width]
        theirs = [e.code for e in atlas_test if len(e.code) >= width]
        ours_hit = sum(1 for c in ours if c[:width] in present)
        theirs_hit = sum(1 for c in theirs if c[:width] in present)
        comparability[f"{width}_digit"] = {
            "atar_present": ours_hit, "atar_of": len(ours),
            "atlas_test_present": theirs_hit, "atlas_test_of": len(theirs),
        }
        print(f"  {width:>2} digit{share(ours_hit, len(ours)):>20}"
              f"{share(theirs_hit, len(theirs)):>20}")
    print("  A UK code is CN8 plus two national digits and a US code is HS6 "
          "plus two plus a")
    print("  statistical suffix: identical to six digits by treaty, divergent "
          "after it by")
    print("  construction. ONLY THE SIX-DIGIT CLAIM IS SCOREABLE ON THIS SET. "
          "A ten-digit")
    print("  number measured here would look like a failed generalisation and "
          "would not be one.")

    # -------------------------- 4: the oracle, same grammar on both corpora
    atar_oracle = oracle_coverage((r.justification, r.code) for r in scoreable)
    atlas_train_path = ATLAS_DIR / "train.jsonl"
    atlas_oracle = None
    if atlas_train_path.exists():
        atlas_train, _ = load_split(atlas_train_path)
        atlas_oracle = oracle_coverage((e.reasoning, e.code) for e in atlas_train)
    print("\njudgement oracle, both corpora read by hsclass.eval.explanation:")
    print(f"  {'':13}{'n':>7}{'a rule':>20}{'a note':>20}{'a rival heading':>20}")
    for name, cover in (("ATaR", atar_oracle), ("ATLAS train", atlas_oracle)):
        if cover is None:
            continue
        print(f"  {name:13}{cover['n']:>7}"
              f"{share(cover['names_a_rule'], cover['n']):>20}"
              f"{share(cover['names_a_note'], cover['n']):>20}"
              f"{share(cover['names_a_competing_heading'], cover['n']):>20}")
    print("  ATaR is verbatim from the issuing officer; ATLAS is derived - "
          "rewritten for")
    print("  fine-tuning - so they are not equally authoritative even where "
          "they agree.")
    print("  Note the direction of the last column: it does not favour ATaR.")

    rule_counts = Counter(rule for r in scoreable for rule in r.girs())
    named = ", ".join(f"GIR {name} x{count}"
                      for name, count in rule_counts.most_common(8))
    print(f"\n  most-named rules: {named}")

    # ----------------------------------------------- 5: what else differs
    atar_lengths = [len(r.description) for r in scoreable]
    atlas_lengths = [len(e.description) for e in atlas_test]
    atar_median = statistics.median(atar_lengths) if atar_lengths else 0.0
    atlas_median = statistics.median(atlas_lengths) if atlas_lengths else 0.0
    atar_chapters = {r.chapter for r in scoreable}
    atlas_chapters = {e.code[:2] for e in atlas_test}
    atar_six = {r.six for r in scoreable}
    atlas_six = {e.code[:6] for e in atlas_test}
    kin = families(scoreable)

    print("\nthe confounds this set brings with it:")
    print(f"  description length   ATaR median {atar_median:.0f} chars vs "
          f"ATLAS test {atlas_median:.0f} - ATaR is "
          f"{atar_median / max(atlas_median, 1):.1f}x LONGER")
    print(f"  label-space breadth  ATaR {len(atar_chapters)} chapters / "
          f"{len(atar_six)} six-digit codes vs ATLAS test "
          f"{len(atlas_chapters)} / {len(atlas_six)}")
    print(f"  product families     {kin['rulings_sharing_a_60_char_prefix']} "
          f"rulings share a 60-character opening with another, "
          f"{kin['rulings_sharing_an_exact_text']} share a description "
          f"exactly; largest family {kin['largest_family']}")
    print("  So an ATaR-vs-ATLAS accuracy gap conflates a different authority "
          "with longer")
    print("  input and a wider label space, and a sample drawn here is less "
          "independent than")
    print("  its n suggests. A generalisation claim needs a truncated, "
          "length-matched arm.")

    lengths = Counter(len(r.code) for r in rulings)
    summary = {
        "mirror": {"repo": MIRROR_REPO, "tag": MIRROR_TAG, "url": MIRROR_URL},
        "licence": LICENCE,
        "authoritative_record": OFFICIAL_SERVICE,
        "revision_checked_against": revision,
        "rulings_parsed": len(rulings),
        "dropped": dict(dropped),
        "national_chapter_rulings": len(national),
        "scoreable": len(scoreable),
        "six_digit_in_hts": matched,
        "six_digit_match_rate": matched / max(len(scoreable), 1),
        "six_digit_unmatched": len(unmatched),
        "unmatched_by_chapter": dict(worst_chapters),
        "unmatched_examples": [
            {"reference": r.reference, "code": r.code,
             "description": r.description[:200]}
            for r in unmatched[:20]
        ],
        "unmatched_are_hmrc_data_not_parse_errors": (
            "Both were queried against the official service and HMRC "
            "publishes the same codes verbatim, with descriptions matching "
            "the mirror. 3203.12 does not exist - heading 3203 has only "
            "3203.00 - and the goods are an acid dye, which is 3204.12, the "
            "heading the ruling's own justification names. There is no HS "
            "3923.20 at all; a 30ml bottle is 3923.30."
        ),
        "comparability_by_depth": comparability,
        "only_six_digits_is_scoreable": (
            "A UK commodity code is CN8 plus two national digits; a US code "
            "is HS6 plus two plus a statistical suffix. The two are "
            "identical to six digits by treaty and diverge after it by "
            "construction, so an eight- or ten-digit accuracy measured on "
            "this set is bounded by nomenclature, not by the system. Report "
            "six digits only, and say why."
        ),
        "code_digit_lengths": dict(sorted(lengths.items())),
        "distinct_six_digit_codes": len(atar_six),
        "distinct_chapters": len(atar_chapters),
        "judgement_oracle": {
            "grammar": "hsclass.eval.explanation.authorities_in",
            "atar": atar_oracle,
            "atlas_train": atlas_oracle,
            "atar_is_verbatim": True,
            "atlas_is_derived": True,
            "measured_not_quoted": (
                "CLAUDE.md records 1677 GRI / 608 Note / 2789 competing "
                "heading for ATLAS. Those do not reproduce under the "
                "project's own grammar and are not used here; the figures "
                "above were measured in this run, both corpora read the "
                "same way."
            ),
            "rule_frequency": dict(rule_counts.most_common()),
        },
        "confounds": {
            "description_length": {
                "atar_median_chars": atar_median,
                "atlas_test_median_chars": atlas_median,
                "atar_is_longer_by": atar_median / max(atlas_median, 1),
            },
            "label_space": {
                "atar_chapters": len(atar_chapters),
                "atar_six_digit_codes": len(atar_six),
                "atlas_test_chapters": len(atlas_chapters),
                "atlas_test_six_digit_codes": len(atlas_six),
            },
            "product_families": kin,
            "verdict": (
                "Three differences, not one. Comparing accuracy between the "
                "sets conflates issuing authority with input length and "
                "label-space breadth, and duplicate families make a sample "
                "less independent than its n suggests."
            ),
        },
        "not_established_here": (
            "that the mirror is faithful to GOV.UK. The sha256 pins what the "
            "endpoint serves and the six-digit check catches a corrupted "
            "code, but neither detects rulings dropped or altered upstream. "
            "scripts/verify_atar.py asks the authority directly."
        ),
    }

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "dataset": "UK Advance Tariff Rulings",
        "licence": LICENCE,
        "authoritative_record": OFFICIAL_SERVICE,
        "mirror": {"repo": MIRROR_REPO, "tag": MIRROR_TAG},
        "files": {MIRROR_ASSET: {
            "source": MIRROR_URL, "bytes": size, "sha256": checksum,
        }},
        "contents": {
            "rulings_parsed": len(rulings),
            "scoreable": len(scoreable),
            "six_digit_match_rate": matched / max(len(scoreable), 1),
            "scoreable_depth": "six digits only",
        },
    }, indent=2) + "\n", encoding="utf-8")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------- what a human has to check by hand
    if arguments.sample > 0:
        picks = random.Random(SEED).sample(
            scoreable, min(arguments.sample, len(scoreable))
        )
        print(f"\nspot-check these against the official service (seed {SEED}, "
              f"distinct from verify_atar.py's, so these are observations it "
              f"has not already made):")
        for ruling in picks:
            print(f"  {ruling.reference:>12}  {ruling.code:<12} "
                  f"{printable(ruling.description[:56])}")

    print(f"\nwrote {MANIFEST.name} and {REPORT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
