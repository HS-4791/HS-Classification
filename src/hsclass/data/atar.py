"""UK Advance Tariff Rulings: an independent ruling set, in English.

Every accuracy number in this project rests on 160 cases drawn from the ATLAS
set of CBP rulings - the same corpus one of the two retrieval routes searches.
"Works on any data" is the central claim and has had no evidence at all. This
module supplies the first independent test of it.

**Why the UK and not the EU.** EU BTI was the obvious candidate and does not
work: the Commission stores each decision in the language of the issuing
authority with no translation field, so an EBTI eval would mix twenty-odd
languages and conflate two different questions - whether the architecture
generalises, and whether an English encoder can read German. UK ATaR is in
English, issued by a different authority against its own tariff, and the
first six digits are still the HS. Six digits is this project's primary claim
precisely because they are internationally identical.

**Two things this gives that ATLAS cannot.**

* An accuracy number on rulings no part of the system has ever seen, from an
  authority whose drafting conventions differ.
* A **verbatim** judgement oracle. ``Justification`` is HMRC's own text and
  names the rules it applied and the level each resolved at::

      GIR 1 - Has been used to classify this product by the terms of heading
      1901 ... GIR 6 - Has been used to classify the goods to subheading
      level 190190 ... Also classified in accordance with: Chapter Notes 2 to
      chapter 19.

  CLAUDE.md records the ATLAS reasoning as a **derived** oracle, because it
  "reads as rewritten for fine-tuning rather than verbatim from the ruling
  letter". This is not derived. It is what the issuing officer wrote.

**Provenance, stated plainly.** HMRC publishes no bulk export. The CSV comes
from a third-party mirror that scrapes the GOV.UK search service, under the
Open Government Licence. That makes the mirror a *source of unknown
fidelity*, so ``scripts/fetch_atar.py`` pins its SHA-256 and checks every
ruling's six-digit prefix against the HTS tree, and references are
spot-checked against the official service before any number is published. The
authoritative record for any single ruling is the GOV.UK page, never this
file.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from hsclass.eval.explanation import Authorities, authorities_in

#: The mirror and the tag this project is pinned to. A tag rather than
#: "latest": rulings expire and are withdrawn, so an unpinned fetch would
#: quietly change the eval set between runs, and accuracy measured on one set
#: is not comparable with another.
MIRROR_REPO = "rousseauxy/taric-opendata"
MIRROR_TAG = "atar-2026-12"
MIRROR_ASSET = "atar.csv"
MIRROR_URL = (
    f"https://github.com/{MIRROR_REPO}/releases/download/{MIRROR_TAG}/{MIRROR_ASSET}"
)

#: Where a single ruling can be checked by hand. The mirror is not the
#: authority and this is. Note the host: the service runs on
#: ``tax.service.gov.uk``, and the bare ``gov.uk`` path of the same name
#: 404s, so this is the address to quote and the one ``verify_atar.py``
#: queries. It takes ``?query=<reference>``.
OFFICIAL_SERVICE = (
    "https://www.tax.service.gov.uk/search-for-advance-tariff-rulings/search"
)
LICENCE = "Open Government Licence v3.0"

#: The columns the mirror publishes, in order. Checked on load rather than
#: assumed: a mirror that silently adds or reorders a column would otherwise
#: shift every field by one and still parse.
COLUMNS = (
    "Reference", "CommodityCode", "StartDate", "EndDate",
    "Description", "Keywords", "Justification",
)

#: The reasoning is read with the project's **one** authority grammar,
#: ``hsclass.eval.explanation``, rather than a second set of patterns here.
#:
#: That module is what week 4 scores explanations with, so a private grammar
#: in this file would be a vocabulary the scorer cannot read: measured, the
#: two disagreed on 6,196 of 6,197 rulings, because HMRC writes "GIR" where
#: CBP writes "GRI" and the shared grammar had never seen the UK spelling.
#: Rather than translate between them, the UK spelling was added there. A
#: loose local pattern also read "Chapter Notes 95 note 4" as notes 95 and 4,
#: and counted WCO Explanatory Notes as binding ones; the shared grammar
#: declines both.


def digits(code: str) -> str:
    return "".join(ch for ch in code if ch.isdigit())


@dataclass(frozen=True)
class Ruling:
    """One Advance Tariff Ruling."""

    reference: str
    code: str
    description: str
    justification: str
    keywords: str
    start: str
    end: str

    @property
    def six(self) -> str:
        return self.code[:6]

    @property
    def chapter(self) -> str:
        return self.code[:2]

    def authorities(self) -> Authorities:
        """The rules, notes and headings the officer's own text names."""
        return authorities_in(self.justification)

    def girs(self) -> list[str]:
        """The rules named, in this project's vocabulary: "1", "3(b)"."""
        return sorted(self.authorities().gris)

    def notes(self) -> list[str]:
        """Notes named, keeping the instrument: "Chapter 61 Note 5".

        A bare number would merge four different instruments - a chapter
        note, a section note, a subheading note and an Additional U.S. note
        can all be "Note 2" and none of them is the others.
        """
        return sorted(self.authorities().notes)

    def headings(self) -> list[str]:
        """Every heading-or-deeper code the reasoning names."""
        return sorted(self.authorities().headings)

    def competing_headings(self) -> list[str]:
        """Headings named *other than* the one this ruling landed on.

        This is the quantity worth counting, and it is not the same as
        "names a heading". Almost every ruling recites the heading it chose
        in its GIR 1 sentence - "GIR 1 ... by the terms of heading 1901" -
        so "names a heading" is near-100% boilerplate. A heading the officer
        weighed and rejected is the thing an engine can be scored against.
        """
        own = self.code[:4]
        return [h for h in self.headings() if h[:4] != own]


def load_atar(path: Path | str) -> tuple[list[Ruling], dict[str, int]]:
    """Parse the mirror's CSV, reporting what was dropped and why.

    Rows are dropped rather than repaired, and every reason is counted, so a
    mirror that degrades shows up as a moving drop count instead of as a
    quietly smaller eval set.
    """
    # Long justification fields run to several thousand characters and the
    # csv module refuses them at its default limit.
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    rulings: list[Ruling] = []
    dropped = {"no_code": 0, "short_code": 0, "no_description": 0, "duplicate": 0}
    seen: set[str] = set()

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if header != COLUMNS:
            raise ValueError(
                f"the mirror's columns have changed: expected {COLUMNS}, got {header}"
            )
        for row in reader:
            code = digits(row.get("CommodityCode") or "")
            description = (row.get("Description") or "").strip()
            reference = (row.get("Reference") or "").strip()
            if not code:
                dropped["no_code"] += 1
                continue
            if len(code) < 6:
                # Nothing below six digits can be scored against the HS.
                dropped["short_code"] += 1
                continue
            if not description:
                dropped["no_description"] += 1
                continue
            if reference and reference in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(reference)
            rulings.append(Ruling(
                reference=reference,
                code=code,
                description=description,
                justification=(row.get("Justification") or "").strip(),
                keywords=(row.get("Keywords") or "").strip(),
                start=(row.get("StartDate") or "").strip(),
                end=(row.get("EndDate") or "").strip(),
            ))
    return rulings, dropped
