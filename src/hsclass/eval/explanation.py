"""Score the reasoning, not just the code.

A classifier can produce the right code by the wrong route: retrieval ranks
one candidate, the engine resolves at GRI 1, the answer matches the gold, and
the ruling says the case was actually decided under GRI 3(b) on essential
character. Accuracy cannot tell those apart, and a rule engine that is right
by accident is the failure the whole architecture exists to prevent.

The rulings make this checkable. Each carries the officer's reasoning, and
that text names the rules applied: 970 of 18,253 name a GRI, and **703 name
something beyond GRI 1** - the slice where the case needed more than the
terms of the heading.

Agreement on GRI 1 alone is not evidence. It is recited as boilerplate -
"According to GRI 1, classification is determined based on the terms of the
headings and any relevant section and chapter notes" - in 404 rulings, so a
system that always answered "GRI 1" would score well on it while knowing
nothing. The discriminating slice is the only one reported as a headline.

**This is a derived oracle, and the distinction matters.** The ATLAS reasoning
reads as rewritten for fine-tuning rather than copied from the ruling letter,
so a disagreement is a signal worth investigating, not proof the engine is
wrong. The authoritative text is the CROSS letter itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from hsclass.eval.metrics import at_digits
from hsclass.pipeline.gri import Decision

#: "GRI 1", "GRI 3(b)", "General Rule of Interpretation (GRI) 2(a)".
#: ``Rules?`` is in the alternation because a rule asserted without the token
#: "GRI" is still a rule asserted: "Under Rule 3(b) the goods take the
#: identity of the dominant component" applies GRI 3(b) and named no
#: authority the first version could see. The risk of the wider form is a
#: "Rule 1" that means something else; the number must still follow
#: immediately, which is what keeps it narrow.
#: ``not_gri`` catches the one thing the wider form gets wrong. An
#: "Additional U.S. Rule of Interpretation 1(c)" is a different instrument
#: from a General Rule, and 1(c) is not even a GRI subparagraph - GRI 1 has
#: none. Matched and then discarded, because Python cannot look behind a
#: variable-width prefix.
#: ``GIRs?`` is in the alternation because the UK writes the same rules as
#: "GIR" - General Interpretative Rules - and HMRC's rulings use that spelling
#: exclusively. Without it this grammar found 0 rules in all 6,197 UK ATaR
#: justifications while the rulings cite a rule in every one of them, so the
#: richest judgement oracle in the project read as empty.
GRI_RE = re.compile(
    r"\b(?P<not_gri>additional\s+u\.?\s?s\.?\s+)?"
    r"(?:GRIs?|GIRs?|(?:general\s+|interpretative\s+|general\s+interpretative\s+)?"
    r"rules?(?:\s+of\s+interpretation)?)"
    r"\s*\)?\s*\(?(?P<num>\d)\)?\s*(?P<letter>\(?[a-c]\)?)?(?![a-z])",
    re.I,
)

#: A note cited with a number - "Additional U.S. Note 4", "Chapter 61 Note 5",
#: "Note 2 to Section XI". A bare "section and chapter notes" is the GRI 1
#: recital and names nothing, so it is deliberately not matched.
#: ``notes?`` takes the plural because HMRC writes "Chapter Notes 2 to
#: chapter 19", and the singular-only form found a note in none of those -
#: reading a corpus that cites a note in half its rulings as citing none.
#:
#: ``not_binding`` is the price of the plural. "Harmonized System Explanatory
#: Notes 2002" is WCO guidance, not a binding note, and under the plural it
#: would parse as "Note 2002" - a provision number that does not exist, in
#: 96 places. It is matched and then discarded, the same trick ``not_gri``
#: uses, because Python cannot look behind a variable-width prefix.
NOTE_RE = re.compile(
    r"\b(?P<not_binding>explanatory\s+)?"
    r"(?:(?P<scope>chapter|section|subheading)\s+(?P<where>\w+)\s+)?"
    r"(?:(?P<us>additional\s+u\.?\s?s\.?)\s+)?"
    r"notes?\s+(?P<number>\d+(?:\([a-zA-Z]+\))*)",
    re.I,
)

#: Rulings write a full code as "7307.91.3000" - four digits, then two, then
#: a four-digit statistical suffix. Allowing only two-digit groups truncates
#: it to "7307.91.30" and the comparison then runs against a code that does
#: not exist.
#: Three alternatives, because a code is written three ways, and the narrow
#: form let two real evasions through once this grammar was put to work as a
#: gate on generated prose rather than only on rulings:
#:
#: 1. after a lead-in word - "heading 6110", "HTS 6109.10.0040";
#: 2. bare but dotted - "the goods fall in 6405.20.6060", which names a code
#:    as plainly as any lead-in does and was invisible to the first version;
#: 3. bare and undotted - "subheading 6109100040". ``\d{4}`` with nothing
#:    anchoring its end matched the first four digits of a ten-digit code and
#:    returned "6110", so a neighbouring statistical suffix read as its own
#:    heading and passed the gate. That is the form this project writes
#:    internally and the form it shows a model, so it was the one that
#:    mattered most.
#:
#: A bare four-digit number is deliberately not a citation: "1345 rows" is
#: not heading 1345. Six, eight and ten digit runs are distinctive enough to
#: stand alone; four digits are not.
#: The separator after the lead-in is a character class, not ``\s+``,
#: because HMRC punctuates it: "heading-7326", "heading: 9603",
#: "Heading - 5603", "heading <en dash> 9506". With whitespace only, 29
#: rulings named a heading this grammar could not see at all, and in 20
#: more it returned an incomplete set - which is worse, because a missing
#: competing heading reads as a heading the officer never considered rather
#: than as nothing.
HEADING_RE = re.compile(
    r"\b(?:(?:sub)?heading|HTSUS|HTS|tariff\s+item)"
    r"[\s:\u2010-\u2015-]+(\d{4}(?:\.\d{2,4})*)(?!\d)"
    r"|\b(\d{4}(?:\.\d{2,4})+)(?!\d)"
    r"|\b(\d{10}|\d{8}|\d{6})(?!\d)",
    re.I,
)

#: The order the rules are applied in. The deciding rule is the furthest the
#: ruling had to go; reaching Rule 3 where Rule 1 answered is itself an error,
#: so "how far did it go" is the comparable quantity.
#: The bare forms are in here deliberately: 103 rulings say "GRI 3" without a
#: letter, and leaving them out made `deciding_rule` fall through to GRI 1 or
#: to nothing at all - so a case the ruling plainly took to Rule 3 was scored
#: as though it had been settled on the terms of the heading.
RULE_ORDER = (
    "1",
    "2", "2(a)", "2(b)",
    "3", "3(a)", "3(b)", "3(c)",
    "4",
    "5", "5(a)", "5(b)",
)

#: GRI 6 governs the choice of subheading once the heading is settled. It is
#: not a step in the 1-to-5 sequence, so it is tracked separately rather than
#: competing with them for "furthest reached".
SUBHEADING_RULE = "6"


@dataclass(frozen=True)
class Authorities:
    """What a piece of reasoning explicitly cites."""

    gris: frozenset[str] = frozenset()
    notes: frozenset[str] = frozenset()
    headings: frozenset[str] = frozenset()

    @property
    def beyond_gri_1(self) -> frozenset[str]:
        """The rules that make a case discriminating to score against."""
        return frozenset(g for g in self.gris if g not in {"1", SUBHEADING_RULE})

    @property
    def deciding_rule(self) -> str | None:
        """How far along the sequence the reasoning had to go."""
        ranked = [g for g in self.gris if g in RULE_ORDER]
        return max(ranked, key=RULE_ORDER.index) if ranked else None


def _normalise_gri(number: str, letter: str | None) -> str:
    """One spelling for a rule, whoever wrote it.

    CBP rulings write "GRI 3(b)" and HMRC writes "GIR 5 B", so the letter
    arrives with or without its brackets. Both have to land on the single
    form ``RULE_ORDER`` uses, or ``deciding_rule`` silently drops a rule it
    does not recognise.
    """
    bare = (letter or "").strip("() ").lower()
    return f"{number}({bare})" if bare else number


def gri_labels(text: str) -> set[str]:
    """Every GRI a piece of text names, in this module's vocabulary.

    One function rather than three copies of the same comprehension: the gate
    in ``pipeline/explain.py`` and the measurement script both need it, and a
    second copy would be free to disagree with this one about what counts.
    """
    return {
        _normalise_gri(m.group("num"), m.group("letter"))
        for m in GRI_RE.finditer(text)
        if not m.group("not_gri")
    }


def authorities_in(reasoning: str) -> Authorities:
    """Read the rules, notes and headings a piece of reasoning names."""
    gris = gri_labels(reasoning)

    notes: set[str] = set()
    for match in NOTE_RE.finditer(reasoning):
        if match.group("not_binding"):
            continue        # WCO Explanatory Notes are guidance, not binding
        scope = match.group("scope")
        where = match.group("where")
        number = match.group("number")
        label = "Additional U.S. Note" if match.group("us") else "Note"
        if scope and where:
            notes.add(f"{scope.title()} {where.upper()} {label} {number}")
        else:
            notes.add(f"{label} {number}")

    headings = {
        (m.group(1) or m.group(2) or m.group(3)).replace(".", "")
        for m in HEADING_RE.finditer(reasoning)
    }
    return Authorities(frozenset(gris), frozenset(notes), frozenset(headings))


@dataclass
class ExplanationScore:
    """How often the engine reached the rule the ruling says decided the case."""

    n: int = 0
    #: Rulings naming a GRI beyond 1 - the only slice worth a headline.
    discriminating: int = 0
    #: Of those, the ones the engine actually answered rather than escalating.
    decided: int = 0
    agreed: int = 0
    #: Right code, wrong route: the class accuracy cannot see.
    right_code_wrong_path: int = 0
    #: Rules the rulings reach that the engine never does.
    unreached: dict[str, int] = field(default_factory=dict)

    @property
    def agreement(self) -> float:
        return self.agreed / self.decided if self.decided else 0.0

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "discriminating": self.discriminating,
            "decided_of_discriminating": self.decided,
            "agreed_on_deciding_rule": self.agreed,
            "agreement": round(self.agreement, 4),
            "right_code_wrong_path": self.right_code_wrong_path,
            "rules_the_engine_never_reaches": dict(
                sorted(self.unreached.items(), key=lambda kv: -kv[1])
            ),
        }

    def to_markdown(self) -> str:
        lines = [
            "# Explanation quality",
            "",
            f"{self.n} cases scored. {self.discriminating} rulings name a GRI beyond 1 -"
            " the slice where agreement means something, since GRI 1 alone is recited"
            " as boilerplate.",
            "",
            "| | |",
            "| --- | ---: |",
            f"| discriminating cases | {self.discriminating} |",
            f"| of those, the engine decided | {self.decided} |",
            f"| agreed on the deciding rule | {self.agreed} |",
            f"| right code by a route the ruling did not use | {self.right_code_wrong_path} |",
        ]
        if self.unreached:
            lines += ["", "## Rules the rulings reach and the engine does not", "",
                      "| rule | rulings |", "| --- | ---: |"]
            for rule, count in sorted(self.unreached.items(), key=lambda kv: -kv[1]):
                lines.append(f"| GRI {rule} | {count} |")
        return "\n".join(lines) + "\n"


def _rules_in_path(decision: Decision) -> set[str]:
    """The GRI numbers the engine recorded, in the oracle's vocabulary."""
    return gri_labels(" ".join(decision.rule_path))


def score_explanations(
    cases: Iterable[tuple[Decision, str, str]], digits: int = 6
) -> ExplanationScore:
    """Compare each decision's rule path against the ruling's own reasoning.

    Takes (decision, gold code, reasoning) and reports how often the engine
    reached the rule the ruling says decided the case - and how often it got
    the code right by a route the ruling never used.
    """
    score = ExplanationScore()
    for decision, gold, reasoning in cases:
        score.n += 1
        cited = authorities_in(reasoning)
        if not cited.beyond_gri_1:
            continue
        score.discriminating += 1

        deciding = cited.deciding_rule
        ours = _rules_in_path(decision)
        if decision.escalated or decision.code is None:
            # The engine declined, so it reached no rule to agree with. The
            # rules it never reaches are what this column is for.
            if deciding:
                score.unreached[deciding] = score.unreached.get(deciding, 0) + 1
            continue

        score.decided += 1
        if deciding and deciding in ours:
            score.agreed += 1
        elif deciding:
            score.unreached[deciding] = score.unreached.get(deciding, 0) + 1
            if at_digits(decision.code, digits) == at_digits(gold, digits):
                score.right_code_wrong_path += 1
    return score
