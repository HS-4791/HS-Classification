"""The ATaR loader, and the reasoning text it reads rules out of."""

from __future__ import annotations

import csv

import pytest

from hsclass.data.atar import COLUMNS, Ruling, load_atar

JUSTIFICATION = (
    "Classification has been determined in accordance with the following:- "
    "GIR 1 - Has been used to classify this product by the terms of heading "
    "1901 - Malt extract. GIR 5 B - Has been used to identify the type of "
    "packaging. GIR 6 - Has been used to classify the goods to subheading "
    "level 190190. Also classified in accordance with: Chapter Notes 2 to "
    "chapter 19."
)


def write_csv(path, rows, header=COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def row(reference="600000001", code="1901909990", description="A dessert mix.",
        justification=JUSTIFICATION, keywords="CORNFLOUR",
        start="2026-12-04", end="2029-12-03"):
    return [reference, code, start, end, description, keywords, justification]


def test_a_well_formed_row_becomes_a_ruling(tmp_path):
    rulings, dropped = load_atar(write_csv(tmp_path / "a.csv", [row()]))
    assert dropped == {"no_code": 0, "short_code": 0, "no_description": 0,
                       "duplicate": 0}
    assert len(rulings) == 1
    ruling = rulings[0]
    assert ruling.code == "1901909990"
    assert ruling.six == "190190"
    assert ruling.chapter == "19"


def test_a_dotted_code_keeps_only_its_digits(tmp_path):
    rulings, _ = load_atar(write_csv(tmp_path / "a.csv", [row(code="1901.90.99.90")]))
    assert rulings[0].code == "1901909990"


def test_a_renamed_or_reordered_column_is_refused(tmp_path):
    # A mirror that reorders columns shifts every field by one and still
    # parses, so this must fail loudly rather than produce plausible rubbish.
    shuffled = ("CommodityCode", "Reference") + COLUMNS[2:]
    path = write_csv(tmp_path / "a.csv", [row()], header=shuffled)
    with pytest.raises(ValueError, match="columns have changed"):
        load_atar(path)


def test_rows_that_cannot_be_scored_are_dropped_and_counted(tmp_path):
    rows = [
        row(reference="1", code=""),            # no code at all
        row(reference="2", code="1901"),        # four digits: not scoreable at six
        row(reference="3", description="  "),   # nothing for retrieval to read
        row(reference="4"),                     # the only keeper
    ]
    rulings, dropped = load_atar(write_csv(tmp_path / "a.csv", rows))
    assert [r.reference for r in rulings] == ["4"]
    assert dropped == {"no_code": 1, "short_code": 1, "no_description": 1,
                       "duplicate": 0}


def test_a_repeated_reference_is_kept_once(tmp_path):
    rows = [row(reference="600000001"), row(reference="600000001")]
    rulings, dropped = load_atar(write_csv(tmp_path / "a.csv", rows))
    assert len(rulings) == 1
    assert dropped["duplicate"] == 1


def test_a_six_digit_code_is_kept_because_six_is_the_primary_claim(tmp_path):
    rulings, dropped = load_atar(write_csv(tmp_path / "a.csv", [row(code="190190")]))
    assert len(rulings) == 1
    assert dropped["short_code"] == 0
    assert rulings[0].six == "190190"


def test_newlines_and_commas_inside_a_quoted_field_survive(tmp_path):
    messy = "Line one, with a comma.\nLine two.\n\nLine four."
    rulings, _ = load_atar(write_csv(tmp_path / "a.csv", [row(description=messy)]))
    assert rulings[0].description == messy


# --------------------------------------------------------------- the oracle

def ruling(justification):
    return Ruling(reference="r", code="1901909990", description="d",
                  justification=justification, keywords="", start="", end="")


def test_the_rules_the_officer_named_are_read_in_order():
    assert ruling(JUSTIFICATION).girs() == ["1", "5(b)", "6"]


def test_a_bracketed_subrule_is_read():
    assert ruling("GIR 3(b) decided it").girs() == ["3(b)"]
    assert ruling("GIR 3 (c) decided it").girs() == ["3(c)"]


def test_a_rule_is_not_invented_from_the_next_word():
    # Without a boundary guard the optional letter group eats the first
    # letter of an ordinary word, and the oracle reports a subrule the
    # officer never cited.
    assert ruling("GIR 1 because the goods are toys").girs() == ["1"]
    assert ruling("GIR 6 applies here").girs() == ["6"]
    assert ruling("GIR 1 covers this").girs() == ["1"]


def test_a_rule_named_twice_is_listed_once():
    assert ruling("GIR 1 ... and again GIR 1 ...").girs() == ["1"]


def test_no_reasoning_means_no_rules_rather_than_a_guess():
    assert ruling("").girs() == []
    assert ruling("Classified by the terms of the heading.").girs() == []


def test_a_note_keeps_its_instrument_rather_than_a_bare_number():
    # A chapter note, a section note, a subheading note and an Additional
    # U.S. note can all be "Note 2", and none of them is the others.
    assert ruling(JUSTIFICATION).notes() == ["Note 2"]
    assert ruling("Chapter 61 Note 5 applies").notes() == ["Chapter 61 Note 5"]
    assert ruling("Additional U.S. Note 4 applies").notes() == [
        "Additional U.S. Note 4"
    ]


def test_the_plural_hmrc_actually_writes_is_read():
    # "Chapter Notes 2 to chapter 19" is the dominant form in this corpus,
    # and a singular-only pattern found a note in none of them.
    assert ruling("Chapter Notes 2 to chapter 19").notes() == ["Note 2"]


def test_wco_explanatory_notes_are_not_counted_as_binding():
    # Explanatory Notes are guidance, not binding notes, and under the
    # plural "Explanatory Notes 2002" would otherwise parse as Note 2002 -
    # a provision number that does not exist.
    assert ruling("Harmonised System Explanatory Notes 2002").notes() == []
    assert ruling("Explanatory Notes to heading 1901").notes() == []


def test_a_note_with_no_number_is_not_counted():
    assert ruling("classified by the section and chapter notes").notes() == []


def test_a_heading_named_with_punctuation_is_still_a_heading():
    # HMRC punctuates the lead-in; whitespace-only missed these entirely.
    assert ruling("considered heading-7326").headings() == ["7326"]
    assert ruling("considered heading: 9603").headings() == ["9603"]
    assert ruling("considered Heading - 5603").headings() == ["5603"]
    assert ruling("considered heading – 9506").headings() == ["9506"]


def test_the_heading_a_ruling_landed_on_is_not_a_competing_heading():
    # Nearly every ruling recites its own heading in its GIR 1 sentence, so
    # "names a heading" is boilerplate; a heading weighed and rejected is not.
    decided = Ruling(reference="r", code="1901909990", description="d",
                     justification="GIR 1 - by the terms of heading 1901. "
                                   "Heading 2106 was considered.",
                     keywords="", start="", end="")
    assert decided.headings() == ["1901", "2106"]
    assert decided.competing_headings() == ["2106"]
