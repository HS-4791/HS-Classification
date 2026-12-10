"""Check the ATaR mirror against the authority that issued the rulings.

``fetch_atar.py`` pins a SHA-256 and checks that every six-digit prefix is a
real HS subheading. Neither of those can detect the failure that would matter
most: a mirror that quietly alters or drops rulings upstream. A checksum only
proves the bytes have not changed since *we* fetched them, and a code can be
wrong while remaining structurally valid.

So this asks the issuing authority. For a seeded sample of references it
fetches the GOV.UK Search for Advance Tariff Rulings service and compares
what HMRC publishes against what the mirror says:

* is the reference published at all,
* does the commodity code match to all ten digits,
* does the goods description match once whitespace is normalised - this is
  the field retrieval actually reads, so a truncated description would
  silently weaken every number measured on this set.

**Scope, stated honestly.** This samples. It does not verify 6,197 rulings,
and it cannot detect a ruling the mirror omitted entirely, because it looks up
only references the mirror already contains. Omissions are bounded separately
by comparing the published total against the mirror's row count, which
``--count`` reports.

A sample is deliberate rather than lazy: HMRC publishes this as a search
service for human beings, not as a bulk API, and fetching every ruling to
check a mirror would be an unreasonable load on it. Requests are made one at
a time with a delay.

Usage::

    python -u scripts/verify_atar.py                # 25 references
    python -u scripts/verify_atar.py --sample 60
    python -u scripts/verify_atar.py --count        # totals only
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hsclass.data.atar import Ruling, load_atar  # noqa: E402

SEARCH = "https://www.tax.service.gov.uk/search-for-advance-tariff-rulings/search"
CSV = ROOT / "data" / "raw" / "atar" / "atar.csv"
REPORT = ROOT / "reports" / "atar-provenance.json"

#: A generic client name. The service is public and the project's identity is
#: not its business.
USER_AGENT = "hsclass-provenance-check"
PAUSE_SECONDS = 1.0
SEED = 20261210

TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
TOTAL_RE = re.compile(r"of\s+([\d,]+)\s+results", re.I)


def visible_text(markup: str) -> str:
    """Strip markup to text, keeping block boundaries as single spaces."""
    without_script = re.sub(
        r"<(script|style)\b.*?</\1>", " ", markup, flags=re.S | re.I
    )
    return html.unescape(TAG_RE.sub(" ", without_script))


def normalise(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip().casefold()


def fetch(reference: str) -> str:
    url = f"{SEARCH}?{urllib.parse.urlencode({'query': reference})}"
    request = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return response.read().decode("utf-8", errors="replace")


def published_total(markup: str) -> int | None:
    match = TOTAL_RE.search(normalise(visible_text(markup)).replace(",", ""))
    if match:
        return int(match.group(1))
    match = TOTAL_RE.search(visible_text(markup))
    return int(match.group(1).replace(",", "")) if match else None


def official_record(markup: str, reference: str) -> tuple[str | None, str | None]:
    """The commodity code and description HMRC shows for this reference."""
    text = WHITESPACE_RE.sub(" ", visible_text(markup))
    anchor = text.find(f"Ruling reference {reference}")
    if anchor < 0:
        return None, None
    block = text[anchor : anchor + 6000]
    # ``{6,10}``, not ``{8,10}``: one ruling in the set carries a six-digit
    # code, and the narrower form read it as absent, reporting MISMATCH and
    # a non-zero exit while HMRC agreed with the mirror exactly.
    code = re.search(r"Commodity code\s*([0-9]{6,10})", block)
    described = re.search(r"Description\s*(.*?)\s*Keywords", block)
    return (
        code.group(1) if code else None,
        described.group(1) if described else None,
    )


def compare(ruling: Ruling, markup: str) -> dict[str, object]:
    code, description = official_record(markup, ruling.reference)
    if code is None and description is None:
        return {"reference": ruling.reference, "published": False}
    return {
        "reference": ruling.reference,
        "published": True,
        "code_matches": code == ruling.code,
        "mirror_code": ruling.code,
        "official_code": code,
        "description_matches": (
            description is not None
            and normalise(description) == normalise(ruling.description)
        ),
        "official_description_chars": len(description or ""),
        "mirror_description_chars": len(ruling.description),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="check the ATaR mirror upstream")
    parser.add_argument("--sample", type=int, default=25)
    parser.add_argument("--count", action="store_true",
                        help="only compare the published total with the mirror")
    arguments = parser.parse_args()

    if not CSV.exists():
        print(f"no {CSV.name}; run scripts/fetch_atar.py first")
        return 1
    rulings, _ = load_atar(CSV)
    latest = max((r.start for r in rulings if r.start), default="")

    # ------------------------------------------------- how many are published
    try:
        landing = fetch("")
    except urllib.error.URLError as error:
        print(f"could not reach the service: {error}")
        return 1
    total = published_total(landing)
    missing = None if total is None else total - len(rulings)
    print(f"published on the service : {total}")
    print(f"rows in the mirror       : {len(rulings)}")
    if missing is not None:
        print(f"difference               : {missing}")
        print(f"newest start date in the mirror: {latest}")
        print("  A positive difference is expected: the mirror is a dated "
              "snapshot and HMRC keeps issuing rulings. It is only evidence "
              "of recency, not proof of completeness - this script cannot "
              "look up a ruling the mirror never contained.")
    if arguments.count:
        return 0

    # --------------------------------------------- do the records agree
    picks = random.Random(SEED).sample(rulings, min(arguments.sample, len(rulings)))
    print(f"\nchecking {len(picks)} references against HMRC "
          f"(seed {SEED}, {PAUSE_SECONDS}s apart) ...", flush=True)
    checks: list[dict[str, object]] = []
    for position, ruling in enumerate(picks, start=1):
        result: dict[str, object]
        try:
            result = compare(ruling, fetch(ruling.reference))
        except urllib.error.URLError as error:
            result = {"reference": ruling.reference, "error": str(error)}
        checks.append(result)
        flag = (
            "ERROR" if "error" in result
            else "not published" if not result["published"]
            else "ok" if result["code_matches"] and result["description_matches"]
            else "MISMATCH"
        )
        print(f"  {position:>3}/{len(picks)}  {ruling.reference}  {flag}", flush=True)
        if position < len(picks):
            time.sleep(PAUSE_SECONDS)

    answered = [c for c in checks if "error" not in c]
    present = [c for c in answered if c["published"]]
    code_ok = [c for c in present if c["code_matches"]]
    text_ok = [c for c in present if c["description_matches"]]
    print(f"\npublished            {len(present)}/{len(answered)}")
    print(f"commodity code match {len(code_ok)}/{len(present)}")
    print(f"description match    {len(text_ok)}/{len(present)}")
    for check in present:
        if not check["code_matches"]:
            print(f"  code differs {check['reference']}: mirror "
                  f"{check['mirror_code']} vs HMRC {check['official_code']}")
        elif not check["description_matches"]:
            print(f"  text differs {check['reference']}: "
                  f"{check['mirror_description_chars']} chars in the mirror vs "
                  f"{check['official_description_chars']} at HMRC")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "service": SEARCH,
        "seed": SEED,
        "published_total": total,
        "mirror_rows": len(rulings),
        "difference": missing,
        "newest_start_in_mirror": latest,
        "sampled": len(picks),
        "answered": len(answered),
        "published": len(present),
        "code_matches": len(code_ok),
        "description_matches": len(text_ok),
        "checks": checks,
        "cannot_detect": "a ruling the mirror omitted entirely, since only "
                         "references the mirror contains are looked up",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {REPORT.name}")
    # The description has to be in this condition, not only in the report.
    # It is the field retrieval reads, and the failure it guards against -
    # HMRC showing a truncated snippet instead of the full text - leaves
    # every commodity code matching. Without it the script printed
    # "description match 0/25" and still exited 0, so anything using the
    # exit status as a gate recorded a pass.
    clean = len(code_ok) == len(text_ok) == len(present) == len(answered)
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
