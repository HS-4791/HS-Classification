"""Export (ruling -> provision) training pairs for fine-tuning, off this machine.

The linear adapter in ``measure_adapter.py`` established the direction: one
384x384 matrix fitted on these pairs takes flat schedule search from 16.88% to
26.88% top-1 at six digits on the leakage-free 160, and moves the depth-50
pool with it. It also established the limit - the gain lands entirely on
subheadings the rulings already cover (0 of 8 where the gold is absent from
the fit, 42 of 130 where it is seen five or more times), because a linear map
of frozen vectors cannot learn anything the encoder did not already encode.

Fine-tuning the encoder is the version with a mechanism for generalising. It
needs gradients, and torch does not load here - Smart App Control, see
CLAUDE.md - so it runs elsewhere and comes back as ONNX. This writes what it
needs.

**The check, stated before running.** The export is correct only if a model
trained on it is comparable to the adapter it has to beat, which means the
pairs must be *the same pairs*:

* the same candidate space: nodes at six digits or deeper, **chapters 98 and
  99 excluded** (3,615 nodes, no test gold among them, and leaving them in
  inflated the adapter's first result by a third);
* the same target rule: the deepest node that exists for the ruling's code,
  measured as a wash against six-digit-first but kept for comparability;
* the same dev split, same seed, so "fit" and "dev" mean what they meant;
* **17,912 pairs, 15,912 fit and 2,000 dev** - these counts are asserted, not
  hoped for, because a silently different export would make the comparison
  meaningless while still producing a plausible number.

Hard negatives are mined rather than left to in-batch sampling, because the
failure is specific and known: the gold heading loses by a median cosine of
0.042 to a median of 7 rivals, and the rivals are *fabrics beating garments* -
a query about an acrylic knitted thing retrieves acrylic knitted fabric and
acrylic polymer. In-batch negatives are mostly unrelated chapters and teach
nothing about that. The negatives here are the provisions the current model
actually ranks above the right one.

Usage: ``python -u scripts/export_finetune_data.py``. A few minutes; writes to
``data/processed/<revision>/finetune-pairs.jsonl``, which is gitignored and
reproducible from this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hsclass.config import get_settings  # noqa: E402
from hsclass.data.atlas import load_split  # noqa: E402
from hsclass.pipeline.traversal import candidates_at_every_level  # noqa: E402
from hsclass.retrieval.index import StaleIndex, VectorIndex  # noqa: E402
from hsclass.schedule.models import build_from_export, load_export  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "data" / "raw" / "atlas"

#: Every constant here is copied from measure_adapter.py on purpose. If one of
#: them drifts the export stops being comparable to the number it has to beat,
#: so they are asserted against the adapter's own report at the end.
SPECIAL_CHAPTERS = ("98", "99")
WIDTHS = (10, 8, 6)
DEV_SIZE = 2000
SEED = 20261205

#: How many mined negatives per ruling. Three is what fits a batch of 16 on a
#: free Colab T4 alongside the in-batch negatives.
NEGATIVES = 3

#: How deep to look for them. Beyond this the "negatives" are unrelated and
#: teach the model nothing it does not already know.
MINE_DEPTH = 20

CHUNK = 512


def say(line: str) -> None:
    sys.stdout.buffer.write((line + "\n").encode("utf-8", "replace"))
    sys.stdout.flush()


def digits(code: str) -> str:
    return "".join(c for c in code if c.isdigit())


def normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def main() -> int:
    settings = get_settings()
    revision = settings.require_revision()

    say(f"revision {revision}")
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
    rows = [
        i for i, c in enumerate(all_codes)
        if len(c) >= 6 and c[:2] not in SPECIAL_CHAPTERS
    ]
    nodes = normalise(np.asarray(index.vectors, dtype=np.float32)[rows])
    node_codes = [all_codes[i] for i in rows]
    node_six = np.array([c[:6] for c in node_codes])
    node_text = [index.candidates[i].text for i in rows]
    by_code = {code: position for position, code in enumerate(node_codes)}
    say(f"  searching {len(nodes)} nodes, {len(set(node_six))} distinct subheadings")

    cache = settings.processed_dir / "precedent-vectors.npy"
    if not cache.exists():
        say(f"no cached ruling vectors at {cache}; run measure_precedent.py --dense first")
        return 1
    train, _ = load_split(ATLAS / "train.jsonl")
    train_vectors = np.load(cache)
    if len(train_vectors) != len(train):
        say(f"cached vectors are {len(train_vectors)} for {len(train)}; rebuild them")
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
    say(f"  {len(pairs)} pairs, {len(train) - len(pairs)} dropped")

    order = np.random.default_rng(SEED).permutation(len(pairs))
    dev_at = {int(i) for i in order[:DEV_SIZE]}
    fit_n = len(pairs) - len(dev_at)

    # The counts the adapter was fitted on. Asserted rather than printed,
    # because an export that quietly differs still produces a number.
    assert len(pairs) == 17912, f"expected 17,912 pairs, got {len(pairs)}"
    assert fit_n == 15912, f"expected 15,912 fit rows, got {fit_n}"
    assert len(dev_at) == DEV_SIZE, f"expected {DEV_SIZE} dev rows, got {len(dev_at)}"
    say(f"  split matches the adapter: {fit_n} fit, {len(dev_at)} dev")

    say(f"\nmining {NEGATIVES} hard negatives each from the top {MINE_DEPTH} ...")
    queries = normalise(train_vectors[[r for r, _ in pairs]])
    golds = np.array([node_six[n] for _, n in pairs])
    mined: list[list[int]] = []
    for start in range(0, len(pairs), CHUNK):
        sims = queries[start : start + CHUNK] @ nodes.T
        near = np.argpartition(-sims, kth=MINE_DEPTH - 1, axis=1)[:, :MINE_DEPTH]
        for offset in range(sims.shape[0]):
            ranked = near[offset][np.argsort(-sims[offset][near[offset]])]
            gold = golds[start + offset]
            # A negative must be a genuinely different subheading. Anything
            # sharing the gold's six digits is a right answer at the width
            # being scored, and training against it would teach the model to
            # reject the thing it is supposed to find.
            wrong = [int(i) for i in ranked if node_six[i] != gold][:NEGATIVES]
            mined.append(wrong)
        if start and start % (CHUNK * 8) == 0:
            say(f"   {start}/{len(pairs)}")

    out = settings.processed_dir / "finetune-pairs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    written = no_negatives = 0
    with out.open("w", encoding="utf-8") as handle:
        for position, (row, target) in enumerate(pairs):
            negatives = mined[position]
            no_negatives += not negatives
            handle.write(json.dumps({
                "anchor": train[row].description,
                "positive": node_text[target],
                "negatives": [node_text[i] for i in negatives],
                "code": str(node_six[target]),
                "split": "dev" if position in dev_at else "fit",
            }, ensure_ascii=False) + "\n")
            written += 1

    # Verify what was written, rather than trusting the loop.
    seen = {"fit": 0, "dev": 0}
    negative_count = 0
    collisions = 0
    with out.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            seen[record["split"]] += 1
            negative_count += len(record["negatives"])
            collisions += any(
                n == record["positive"] for n in record["negatives"]
            )

    say(f"\nwrote {written} records to {out.relative_to(ROOT)}")
    say(f"  {seen['fit']} fit, {seen['dev']} dev")
    say(f"  {negative_count} mined negatives "
        f"({negative_count / written:.2f} per record), "
        f"{no_negatives} records with none")
    say(f"  negatives identical to their own positive: {collisions}")
    say(f"  file size {out.stat().st_size / 1e6:.1f} MB")
    assert seen["fit"] == fit_n and seen["dev"] == DEV_SIZE, "split drifted on write"
    assert collisions == 0, f"{collisions} negatives are the positive they train against"

    # The whole candidate space, so the training run can score itself on the
    # dev slice before anything is brought back. Without this the Colab
    # session is blind: it reports a falling loss, which is not evidence that
    # retrieval improved, and the first real measurement would be a round trip
    # away. The pairs file holds only positives and mined negatives, which is
    # 8,023 of the 25,285 nodes - scoring against those alone would flatter
    # the model by deleting most of what it has to rank against.
    nodes_out = settings.processed_dir / "finetune-nodes.jsonl"
    with nodes_out.open("w", encoding="utf-8") as handle:
        for position in range(len(node_codes)):
            handle.write(json.dumps({
                "code": node_codes[position],
                "six": str(node_six[position]),
                "text": node_text[position],
            }, ensure_ascii=False) + "\n")
    say(f"\nwrote {len(node_codes)} nodes to {nodes_out.relative_to(ROOT)} "
        f"({nodes_out.stat().st_size / 1e6:.1f} MB)")

    say("\nupload BOTH files to Colab, with scripts/finetune_colab.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
