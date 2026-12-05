"""Does the ONNX backend reproduce the embedder the project already uses?

A fine-tuned model comes back from Colab as ONNX, and measuring it needs a
backend fastembed cannot provide, because fastembed serves only models in its
own registry. ``OnnxEmbedder`` is that backend. Before any number is measured
through it, it has to be shown correct - and the project has an oracle for
this that costs nothing: fastembed has already downloaded the base model's
ONNX file, so the new backend can be pointed at *the same file* and its output
compared against ``LocalEmbedder``'s.

**The check, stated before running it.** Loading fastembed's own cached
``model_optimized.onnx`` and ``tokenizer.json`` through ``OnnxEmbedder`` must
give the same vectors as ``LocalEmbedder`` on the same texts:

* cosine similarity >= 0.9999 on every probe, and
* maximum absolute difference at floating-point scale (< 1e-3).

Those thresholds are not tight for a reason. The two paths are not bit-identical
by construction - fastembed does its own batching and may pad differently - so
the test is "same model, same answer", not "same arithmetic". A failure at this
tolerance means a real disagreement: wrong pooling, wrong token type ids, a
missing normalisation.

If this passes, a number measured through ``OnnxEmbedder`` is comparable to the
project's published numbers, which were all measured through ``LocalEmbedder``.
If it fails, nothing measured through it means anything, and the failure says
which of the three things above is wrong.

The probes deliberately include the case the whole fine-tune exists to fix -
``a knit cardigan of acrylic fibre``, where the base model ranks acrylic fabric
and acrylic polymer above the garment heading - plus a long text, to exercise
truncation, and a short one, to exercise padding.

Usage: ``python -u scripts/verify_onnx_embedder.py``. A few seconds.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hsclass.retrieval.embedder import LocalEmbedder, OnnxEmbedder  # noqa: E402

#: fastembed resolves ``BAAI/bge-small-en-v1.5`` to this repository, and keeps
#: it under its own cache rather than the HuggingFace one.
CACHED_REPO = "models--Qdrant--bge-small-en-v1.5-onnx-Q"
MODEL_FILE = "model_optimized.onnx"

COSINE_FLOOR = 0.9999
DIFFERENCE_CEILING = 1e-3

PROBES = [
    "a knit cardigan of acrylic fibre",
    "women's woven cotton trousers, 98% cotton 2% elastane",
    "cotton",
    "Other articles of apparel, knitted or crocheted, of man-made fibres, "
    "for women or girls, containing 23 percent or more by weight of wool or "
    "fine animal hair, not knitted to shape, imported in bulk for retail "
    "packaging after entry, of a kind described in Section XI note 2(A) where "
    "the predominant textile material by weight determines classification",
    "stainless steel kitchen sink",
]


def locate_cached_model() -> Path | None:
    """Find fastembed's cached copy of the base model, without downloading.

    Looks where fastembed actually puts it. If the cache has been cleared the
    check cannot run, and that is reported rather than worked around - a
    download would make this a network test.
    """
    roots = [
        Path(os.environ.get("FASTEMBED_CACHE_PATH", "")) if
        os.environ.get("FASTEMBED_CACHE_PATH") else None,
        Path(os.environ.get("TEMP", "")) / "fastembed_cache" if
        os.environ.get("TEMP") else None,
        Path("/tmp/fastembed_cache"),
    ]
    for root in roots:
        if root is None or not root.is_dir():
            continue
        for found in (root / CACHED_REPO).glob(f"snapshots/*/{MODEL_FILE}"):
            if (found.parent / "tokenizer.json").exists():
                return found.parent
    return None


def main() -> int:
    folder = locate_cached_model()
    if folder is None:
        print("fastembed's cached base model was not found, so this check")
        print("cannot run. Run anything that builds an index first, which")
        print("downloads it, then run this again.")
        return 1

    size = (folder / MODEL_FILE).stat().st_size
    print(f"comparing against {folder}")
    print(f"  {MODEL_FILE}  {size / 1e6:.1f} MB\n")

    through_onnx = OnnxEmbedder(str(folder), model_file=MODEL_FILE)
    print(f"OnnxEmbedder  name={through_onnx.name!r}  dim={through_onnx.dimensions}")
    print(f"  graph inputs: {through_onnx.inputs}")

    through_fastembed = LocalEmbedder()
    print(f"LocalEmbedder name={through_fastembed.name!r}  "
          f"dim={through_fastembed.dimensions}\n")

    if through_onnx.dimensions != through_fastembed.dimensions:
        print(f"FAIL: {through_onnx.dimensions} dimensions against "
              f"{through_fastembed.dimensions}")
        return 1

    ours = through_onnx.encode(PROBES)
    theirs = through_fastembed.encode(PROBES)

    cosines = np.sum(ours * theirs, axis=1)
    differences = np.max(np.abs(ours - theirs), axis=1)
    norms = np.linalg.norm(ours, axis=1)

    print(f"{'cosine':>10} {'max diff':>10} {'norm':>8}   text")
    for position, probe in enumerate(PROBES):
        print(f"{cosines[position]:>10.6f} {differences[position]:>10.2e} "
              f"{norms[position]:>8.5f}   {probe[:46]}")

    # Order has to survive too. encode() sorts by length internally and puts
    # the rows back; a bug there would return the right vectors against the
    # wrong texts, and every cosine above would still look perfect if both
    # backends happened to permute the same way. They do not: fastembed sorts
    # inside its own call, so a mismatch here catches it.
    shuffled = list(reversed(PROBES))
    reversed_rows = through_onnx.encode(shuffled)
    aligned = float(
        np.min(np.sum(reversed_rows * ours[::-1], axis=1))
    )

    worst_cosine = float(np.min(cosines))
    worst_difference = float(np.max(differences))
    print(f"\nworst cosine            {worst_cosine:.6f}   (floor "
          f"{COSINE_FLOOR})")
    print(f"worst absolute diff     {worst_difference:.2e}   (ceiling "
          f"{DIFFERENCE_CEILING:.0e})")
    print(f"row order preserved     {aligned:.6f}   (reversed input, "
          f"should be 1.000000)")
    print(f"vectors normalised      {float(np.min(norms)):.6f} to "
          f"{float(np.max(norms)):.6f}")

    passed = (
        worst_cosine >= COSINE_FLOOR
        and worst_difference < DIFFERENCE_CEILING
        and aligned >= COSINE_FLOOR
    )
    print("\n" + ("PASS - OnnxEmbedder reproduces LocalEmbedder, so a number "
                  "measured\nthrough it is comparable to the published ones."
                  if passed else
                  "FAIL - the two backends disagree. Nothing measured through "
                  "OnnxEmbedder\nmeans anything until this passes."))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
