"""Fine-tune BGE-small on ruling -> provision pairs. Runs on Colab, not here.

WHY THIS RUNS ELSEWHERE. Gradients need torch, and torch does not load on the
project machine: Windows Smart App Control blocks its DLLs with WinError 4551
(CLAUDE.md records the re-test). Inference is ONNX, which is permitted, so the
model trains on a free Colab T4 and comes back as an ONNX file that drops into
the existing ``Embedder`` protocol.

WHAT IT HAS TO BEAT, measured on the project machine and not negotiable:

    flat dense search of the schedule, leakage-free 160, top-1 at six digits
      base BAAI/bge-small-en-v1.5        16.88%   (27/160)
      + a 384x384 linear adapter         26.88%   (43/160)   McNemar p = 0.02
      precedent retrieval, for scale     53.12%

The adapter is the thing to beat, not the base model. It is one matrix fitted
by least squares in a second, so a fine-tune that does not clear 26.88% has
not earned the round trip.

AND THE LIMIT IT EXISTS TO FIX. The adapter's whole gain lands on subheadings
the rulings already cover - 0 of 8 where the gold is absent from the training
targets, 1 of 22 seen 1-4 times, 42 of 130 seen 5+ times - because a linear
map of frozen vectors cannot encode anything the encoder did not already
encode. The fit touches 1,557 of 5,612 searchable subheadings. Fine-tuning the
encoder is the version with a mechanism for generalising past that, so the
**coverage breakdown printed at the end matters more than the headline**. A
model that beats 26.88% while still scoring 0 on unseen subheadings has bought
a sharper prior, not the architecture the project wanted.

WHAT THE FAILURE ACTUALLY IS. The base model is not confused about language.
The gold heading's own cosine is 0.636 against the winner's 0.690 - a median
gap of 0.042, with a median of 7 headings ahead of it - and the headings that
beat it are *fabrics beating garments*: "a knit cardigan of acrylic fibre"
retrieves woven fabrics of carded wool, artificial staple fibres, and acrylic
polymers in primary forms, before heading 6110. The model has the words and
lacks the axis the HS is built on - a material against an article made of
that material. That is why the negatives in the pairs file are mined from the
model's own top 20 rather than sampled in-batch: in-batch negatives are mostly
unrelated chapters and teach nothing about that axis.

HOW TO RUN IT

1. Colab -> Runtime -> Change runtime type -> T4 GPU.
2. Upload three files to the session (the folder icon on the left):
     finetune-pairs.jsonl     (21 MB)  from scripts/export_finetune_data.py
     finetune-nodes.jsonl     (8.5 MB)         same script
     finetune_colab.py        (this file)
3. In a cell:  !pip -q install "sentence-transformers>=3.0" "optimum[onnxruntime]"
4. In a cell:  !python finetune_colab.py
5. Download  bge-hs-finetuned-onnx.zip  when it finishes.

About 25-40 minutes on a T4 for 2 epochs. Nothing here needs Colab Pro.

The evaluation at the end is the same measurement the project machine runs -
same 25,285 nodes, same six-digit scoring, same dev slice - so the number it
prints is comparable to the table above rather than to a training loss. It is
scored on the 2,000 **dev** rulings, which the fit never sees. The 200-case
test split is not here at all and stays unseen until the model comes home.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments

BASE_MODEL = "BAAI/bge-small-en-v1.5"
PAIRS = Path("finetune-pairs.jsonl")
NODES = Path("finetune-nodes.jsonl")
OUT = Path("bge-hs-finetuned")
ONNX_OUT = Path("bge-hs-finetuned-onnx")

EPOCHS = 2
BATCH = 16
LEARNING_RATE = 2e-5
WARMUP = 0.1

#: Matches the project's own measurement. Changing it makes the printed number
#: incomparable to the table in this file's docstring.
DEPTH = 50


def as_dataset(records: list[dict], negatives: int = 3) -> Dataset:
    """anchor / positive / negative_1..3, which is what MNRL consumes.

    A ``datasets.Dataset`` rather than a torch one: SentenceTransformerTrainer
    reads the column names to decide what to feed the loss, and a torch
    Dataset has none for it to read.

    Records with no mined negative are kept - they still supply an anchor and
    a positive, and in-batch negatives cover them. Dropping them would quietly
    change the training set from the one the adapter was fitted on. There are
    5 of them.
    """
    rows = []
    for record in records:
        mined = record["negatives"]
        if not mined:
            # No column padding for these: a repeated positive in a negative
            # column would train the model to push the right answer away. The
            # in-batch negatives still apply, so the anchor is not wasted.
            continue
        row = {"anchor": record["anchor"], "positive": record["positive"]}
        for n in range(negatives):
            row[f"negative_{n + 1}"] = mined[min(n, len(mined) - 1)]
        rows.append(row)
    return Dataset.from_list(rows)


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def evaluate(model: SentenceTransformer, nodes: list[dict], dev: list[dict],
             fitted: list[dict], label: str) -> dict:
    """Top-1 and pool@50 at six digits over the whole candidate space.

    The same shape as ``scripts/measure_adapter.py``: every node is a
    candidate, the winner is truncated to six digits, and a hit is the right
    subheading however deep the winning row sits.
    """
    node_six = np.array([n["six"] for n in nodes])
    node_vectors = model.encode(
        [n["text"] for n in nodes], batch_size=256,
        convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True,
    )
    queries = model.encode(
        [d["anchor"] for d in dev], batch_size=256,
        convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True,
    )
    gold = np.array([d["code"] for d in dev])

    top1 = pool = 0
    for start in range(0, len(queries), 256):
        sims = queries[start : start + 256] @ node_vectors.T
        best = np.argmax(sims, axis=1)
        near = np.argpartition(-sims, kth=DEPTH - 1, axis=1)[:, :DEPTH]
        for offset in range(sims.shape[0]):
            row = start + offset
            top1 += node_six[best[offset]] == gold[row]
            pool += bool(np.any(node_six[near[offset]] == gold[row]))

    # The coverage breakdown, which is the question this run exists to answer.
    seen: dict[str, int] = {}
    for record in fitted:
        seen[record["code"]] = seen.get(record["code"], 0) + 1
    bands = {"absent": (0, 0), "seen 1-4": (1, 4), "seen 5+": (5, 10**9)}
    coverage = {}
    for name, (low, high) in bands.items():
        rows = [i for i, d in enumerate(dev) if low <= seen.get(d["code"], 0) <= high]
        hits = 0
        for start in range(0, len(rows), 256):
            batch = rows[start : start + 256]
            sims = queries[batch] @ node_vectors.T
            best = np.argmax(sims, axis=1)
            hits += int(np.sum(node_six[best] == gold[batch]))
        coverage[name] = {"n": len(rows), "top1": hits}

    n = len(dev)
    print(f"\n=== {label} ===")
    print(f"  dev n={n}  top1@6 {top1:>5} ({top1 / n:.2%})   "
          f"pool@{DEPTH} {pool:>5} ({pool / n:.2%})")
    for name, row in coverage.items():
        share = row["top1"] / row["n"] if row["n"] else 0.0
        print(f"    gold {name:<9} n={row['n']:>4}   top1 {row['top1']:>4} ({share:.1%})")
    return {"n": n, "top1": int(top1), "pool": int(pool), "coverage": coverage}


print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("WARNING: no GPU. Runtime -> Change runtime type -> T4 GPU, or this "
          "will take hours.")

records = load(PAIRS)
nodes = load(NODES)
TRAIN_RECORDS = [r for r in records if r["split"] == "fit"]
dev_records = [r for r in records if r["split"] == "dev"]
print(f"{len(TRAIN_RECORDS)} fit, {len(dev_records)} dev, {len(nodes)} candidate nodes")
assert len(TRAIN_RECORDS) == 15912, f"expected 15,912 fit rows, got {len(TRAIN_RECORDS)}"
assert len(dev_records) == 2000, f"expected 2,000 dev rows, got {len(dev_records)}"
assert len(nodes) == 25285, f"expected 25,285 nodes, got {len(nodes)}"

model = SentenceTransformer(BASE_MODEL)
before = evaluate(model, nodes, dev_records, TRAIN_RECORDS, "BEFORE: base bge-small")

trainer = SentenceTransformerTrainer(
    model=model,
    args=SentenceTransformerTrainingArguments(
        output_dir="checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP,
        fp16=torch.cuda.is_available(),
        logging_steps=200,
        save_strategy="no",
        report_to=[],
    ),
    train_dataset=as_dataset(TRAIN_RECORDS),
    # In-batch negatives plus the three mined ones. The mined negatives are
    # what carry the material-against-article signal; in-batch alone is what
    # the base model already failed at.
    loss=losses.MultipleNegativesRankingLoss(model),
)
trainer.train()

after = evaluate(model, nodes, dev_records, TRAIN_RECORDS, "AFTER: fine-tuned")

print("\n" + "=" * 62)
print(f"{'':22}{'before':>10}{'after':>10}{'delta':>10}")
print(f"  {'dev top1@6':<20}{before['top1']:>10}{after['top1']:>10}"
      f"{after['top1'] - before['top1']:>+10}")
print(f"  {'dev pool@' + str(DEPTH):<20}{before['pool']:>10}{after['pool']:>10}"
      f"{after['pool'] - before['pool']:>+10}")
for band in before["coverage"]:
    b, a = before["coverage"][band], after["coverage"][band]
    print(f"  {'gold ' + band:<20}{b['top1']:>10}{a['top1']:>10}"
          f"{a['top1'] - b['top1']:>+10}   (n={b['n']})")
print("=" * 62)
print("\nThis is the DEV slice, not the 200-case test split, which stays")
print("unseen until the model is measured on the project machine. Compare the")
print("'gold absent' row against the adapter's 0 of 8 before claiming the")
print("fine-tune generalises where the adapter did not.")

model.save_pretrained(str(OUT))
Path("finetune-dev-result.json").write_text(
    json.dumps({"before": before, "after": after,
                "base_model": BASE_MODEL, "epochs": EPOCHS,
                "batch": BATCH, "learning_rate": LEARNING_RATE}, indent=2),
    encoding="utf-8",
)

print("\nexporting to ONNX ...")
subprocess.run(
    ["optimum-cli", "export", "onnx", "--model", str(OUT),
     "--task", "feature-extraction", str(ONNX_OUT)],
    check=True,
)
shutil.copy("finetune-dev-result.json", ONNX_OUT / "finetune-dev-result.json")
shutil.make_archive("bge-hs-finetuned-onnx", "zip", str(ONNX_OUT))
print("\ndone. Download bge-hs-finetuned-onnx.zip and unzip it into")
print("data/processed/<revision>/finetuned/ on the project machine.")
