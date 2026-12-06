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
2. Mount Drive FIRST, in a cell::

       from google.colab import drive; drive.mount('/content/drive')

   This is not optional in practice. Colab reclaims an idle VM and takes
   everything on it; a run was lost that way once already, overnight, after
   the model had been trained and exported successfully. This script checks
   for Drive **before** training rather than after, so a missing mount costs
   a second instead of forty minutes, and copies the result there at the end.
3. Upload three files to ``/content`` (the folder icon on the left - check the
   pane is showing /content and not /, which has caught this project out):
     finetune-pairs.jsonl     (21 MB)  from scripts/export_finetune_data.py
     finetune-nodes.jsonl     (8.5 MB)         same script
     finetune_colab.py        (this file)
4. In a cell:  !pip -q install "sentence-transformers>=3.0" onnxscript onnxruntime
5. In a cell:  !python finetune_colab.py
6. Collect  bge-hs-finetuned-onnx.zip  from Drive, not from the VM.

About 25-40 minutes on a T4 for 2 epochs. Nothing here needs Colab Pro.

ON A CPU RUNTIME. Free Colab hands out CPU VMs even with T4 selected, and
says so only indirectly: ``torch 2.14.1+cpu``, no /dev/nvidia nodes, no
driver. Selecting T4 again, or using a different account, does not help -
it is capacity, not a per-account quota. There, run::

    !python finetune_colab.py --no-eval

which drops both dev evaluations. They encode all 25,285 nodes twice and on
two vCPUs cost more than the training, while deciding nothing: the
measurement that decides anything is ``scripts/measure_finetune.py`` on the
project machine, against the 200-case test split this script never sees.
``--epochs 1`` halves the remaining time if the step rate is too slow.

``onnxscript`` is in that install line because recent torch routes
``torch.onnx.export`` through the dynamo exporter, which needs it and which
Colab does not ship. ``optimum[onnxruntime]`` is deliberately **not**: its CLI
reaches the ONNX exporter through ``diffusers`` and dies on a huggingface_hub
version mismatch, which is what broke the first attempt at this.

The evaluation at the end is the same measurement the project machine runs -
same 25,285 nodes, same six-digit scoring, same dev slice - so the number it
prints is comparable to the table above rather than to a training loss. It is
scored on the 2,000 **dev** rulings, which the fit never sees. The 200-case
test split is not here at all and stays unseen until the model comes home.
"""

from __future__ import annotations

import argparse
import json
import shutil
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

#: Where the result has to end up. A Colab VM is temporary storage and was
#: treated as durable once, at the cost of a whole run.
DRIVE = Path("/content/drive/MyDrive")

#: Opset 18. Asking for 17 makes the exporter attempt a down-conversion that
#: fails on this graph and leaves the model at 18 anyway, with a traceback in
#: the log that looks like an error and is not.
OPSET = 18

#: The project's seed, so the shuffle is at least fixed. See the note beside
#: the training arguments: this does not buy reproducibility on a GPU.
SEED = 20261205

EPOCHS = 2
BATCH = 16
LEARNING_RATE = 2e-5
WARMUP = 0.1

#: Command line, for the CPU case. Free Colab now hands out CPU VMs even with
#: T4 selected - ``torch 2.14.1+cpu`` with no driver and no /dev/nvidia nodes -
#: and on two vCPUs the two full-corpus evaluations cost more than the
#: training does. ``--no-eval`` drops them, which loses nothing: the real
#: measurement runs on the project machine against the 200-case test split
#: this script has never seen, through the same harness as every published
#: number. The dev evaluation was only ever a convenience.
parser = argparse.ArgumentParser(description="fine-tune BGE-small on HTS pairs")
parser.add_argument("--epochs", type=int, default=EPOCHS)
parser.add_argument("--batch", type=int, default=BATCH)
parser.add_argument(
    "--no-eval", action="store_true",
    help="skip both dev evaluations. On CPU they dominate the run; the "
         "measurement that decides anything happens elsewhere.",
)
ARGS = parser.parse_args()
EPOCHS, BATCH = ARGS.epochs, ARGS.batch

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


def export_onnx(model_dir: Path, out_dir: Path) -> None:
    """Trace an explicit pool-and-normalise wrapper, then prove it matches.

    Not ``optimum-cli``: it reaches the ONNX exporter through ``diffusers``
    and dies on a huggingface_hub version mismatch in Colab. Tracing a wrapper
    directly is fewer moving parts, and it puts the pooling *inside* the
    graph, so the loader on the project machine does not have to know how this
    model pools - it sees a 384-wide normalised vector and nothing else.

    Two things here are scar tissue, both from an export that wrote and zipped
    cleanly and then failed to load:

    * the output is ``sentence_embedding``, not ``embedding``. BERT already
      has an internal tensor called ``embedding``, ONNX requires names to be
      unique across the whole graph, and the collision is only reported when
      something tries to load the file.
    * the weights land in a sibling ``model.onnx.data``, because the dynamo
      exporter writes external data by default. ``model.onnx`` itself is about
      1.3 MB. That is not a failure, but the two files have to travel
      together, so the zip is made from the whole directory.

    The verification at the end is the point of the function. An ONNX file
    that loads is not evidence that it computes what the trained model
    computes, and a silently wrong encoder would be measured as a bad result
    rather than as a bug.
    """
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoModel, AutoTokenizer

    pooling = json.loads((model_dir / "1_Pooling" / "config.json").read_text())
    # Both schemas: older sentence-transformers wrote pooling_mode_cls_token.
    assert pooling.get("pooling_mode") == "cls" or pooling.get(
        "pooling_mode_cls_token"
    ), f"expected CLS pooling, got {pooling}"

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    inner = AutoModel.from_pretrained(str(model_dir)).eval()

    class Encoder(torch.nn.Module):
        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, input_ids, attention_mask, token_type_ids):
            hidden = self.module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).last_hidden_state
            return torch.nn.functional.normalize(hidden[:, 0], p=2, dim=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    probe = tokenizer(["a knit cardigan of acrylic fibre"], return_tensors="pt")
    axes = {0: "batch", 1: "seq"}
    torch.onnx.export(
        Encoder(inner).eval(),
        (probe["input_ids"], probe["attention_mask"], probe["token_type_ids"]),
        str(out_dir / "model.onnx"),
        opset_version=OPSET,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["sentence_embedding"],
        dynamic_axes={
            "input_ids": axes,
            "attention_mask": axes,
            "token_type_ids": axes,
            "sentence_embedding": {0: "batch"},
        },
    )
    tokenizer.save_pretrained(str(out_dir))

    # ---- the check: does the file reproduce the model it came from? -------
    session = ort.InferenceSession(
        str(out_dir / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    names = [i.name for i in session.get_inputs()]
    assert len(names) == 3, f"graph wants {len(names)} inputs, not 3: {names[:8]}"

    probes = [
        "a knit cardigan of acrylic fibre",
        "women's woven cotton trousers, 98% cotton 2% elastane",
        "cotton",
        "stainless steel kitchen sink",
    ]
    encoded = tokenizer(
        probes, padding=True, truncation=True, max_length=512, return_tensors="np"
    )
    from_onnx = session.run(
        None, {name: encoded[name].astype(np.int64) for name in names}
    )[0]
    with torch.no_grad():
        hidden = inner(
            **{key: torch.tensor(value) for key, value in encoded.items()}
        ).last_hidden_state[:, 0]
    from_torch = torch.nn.functional.normalize(hidden, p=2, dim=1).numpy()

    cosine = float(np.min(np.sum(from_onnx * from_torch, axis=1)))
    difference = float(np.max(np.abs(from_onnx - from_torch)))
    weights = out_dir / "model.onnx.data"
    print(f"  model.onnx        {(out_dir / 'model.onnx').stat().st_size / 1e6:.1f} MB")
    if weights.exists():
        print(f"  model.onnx.data   {weights.stat().st_size / 1e6:.1f} MB "
              "(external weights; must stay beside model.onnx)")
    print(f"  inputs            {names}")
    print(f"  worst cosine vs torch  {cosine:.7f}")
    print(f"  max abs diff vs torch  {difference:.2e}")
    assert cosine >= 0.9999, f"ONNX disagrees with torch: cosine {cosine}"
    assert difference < 1e-3, f"ONNX disagrees with torch: max diff {difference}"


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
print(f"  {EPOCHS} epochs, batch {BATCH}, "
      f"{'no dev evaluation' if ARGS.no_eval else 'dev evaluation before and after'}")
if not torch.cuda.is_available():
    steps = max(1, (15907 // BATCH + 1)) * EPOCHS
    print("WARNING: no GPU. A '+cpu' torch build means Colab gave a CPU VM even")
    print("if T4 was selected - free GPUs are allocated on availability. Run")
    print("with --no-eval here, and read the rate off the progress bar after a")
    print(f"minute: this configuration is {steps} steps, so")
    for rate in (1.0, 0.5, 0.25, 0.1):
        print(f"    {rate:>4} it/s -> {steps / rate / 3600:>4.1f} h")
    print("Under about 0.25 it/s, --epochs 1 halves it and is the next lever.")

# Checked here, before the forty minutes, rather than discovered after them.
if DRIVE.is_dir():
    print(f"Drive mounted; the model will be copied to {DRIVE}")
else:
    print(f"WARNING: {DRIVE} is not mounted. Colab reclaims an idle VM and")
    print("takes everything on it, which has already cost one completed run")
    print("here. Stop now, run")
    print("    from google.colab import drive; drive.mount('/content/drive')")
    print("and start again, unless you will be watching this to the end.")

records = load(PAIRS)
nodes = load(NODES)
TRAIN_RECORDS = [r for r in records if r["split"] == "fit"]
dev_records = [r for r in records if r["split"] == "dev"]
print(f"{len(TRAIN_RECORDS)} fit, {len(dev_records)} dev, {len(nodes)} candidate nodes")
assert len(TRAIN_RECORDS) == 15912, f"expected 15,912 fit rows, got {len(TRAIN_RECORDS)}"
assert len(dev_records) == 2000, f"expected 2,000 dev rows, got {len(dev_records)}"
assert len(nodes) == 25285, f"expected 25,285 nodes, got {len(nodes)}"

model = SentenceTransformer(BASE_MODEL)
before = (
    None if ARGS.no_eval
    else evaluate(model, nodes, dev_records, TRAIN_RECORDS, "BEFORE: base bge-small")
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=SentenceTransformerTrainingArguments(
        output_dir="checkpoints",
        # Fixes the shuffle and the initialisation. It does not make the run
        # reproducible: cuDNN kernel selection and fp16 reduction order are
        # nondeterministic, so two seeded runs land near each other rather
        # than on each other. Any figure from this script is one sample.
        seed=SEED,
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

after = (
    None if ARGS.no_eval
    else evaluate(model, nodes, dev_records, TRAIN_RECORDS, "AFTER: fine-tuned")
)

if before is None or after is None:
    print("\nevaluation skipped (--no-eval). Nothing here says whether the")
    print("fine-tune worked; the measurement that does runs on the project")
    print("machine, against the 200-case test split this script never sees.")
else:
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
    print("unseen until the model is measured on the project machine. Compare")
    print("the 'gold absent' row against the adapter's 0 of 8 before claiming")
    print("the fine-tune generalises where the adapter did not.")

model.save_pretrained(str(OUT))
Path("finetune-dev-result.json").write_text(
    json.dumps({"before": before, "after": after,
                "evaluated": not ARGS.no_eval,
                "base_model": BASE_MODEL, "epochs": EPOCHS,
                "batch": BATCH, "learning_rate": LEARNING_RATE,
                "seed": SEED, "device": "cuda" if torch.cuda.is_available()
                else "cpu"}, indent=2),
    encoding="utf-8",
)

print("\nexporting to ONNX ...")
export_onnx(OUT, ONNX_OUT)
shutil.copy("finetune-dev-result.json", ONNX_OUT / "finetune-dev-result.json")
archive = Path(shutil.make_archive("bge-hs-finetuned-onnx", "zip", str(ONNX_OUT)))
print(f"\n{archive.name}  {archive.stat().st_size / 1e6:.1f} MB")

if DRIVE.is_dir():
    shutil.copy(archive, DRIVE / archive.name)
    print(f"copied to {DRIVE / archive.name}")
    print("\ndone. Collect it from Drive and unzip it into a folder of its own")
    print("on the project machine; model.onnx and model.onnx.data must stay")
    print("together, because ONNX Runtime resolves the data file relative to")
    print("the model.")
else:
    print(f"\nWARNING: {DRIVE} is not mounted, so the only copy of this model")
    print("is on a VM that Colab will reclaim when the session goes idle.")
    print("Download it NOW, or mount Drive and copy it there.")
