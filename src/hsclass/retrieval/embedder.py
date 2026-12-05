"""Text embedding, behind an interface.

The backend is swappable on purpose. Week 4 has to show that the same input
returns the same code across two providers, which is only a meaningful claim
if nothing above this layer knows which one is in use.

The default runs locally on CPU: no API key, no per-request cost, and the
same vector every time, which matters because the determinism tests later
compare runs rather than tolerances.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, cast

import numpy as np


class Embedder(Protocol):
    """Returns L2-normalised vectors, so a dot product is a cosine."""

    name: str
    dimensions: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


class LocalEmbedder:
    """BGE-small through ONNX Runtime, on CPU.

    sentence-transformers would be the obvious choice and runs the same model,
    but it pulls in PyTorch, and PyTorch's DLLs are refused by the Windows
    Application Control policy on this machine::

        OSError: [WinError 4551] An Application Control policy has blocked
        this file. Error loading "...torch\\lib\\torch_python.dll"

    ONNX Runtime is permitted, so the model is run through that instead. The
    weights are identical, and the artefact is a few hundred megabytes rather
    than a few gigabytes - which also makes it a more honest thing to put in
    a container later.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 256) -> None:
        from fastembed import TextEmbedding

        self.name = model_name
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name)
        self.dimensions = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed in length order, then restore the caller's order.

        Every sequence in a batch is padded to the longest one in it. The
        schedule mixes five-token headings with sixty-token tariff lines, so
        batching them as they come pads most of the work away. Sorting by
        length first makes each batch uniform and costs one permutation.
        """
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        embedded = np.asarray(
            list(self._model.embed([texts[i] for i in order], batch_size=self.batch_size)),
            dtype=np.float32,
        )
        vectors = np.empty_like(embedded)
        vectors[order] = embedded
        # fastembed normalises already; this keeps the contract explicit.
        return _normalise(vectors)


#: ONNX input name -> the attribute of a ``tokenizers.Encoding`` that fills it.
#: An input outside this mapping is refused rather than guessed at, because a
#: graph that asks for its own weights as inputs would otherwise be fed zeros
#: and return confident nonsense.
_ONNX_INPUTS = {
    "input_ids": "ids",
    "attention_mask": "attention_mask",
    "token_type_ids": "type_ids",
}


class OnnxEmbedder:
    """Any sentence-transformers encoder exported to ONNX, run on CPU.

    ``LocalEmbedder`` goes through fastembed, which serves only the models in
    its own registry. A model fine-tuned elsewhere is not in that registry, so
    it needs a path that takes a directory rather than a model name. This is
    that path: ``model.onnx`` plus ``tokenizer.json``, loaded directly.

    It is deliberately general enough to load the *base* model fastembed is
    already serving, because that is how it gets verified -
    ``scripts/verify_onnx_embedder.py`` points this class at fastembed's own
    cached file and checks the vectors match ``LocalEmbedder``'s. A backend
    that cannot reproduce the model already in use is not trustworthy for
    measuring a new one.

    Pooling follows the exported graph. A two-dimensional output is taken as
    already pooled - which is what the fine-tune export does, since the CLS
    token and the L2 normalisation are inside its graph - and a
    three-dimensional output is CLS-pooled here. Mean pooling is not
    implemented: BGE uses CLS, and silently mean-pooling a CLS model would
    produce plausible vectors that are wrong.
    """

    def __init__(
        self,
        directory: str,
        batch_size: int = 64,
        max_length: int = 512,
        model_file: str = "model.onnx",
    ) -> None:
        from pathlib import Path

        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(directory)
        weights = folder / model_file
        if not weights.exists():
            raise FileNotFoundError(f"no {model_file} in {folder}")
        vocabulary = folder / "tokenizer.json"
        if not vocabulary.exists():
            raise FileNotFoundError(f"no tokenizer.json in {folder}")

        # Stamped on every trace and eval result, so it says which backend
        # produced the vectors, not just which folder they came from.
        self.name = f"onnx:{folder.name}"
        self.batch_size = batch_size
        self._tokenizer = Tokenizer.from_file(str(vocabulary))
        self._tokenizer.enable_truncation(max_length=max_length)
        pad_id = self._tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise ValueError(f"{vocabulary} has no [PAD] token")
        # length=None pads to the longest sequence in each batch, not to
        # max_length, which would pad 95% of the schedule away.
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]", length=None)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 0  # let ORT pick; this box has 12 cores.
        self._session = ort.InferenceSession(
            str(weights), options, providers=["CPUExecutionProvider"]
        )
        #: The graph's declared inputs, public so a check can report them.
        self.inputs = [i.name for i in self._session.get_inputs()]
        unknown = [n for n in self.inputs if n not in _ONNX_INPUTS]
        if unknown:
            # A graph asking for weights as inputs lands here rather than
            # producing vectors from uninitialised tensors.
            raise ValueError(
                f"{weights} wants inputs this backend cannot supply: {unknown[:8]}"
            )

        # Measured rather than read off the graph, whose output dimension is
        # often a symbolic name after a dynamo export.
        self.dimensions = int(self.encode(["probe"]).shape[1])

    def _forward(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        feed: dict[str, np.ndarray] = {}
        for name in self.inputs:
            attribute = _ONNX_INPUTS[name]
            feed[name] = np.asarray(
                [getattr(e, attribute) for e in encoded], dtype=np.int64
            )
        # onnxruntime's stubs allow a sparse tensor here; a BERT encoder never
        # returns one, and the cast says so rather than leaving it unchecked.
        output = cast("np.ndarray", self._session.run(None, feed)[0])
        if output.ndim == 3:
            output = output[:, 0]  # CLS, matching BGE's own pooling.
        return np.asarray(output, dtype=np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed in length order, then restore the caller's order.

        The same reasoning as ``LocalEmbedder.encode``: padding is per batch,
        so sorting by length first keeps each batch uniform. Here it matters
        more, because this class does its own batching.
        """
        if not texts:
            return np.zeros((0, getattr(self, "dimensions", 384)), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        chunks = [
            self._forward([texts[i] for i in order[start : start + self.batch_size]])
            for start in range(0, len(order), self.batch_size)
        ]
        embedded = np.concatenate(chunks, axis=0)
        vectors = np.empty_like(embedded)
        vectors[order] = embedded
        return _normalise(vectors)


class HashingEmbedder:
    """A deterministic bag-of-words embedder with no model behind it.

    Not a serious retriever - it exists so the index, the classifier and the
    eval harness can be tested without downloading a model, and so a machine
    with no model cache can still run the suite.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.name = f"hashing-{dimensions}"
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                vectors[row, int.from_bytes(digest, "big") % self.dimensions] += 1.0
        return _normalise(vectors)


def get_embedder(backend: str = "local", model: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    if backend == "local":
        return LocalEmbedder(model)
    if backend == "onnx":
        # ``model`` is a directory here, not a registry name.
        return OnnxEmbedder(model)
    if backend == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedding backend {backend!r}")
