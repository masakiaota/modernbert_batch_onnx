from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "cl-nagoya/ruri-v3-30m"
DEFAULT_ONNX_PATH = Path("onnx/packed.onnx")

os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".hf-home"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class PackedInputs:
    ort_inputs: dict[str, np.ndarray]
    lengths: list[int]


def _make_session(path: Path, provider: str, threads: int) -> ort.InferenceSession:
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"ONNX Runtime provider {provider!r} is not available. available={available}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=[provider])


def _additive_mask(allowed: np.ndarray) -> np.ndarray:
    return np.where(allowed, np.float32(0.0), np.finfo(np.float32).min).astype(np.float32)[None, None]


def pack_texts(tokenizer, texts: list[str], sliding_window: int, max_length: int) -> PackedInputs:
    if not texts:
        raise ValueError("texts must not be empty")

    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=False,
    )
    token_lists = [np.asarray(ids, dtype=np.int64) for ids in encoded["input_ids"]]
    lengths = [int(ids.shape[0]) for ids in token_lists]
    if any(length == 0 for length in lengths):
        raise ValueError("tokenizer returned an empty sequence")

    input_ids = np.concatenate(token_lists)[None, :]
    position_ids = np.concatenate([np.arange(length, dtype=np.int64) for length in lengths])[None, :]
    sequence_ids = np.concatenate(
        [np.full((length,), index, dtype=np.int64) for index, length in enumerate(lengths)]
    )

    same_sequence = sequence_ids[:, None] == sequence_ids[None, :]
    position_delta = np.abs(position_ids[0, :, None] - position_ids[0, None, :])

    return PackedInputs(
        ort_inputs={
            "input_ids": input_ids,
            "full_attention_mask": _additive_mask(same_sequence),
            "sliding_attention_mask": _additive_mask(same_sequence & (position_delta <= sliding_window)),
            "position_ids": position_ids,
        },
        lengths=lengths,
    )


def mean_pool_packed(last_hidden_state: np.ndarray, lengths: list[int]) -> np.ndarray:
    token_states = last_hidden_state[0]
    embeddings = []
    offset = 0
    for length in lengths:
        embeddings.append(token_states[offset : offset + length].mean(axis=0))
        offset += length
    return np.stack(embeddings).astype(np.float32)


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, ord=2, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


class PackedModernBertEncoder:
    """Small runtime for cl-nagoya/ruri-v3-30m packed ONNX embeddings."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ONNX_PATH,
        model_id: str = MODEL_ID,
        provider: str = "CPUExecutionProvider",
        threads: int = 0,
        max_length: int = 8192,
        normalize: bool = True,
    ):
        from transformers import AutoConfig, AutoTokenizer

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"{self.onnx_path} does not exist. Run: python -m modernbert_batch_onnx.fast export")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        self.config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
        self.session = _make_session(self.onnx_path, provider, threads)
        self.sliding_window = int(getattr(self.config, "sliding_window"))
        self.max_length = max_length
        self.normalize = normalize

    def encode(self, texts: Iterable[str], batch_size: int = 16) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.empty((0, int(getattr(self.config, "hidden_size"))), dtype=np.float32)

        outputs = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            packed = pack_texts(self.tokenizer, chunk, self.sliding_window, self.max_length)
            hidden = self.session.run(None, packed.ort_inputs)[0]
            embeddings = mean_pool_packed(hidden, packed.lengths)
            outputs.append(l2_normalize(embeddings) if self.normalize else embeddings)
        return np.concatenate(outputs, axis=0)


def _load_transformers_model(model_id: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    try:
        model = AutoModel.from_pretrained(
            model_id,
            dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=False,
        )
    except TypeError:
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=False,
        )
    model.config._attn_implementation = "eager"
    model.eval()
    return tokenizer, model


def export_packed_onnx(
    onnx_path: str | Path = DEFAULT_ONNX_PATH,
    model_id: str = MODEL_ID,
    opset: int = 17,
    force: bool = False,
) -> Path:
    import onnx
    import torch

    path = Path(onnx_path)
    if path.exists() and not force:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer, model = _load_transformers_model(model_id)
    sliding_window = int(getattr(model.config, "sliding_window"))
    dummy = pack_texts(
        tokenizer,
        ["これは ONNX export 用の短い文である。", "padding-free batch の動作を確認する。"],
        sliding_window=sliding_window,
        max_length=64,
    )

    class PackedModernBertModule(torch.nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, input_ids, full_attention_mask, sliding_attention_mask, position_ids):
            return self.wrapped(
                input_ids=input_ids,
                attention_mask={
                    "full_attention": full_attention_mask,
                    "sliding_attention": sliding_attention_mask,
                },
                position_ids=position_ids,
            ).last_hidden_state

    module = PackedModernBertModule(model)

    torch.onnx.export(
        module,
        (
            torch.from_numpy(dummy.ort_inputs["input_ids"]),
            torch.from_numpy(dummy.ort_inputs["full_attention_mask"]),
            torch.from_numpy(dummy.ort_inputs["sliding_attention_mask"]),
            torch.from_numpy(dummy.ort_inputs["position_ids"]),
        ),
        str(path),
        input_names=["input_ids", "full_attention_mask", "sliding_attention_mask", "position_ids"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {1: "tokens"},
            "full_attention_mask": {2: "tokens", 3: "tokens"},
            "sliding_attention_mask": {2: "tokens", 3: "tokens"},
            "position_ids": {1: "tokens"},
            "last_hidden_state": {1: "tokens"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    return path


def read_texts(args: argparse.Namespace) -> list[str]:
    texts = list(args.text or [])
    if args.input:
        texts.extend(line.rstrip("\n") for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip())
    if not texts:
        raise SystemExit("No texts given. Use --text or --input.")
    return texts


def write_embeddings(path: Path | None, texts: list[str], embeddings: np.ndarray) -> None:
    if path is None:
        payload = [
            {"text": text, "embedding": embedding.tolist()} for text, embedding in zip(texts, embeddings, strict=True)
        ]
        print(json.dumps(payload, ensure_ascii=False))
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npy":
        np.save(path, embeddings)
    elif path.suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as handle:
            for text, embedding in zip(texts, embeddings, strict=True):
                handle.write(json.dumps({"text": text, "embedding": embedding.tolist()}, ensure_ascii=False) + "\n")
    else:
        raise SystemExit("Output suffix must be .npy or .jsonl")
    print(f"wrote {path} shape={tuple(embeddings.shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and run packed ONNX embeddings for cl-nagoya/ruri-v3-30m.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="export packed.onnx")
    export_parser.add_argument("--model-id", default=MODEL_ID)
    export_parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    export_parser.add_argument("--opset", type=int, default=17)
    export_parser.add_argument("--force", action="store_true")

    encode_parser = subparsers.add_parser("encode", help="encode texts with packed ONNX")
    encode_parser.add_argument("--model-id", default=MODEL_ID)
    encode_parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    encode_parser.add_argument("--provider", default="CPUExecutionProvider")
    encode_parser.add_argument("--threads", type=int, default=0)
    encode_parser.add_argument("--max-length", type=int, default=8192)
    encode_parser.add_argument("--batch-size", type=int, default=16)
    encode_parser.add_argument("--no-normalize", action="store_true")
    encode_parser.add_argument("--text", action="append")
    encode_parser.add_argument("--input", type=Path)
    encode_parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    if args.command == "export":
        existed = args.onnx_path.exists()
        path = export_packed_onnx(args.onnx_path, args.model_id, args.opset, args.force)
        action = "wrote" if args.force or not existed else "using existing"
        print(f"{action} {path}")
        return

    texts = read_texts(args)
    encoder = PackedModernBertEncoder(
        onnx_path=args.onnx_path,
        model_id=args.model_id,
        provider=args.provider,
        threads=args.threads,
        max_length=args.max_length,
        normalize=not args.no_normalize,
    )
    embeddings = encoder.encode(texts, batch_size=args.batch_size)
    write_embeddings(args.output, texts, embeddings)


if __name__ == "__main__":
    main()
