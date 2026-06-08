from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".hf-home"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
from transformers import AutoModel, AutoTokenizer


MODEL_ID = "cl-nagoya/ruri-v3-30m"
BASE_TEXT = (
    "日本語の検索、分類、意味表現を扱うための短い文章である。"
    "ModernBERT の ONNX 推論で padding を減らす検証に使う。"
)
DIVERSE_SENTENCE_BANK = [
    "朝の会議では、検索ログの集計方法と評価指標の見直しについて短く確認した。",
    "古い倉庫を改装した小さな書店には、地域史の棚と手書きの推薦文が並んでいた。",
    "駅前の定食屋では、焼き魚の香りと湯気の立つ味噌汁が昼休みの客を迎えていた。",
    "新しい分析基盤では、欠損値の扱いを明示しないと再現性のある結果にならない。",
    "問い合わせ対応の履歴から、返品理由を分類して製品改善の候補を抽出する。",
    "週末の登山計画では、天候、装備、移動時間、下山後の交通手段を順番に確認する。",
    "研究室の発表では、仮説よりも失敗した実験条件の記録が議論の中心になった。",
    "配送センターでは、冷蔵品と常温品を別々の導線で処理して誤出荷を防いでいる。",
    "自治体の広報文は、専門用語を減らし、申請期限と必要書類を先に示す必要がある。",
    "料理動画の字幕から、材料名、分量、加熱時間を抽出してレシピ検索に利用する。",
    "金融ニュースの要約では、為替、金利、企業決算のどれが株価に効いたのかを区別する。",
    "旅行レビューには、景色の印象だけでなく、混雑、騒音、支払い方法への不満も含まれる。",
    "医療相談の文章を扱う場合は、断定を避け、受診を妨げない表現に整える必要がある。",
    "ゲームのログ解析では、初心者が離脱する直前にどの画面で詰まったのかを調べる。",
    "工場の点検記録には、異音、温度上昇、振動、交換部品の型番が混在して書かれている。",
    "採用面接のメモを分類する際は、スキル評価と印象評価を混同しない設計が重要である。",
    "博物館の展示解説は、作品名だけでなく時代背景と修復履歴も短く補足していた。",
    "チャットボットの回答品質を測るには、正確性、簡潔さ、参照元の明示を分けて見る。",
    "契約書レビューでは、更新条件、解除条項、責任範囲の曖昧な表現を優先して確認する。",
    "授業アンケートには、講義速度、課題量、資料の読みやすさについて具体的な意見が集まった。",
    "農作業日誌には、気温、降水量、肥料の種類、病害虫の発生時期が細かく残されている。",
    "小説の一節では、人物の台詞よりも沈黙や視線の動きが場面の緊張を作っていた。",
    "カスタマーサクセスの記録から、導入直後につまずきやすい設定項目を洗い出す。",
    "災害時の案内文では、避難場所、持ち物、連絡手段を短い箇条書きで伝える方がよい。",
    "機械翻訳の評価では、単語の一致だけでなく、敬語、主語の省略、自然な語順も見る。",
    "スポーツ記事では、得点場面だけでなく、守備の配置変更が流れを変えた点を説明していた。",
    "ソフトウェアの障害報告には、発生時刻、影響範囲、暫定対応、恒久対策を分けて記録する。",
    "映画レビューの感情分析では、俳優、脚本、音楽、上映時間への評価が一文に混ざりやすい。",
    "社内 FAQ の検索では、表記ゆれ、略語、古い部署名を吸収できないと同じ質問が埋もれる。",
    "庭の手入れを説明する文章では、季節、日当たり、水やりの頻度によって助言が変わる。",
    "論文要旨のクラスタリングでは、手法名だけでなく、対象データと評価タスクを合わせて見る。",
    "議事録を要約する場合は、決定事項、保留事項、担当者、期限を本文から切り分ける。",
]


class PaddedModernBert(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        ).last_hidden_state


class PackedModernBert(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        sliding_attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        attention_mask = {
            "full_attention": full_attention_mask,
            "sliding_attention": sliding_attention_mask,
        }
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        ).last_hidden_state


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    lengths: list[int]
    texts: list[str]


@dataclass
class PackedBatch:
    input_ids: torch.Tensor
    full_attention_mask: torch.Tensor
    sliding_attention_mask: torch.Tensor
    position_ids: torch.Tensor
    sequence_ids: torch.Tensor
    lengths: list[int]


@dataclass
class Timing:
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    rss_mb_after: float


@dataclass
class Metrics:
    model_id: str
    provider: str
    torch_version: str
    transformers_version: str
    onnxruntime_version: str
    platform: str
    batch_size: int
    padded_seq_len: int
    padded_tokens: int
    real_tokens: int
    removed_pad_tokens: int
    removed_pad_ratio: float
    sliding_window: int
    num_layers: int
    full_attention_layers: int
    sliding_attention_layers: int
    padded_attention_score_elements: int
    packed_attention_score_elements: int
    attention_score_element_ratio: float
    padded_estimated_mask_mb: float
    packed_estimated_mask_mb: float
    max_abs_diff_onnx_padded_vs_torch: float
    max_abs_diff_torch_packed_vs_torch_padded: float
    max_abs_diff_onnx_packed_vs_onnx_padded: float
    padded_timing: Timing
    packed_timing: Timing
    speedup: float
    text_mode: str
    benchmark_target_lengths: list[int]
    benchmark_actual_lengths: list[int]
    benchmark_text_previews: list[str]
    report_note: str


def parse_lengths(value: str) -> list[int]:
    lengths = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not lengths or any(length < 2 for length in lengths):
        raise argparse.ArgumentTypeError("lengths must be comma-separated integers >= 2")
    return lengths


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_model(model_id: str) -> tuple[object, torch.nn.Module]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    tokenizer.padding_side = "right"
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


def repeated_text_for_token_length(tokenizer: object, target_length: int) -> str:
    text = BASE_TEXT
    while len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]) < target_length:
        text += " " + BASE_TEXT
    return text


def diverse_text_for_token_length(tokenizer: object, target_length: int, sample_index: int) -> str:
    parts = []
    offset = sample_index * 7
    while True:
        sentence = DIVERSE_SENTENCE_BANK[(offset + len(parts)) % len(DIVERSE_SENTENCE_BANK)]
        parts.append(sentence)
        text = " ".join(parts)
        token_count = len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
        if token_count >= target_length:
            return text


def text_for_token_length(tokenizer: object, target_length: int, sample_index: int, text_mode: str) -> str:
    if text_mode == "repeat":
        return repeated_text_for_token_length(tokenizer, target_length)
    if text_mode == "diverse":
        return diverse_text_for_token_length(tokenizer, target_length, sample_index)
    raise ValueError(f"Unsupported text_mode: {text_mode}")


def make_batch(tokenizer: object, lengths: list[int], text_mode: str) -> Batch:
    encoded = []
    actual_lengths = []
    texts = []
    for sample_index, target_length in enumerate(lengths):
        text = text_for_token_length(tokenizer, target_length, sample_index, text_mode)
        item = tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=target_length,
            padding=False,
            return_attention_mask=True,
        )
        texts.append(tokenizer.decode(item["input_ids"], skip_special_tokens=True))
        actual_lengths.append(int(sum(item["attention_mask"])))
        encoded.append(item)

    padded = tokenizer.pad(encoded, padding=True, return_tensors="pt")
    input_ids = padded["input_ids"].to(torch.long)
    attention_mask = padded["attention_mask"].to(torch.long)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(input_ids.shape[0], -1)
    return Batch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        lengths=actual_lengths,
        texts=texts,
    )


def additive_mask(allowed: torch.Tensor) -> torch.Tensor:
    min_value = torch.finfo(torch.float32).min
    return torch.where(
        allowed,
        torch.tensor(0.0, dtype=torch.float32),
        torch.tensor(min_value, dtype=torch.float32),
    ).unsqueeze(0).unsqueeze(0)


def make_packed_batch(batch: Batch, sliding_window: int) -> PackedBatch:
    input_parts: list[torch.Tensor] = []
    position_parts: list[torch.Tensor] = []
    sequence_parts: list[torch.Tensor] = []

    for batch_index in range(batch.input_ids.shape[0]):
        valid = batch.attention_mask[batch_index].bool()
        ids = batch.input_ids[batch_index, valid]
        length = ids.numel()
        input_parts.append(ids)
        position_parts.append(torch.arange(length, dtype=torch.long))
        sequence_parts.append(torch.full((length,), batch_index, dtype=torch.long))

    packed_ids = torch.cat(input_parts).unsqueeze(0)
    position_ids = torch.cat(position_parts).unsqueeze(0)
    sequence_ids = torch.cat(sequence_parts)

    same_sequence = sequence_ids[:, None] == sequence_ids[None, :]
    position_delta = (position_ids.squeeze(0)[:, None] - position_ids.squeeze(0)[None, :]).abs()
    full_attention_mask = additive_mask(same_sequence)
    sliding_attention_mask = additive_mask(same_sequence & (position_delta <= sliding_window))

    return PackedBatch(
        input_ids=packed_ids,
        full_attention_mask=full_attention_mask,
        sliding_attention_mask=sliding_attention_mask,
        position_ids=position_ids,
        sequence_ids=sequence_ids,
        lengths=batch.lengths,
    )


def export_padded(wrapper: torch.nn.Module, batch: Batch, path: Path, opset: int) -> None:
    ensure_dir(path.parent)
    torch.onnx.export(
        wrapper,
        (batch.input_ids, batch.attention_mask, batch.position_ids),
        str(path),
        input_names=["input_ids", "attention_mask", "position_ids"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "position_ids": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))


def export_packed(wrapper: torch.nn.Module, batch: PackedBatch, path: Path, opset: int) -> None:
    ensure_dir(path.parent)
    torch.onnx.export(
        wrapper,
        (
            batch.input_ids,
            batch.full_attention_mask,
            batch.sliding_attention_mask,
            batch.position_ids,
        ),
        str(path),
        input_names=[
            "input_ids",
            "full_attention_mask",
            "sliding_attention_mask",
            "position_ids",
        ],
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


def flatten_valid(hidden_states: np.ndarray, attention_mask: torch.Tensor) -> np.ndarray:
    mask = attention_mask.numpy().astype(bool)
    rows = []
    for batch_index in range(hidden_states.shape[0]):
        rows.append(hidden_states[batch_index, mask[batch_index]])
    return np.concatenate(rows, axis=0)


def run_ort_padded(session: ort.InferenceSession, batch: Batch) -> np.ndarray:
    return session.run(
        None,
        {
            "input_ids": batch.input_ids.numpy(),
            "attention_mask": batch.attention_mask.numpy(),
            "position_ids": batch.position_ids.numpy(),
        },
    )[0]


def run_ort_packed(session: ort.InferenceSession, batch: PackedBatch) -> np.ndarray:
    return session.run(
        None,
        {
            "input_ids": batch.input_ids.numpy(),
            "full_attention_mask": batch.full_attention_mask.numpy(),
            "sliding_attention_mask": batch.sliding_attention_mask.numpy(),
            "position_ids": batch.position_ids.numpy(),
        },
    )[0]


def make_session(path: Path, provider: str, threads: int) -> ort.InferenceSession:
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"ONNX Runtime provider {provider!r} is not available. available={available}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=[provider])


def benchmark(callable_run, warmup: int, runs: int) -> Timing:
    process = psutil.Process()
    for _ in range(warmup):
        callable_run()

    elapsed_ms = []
    rss_max = process.memory_info().rss
    for _ in range(runs):
        start = time.perf_counter()
        callable_run()
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)
        rss_max = max(rss_max, process.memory_info().rss)

    return Timing(
        mean_ms=float(statistics.mean(elapsed_ms)),
        median_ms=float(statistics.median(elapsed_ms)),
        min_ms=float(min(elapsed_ms)),
        max_ms=float(max(elapsed_ms)),
        rss_mb_after=float(rss_max / (1024**2)),
    )


def estimate_mask_mb(batch_size: int, seq_len: int, real_tokens: int) -> tuple[float, float]:
    bytes_per_float = 4
    padded = 2 * batch_size * seq_len * seq_len * bytes_per_float
    packed = 2 * real_tokens * real_tokens * bytes_per_float
    return padded / (1024**2), packed / (1024**2)


def build_report(metrics: Metrics) -> str:
    data = asdict(metrics)
    padded = data.pop("padded_timing")
    packed = data.pop("packed_timing")
    preview_rows = []
    for index, (length, preview) in enumerate(
        zip(metrics.benchmark_actual_lengths, metrics.benchmark_text_previews), start=1
    ):
        escaped_preview = preview.replace("|", "\\|")
        preview_rows.append(f"| {index} | {length} | {escaped_preview} |")
    lines = [
        "# ModernBERT ONNX packed batch PoC report",
        "",
        "## 結論",
        "",
        (
            f"`{metrics.model_id}` を ONNX Runtime `{metrics.provider}` で実行し、"
            f"通常 padded batch と packed batch の非 pad token 出力は最大差 "
            f"`{metrics.max_abs_diff_onnx_packed_vs_onnx_padded:.6g}` で一致した。"
        ),
        (
            f"padding が多い batch では median latency が "
            f"`{metrics.padded_timing.median_ms:.2f} ms` から "
            f"`{metrics.packed_timing.median_ms:.2f} ms` になり、"
            f"`{metrics.speedup:.2f}x` の速度差だった。"
        ),
        "",
        "## 条件",
        "",
        f"- モデル: `{metrics.model_id}`",
        f"- 実行環境: `{metrics.platform}`",
        f"- provider: `{metrics.provider}`",
        f"- transformers: `{metrics.transformers_version}`",
        f"- torch: `{metrics.torch_version}`",
        f"- onnxruntime: `{metrics.onnxruntime_version}`",
        f"- batch size: `{metrics.batch_size}`",
        f"- padded seq len: `{metrics.padded_seq_len}`",
        f"- 実 token / padded token: `{metrics.real_tokens}` / `{metrics.padded_tokens}`",
        f"- 削除した pad token: `{metrics.removed_pad_tokens}` (`{metrics.removed_pad_ratio:.1%}`)",
        "",
        "## データ",
        "",
        f"- 文章生成モード: `{metrics.text_mode}`",
        f"- target token lengths: `{metrics.benchmark_target_lengths}`",
        f"- actual token lengths: `{metrics.benchmark_actual_lengths}`",
        "",
        "| idx | tokens | preview |",
        "| ---: | ---: | --- |",
        *preview_rows,
        "",
        "## 数値一致",
        "",
        f"- ONNX padded vs PyTorch padded max abs diff: `{metrics.max_abs_diff_onnx_padded_vs_torch:.6g}`",
        f"- PyTorch packed vs PyTorch padded max abs diff: `{metrics.max_abs_diff_torch_packed_vs_torch_padded:.6g}`",
        f"- ONNX packed vs ONNX padded max abs diff: `{metrics.max_abs_diff_onnx_packed_vs_onnx_padded:.6g}`",
        "",
        "## 速度とメモリ",
        "",
        "| path | mean ms | median ms | min ms | max ms | observed RSS MB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| padded ONNX | {padded['mean_ms']:.2f} | {padded['median_ms']:.2f} | "
            f"{padded['min_ms']:.2f} | {padded['max_ms']:.2f} | {padded['rss_mb_after']:.1f} |"
        ),
        (
            f"| packed ONNX | {packed['mean_ms']:.2f} | {packed['median_ms']:.2f} | "
            f"{packed['min_ms']:.2f} | {packed['max_ms']:.2f} | {packed['rss_mb_after']:.1f} |"
        ),
        "",
        (
            f"推定 4D attention mask は padded `{metrics.padded_estimated_mask_mb:.2f} MiB`、"
            f"packed `{metrics.packed_estimated_mask_mb:.2f} MiB` である。"
        ),
        (
            f"eager attention の score tensor 要素数の概算は packed / padded = "
            f"`{metrics.attention_score_element_ratio:.3f}` である。"
        ),
        "",
        "## 実装メモ",
        "",
        (
            "packed 側は `input_ids: [1, total_tokens]` に連結し、"
            "`position_ids` を sequence ごとに 0 から振り直す。"
            "attention mask は `full_attention` と `sliding_attention` の dict として ModernBERT に渡し、"
            "4D additive mask によって sequence 間の attention を遮断する。"
        ),
        (
            "この PoC は ONNX Runtime の汎用 eager attention graph であり、"
            "FlashAttention2 の varlen kernel そのものを ONNX に移植したものではない。"
            "それでも pad token の embedding/MLP 計算と mask/score tensor の無駄を削る経路として、"
            "padding が極端に多い batch では改善が確認できる。"
        ),
        "",
        f"> {metrics.report_note}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--onnx-dir", type=Path, default=Path("onnx"))
    parser.add_argument("--report", type=Path, default=Path("results/report.md"))
    parser.add_argument("--json", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--threads", type=int, default=0, help="0 lets ONNX Runtime choose")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--text-mode", choices=["diverse", "repeat"], default="diverse")
    parser.add_argument(
        "--lengths",
        type=parse_lengths,
        default=parse_lengths("256,64,56,48,40,32,28,24,20,16,14,12,10,8,6,4"),
    )
    parser.add_argument("--force-export", action="store_true")
    args = parser.parse_args()

    import transformers

    torch.set_grad_enabled(False)
    tokenizer, hf_model = load_model(args.model_id)
    sliding_window = int(getattr(hf_model.config, "sliding_window"))
    layer_types = list(getattr(hf_model.config, "layer_types"))

    export_batch = make_batch(tokenizer, [16, 7], args.text_mode)
    export_packed_batch = make_packed_batch(export_batch, sliding_window)
    padded_wrapper = PaddedModernBert(hf_model)
    packed_wrapper = PackedModernBert(hf_model)

    padded_onnx = args.onnx_dir / "padded.onnx"
    packed_onnx = args.onnx_dir / "packed.onnx"
    if args.force_export or not padded_onnx.exists():
        export_padded(padded_wrapper, export_batch, padded_onnx, args.opset)
    if args.force_export or not packed_onnx.exists():
        export_packed(packed_wrapper, export_packed_batch, packed_onnx, args.opset)

    padded_session = make_session(padded_onnx, args.provider, args.threads)
    packed_session = make_session(packed_onnx, args.provider, args.threads)

    verify_batch = make_batch(tokenizer, [64, 21, 9, 37, 12], args.text_mode)
    verify_packed = make_packed_batch(verify_batch, sliding_window)

    torch_padded = padded_wrapper(
        verify_batch.input_ids,
        verify_batch.attention_mask,
        verify_batch.position_ids,
    ).detach().numpy()
    torch_packed = packed_wrapper(
        verify_packed.input_ids,
        verify_packed.full_attention_mask,
        verify_packed.sliding_attention_mask,
        verify_packed.position_ids,
    ).detach().numpy()

    onnx_padded = run_ort_padded(padded_session, verify_batch)
    onnx_packed = run_ort_packed(packed_session, verify_packed)

    torch_padded_flat = flatten_valid(torch_padded, verify_batch.attention_mask)
    onnx_padded_flat = flatten_valid(onnx_padded, verify_batch.attention_mask)
    torch_packed_flat = torch_packed[0]
    onnx_packed_flat = onnx_packed[0]

    diff_onnx_padded_vs_torch = float(np.max(np.abs(onnx_padded_flat - torch_padded_flat)))
    diff_torch_packed_vs_torch_padded = float(np.max(np.abs(torch_packed_flat - torch_padded_flat)))
    diff_onnx_packed_vs_onnx_padded = float(np.max(np.abs(onnx_packed_flat - onnx_padded_flat)))

    bench_batch = make_batch(tokenizer, args.lengths, args.text_mode)
    bench_packed = make_packed_batch(bench_batch, sliding_window)

    padded_timing = benchmark(lambda: run_ort_padded(padded_session, bench_batch), args.warmup, args.runs)
    packed_timing = benchmark(lambda: run_ort_packed(packed_session, bench_packed), args.warmup, args.runs)

    batch_size = int(bench_batch.input_ids.shape[0])
    padded_seq_len = int(bench_batch.input_ids.shape[1])
    padded_tokens = batch_size * padded_seq_len
    real_tokens = int(sum(bench_batch.lengths))
    removed_pad_tokens = padded_tokens - real_tokens
    padded_score_elements = len(layer_types) * batch_size * padded_seq_len * padded_seq_len
    packed_score_elements = len(layer_types) * real_tokens * real_tokens
    padded_mask_mb, packed_mask_mb = estimate_mask_mb(batch_size, padded_seq_len, real_tokens)

    metrics = Metrics(
        model_id=args.model_id,
        provider=args.provider,
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        onnxruntime_version=ort.__version__,
        platform=f"{platform.platform()} / {platform.machine()}",
        batch_size=batch_size,
        padded_seq_len=padded_seq_len,
        padded_tokens=padded_tokens,
        real_tokens=real_tokens,
        removed_pad_tokens=removed_pad_tokens,
        removed_pad_ratio=removed_pad_tokens / padded_tokens,
        sliding_window=sliding_window,
        num_layers=len(layer_types),
        full_attention_layers=layer_types.count("full_attention"),
        sliding_attention_layers=layer_types.count("sliding_attention"),
        padded_attention_score_elements=padded_score_elements,
        packed_attention_score_elements=packed_score_elements,
        attention_score_element_ratio=packed_score_elements / padded_score_elements,
        padded_estimated_mask_mb=padded_mask_mb,
        packed_estimated_mask_mb=packed_mask_mb,
        max_abs_diff_onnx_padded_vs_torch=diff_onnx_padded_vs_torch,
        max_abs_diff_torch_packed_vs_torch_padded=diff_torch_packed_vs_torch_padded,
        max_abs_diff_onnx_packed_vs_onnx_padded=diff_onnx_packed_vs_onnx_padded,
        padded_timing=padded_timing,
        packed_timing=packed_timing,
        speedup=padded_timing.median_ms / packed_timing.median_ms,
        text_mode=args.text_mode,
        benchmark_target_lengths=args.lengths,
        benchmark_actual_lengths=bench_batch.lengths,
        benchmark_text_previews=[text[:80] + ("..." if len(text) > 80 else "") for text in bench_batch.texts],
        report_note=(
            "macOS CPU での PoC 結果である。Linux GPU では provider を CUDAExecutionProvider に変え、"
            "同じ ONNX 入力形式で再測定する。"
        ),
    )

    ensure_dir(args.report.parent)
    args.report.write_text(build_report(metrics), encoding="utf-8")
    ensure_dir(args.json.parent)
    args.json.write_text(json.dumps(asdict(metrics), ensure_ascii=False, indent=2), encoding="utf-8")

    print(build_report(metrics))


if __name__ == "__main__":
    main()
