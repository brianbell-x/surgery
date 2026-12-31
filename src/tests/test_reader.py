"""Offline zero-GPU unit tests for `microscope.reader` and `microscope.hooks`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np
import pytest
import torch

from microscope.hooks.clef import find_placeholder_slots, normalize_clef_questions
from microscope.hooks.residuals import count_registered_hooks
from microscope.manifold import ManifoldFilter
from microscope.reader import ActivationReader, DEFAULT_DIAGNOSTIC_QUESTIONS, DEFAULT_SPACED_LAYERS


class _TinyTokenizer:
    """Minimal word-level tokenizer matching Clef's `?` placeholder tokenization."""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "?": 907}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<eos>", 907: "?"}

    def _encode_one(self, text: str) -> list[int]:
        ids: list[int] = []
        for tok in text.replace("\n", " \n ").split(" "):
            if not tok:
                continue
            if tok not in self._tok2id:
                idx = len(self._tok2id)
                self._tok2id[tok] = idx
                self._id2tok[idx] = tok
            ids.append(self._tok2id[tok])
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
        del add_special_tokens
        return type("_Enc", (), {"input_ids": self._encode_one(text)})()

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._id2tok[int(i)] for i in ids)


@dataclass(frozen=True)
class _FakeQuestion:
    question_id: str
    option_ids: tuple[str, ...]


@dataclass(frozen=True)
class _FakeRecord:
    input_ids: tuple[int, ...]
    questions: tuple[_FakeQuestion, ...]


def _fake_encode_record(tokenizer: _TinyTokenizer, record: dict[str, Any]) -> _FakeRecord:
    from microscope.hooks.clef import CLEF_SYSTEM_PROMPT, render_state_json

    prefix = f"<|im_start|>system\n{CLEF_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    state_str = render_state_json(record["state"])
    ids = tokenizer(prefix).input_ids + tokenizer(state_str).input_ids + tokenizer(" END").input_ids
    qs = []
    for qid, spec in record["questions"].items():
        if spec["type"] == "noul":
            opts = ("true", "false")
        else:
            opts = tuple(sorted(str(k) for k in spec["criteria"]))
        qs.append(_FakeQuestion(question_id=str(qid), option_ids=opts))
    return _FakeRecord(input_ids=tuple(ids), questions=tuple(qs))


def _fake_collate(records: list[_FakeRecord], pad_id: int, device: torch.device) -> dict[str, Any]:
    max_len = max(len(r.input_ids) for r in records)
    inp = torch.full((len(records), max_len), pad_id, dtype=torch.long, device=device)
    for idx, rec in enumerate(records):
        inp[idx, : len(rec.input_ids)] = torch.tensor(rec.input_ids, dtype=torch.long, device=device)
    return {"input_ids": inp, "records": records}


class _TinyBlock(torch.nn.Module):
    def __init__(self, hidden_dim: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn(hidden_dim, hidden_dim, generator=gen) * 0.05
        self.proj = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden_dim) + w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _TinyQwenBackbone(torch.nn.Module):
    """Minimal Qwen3.5-shaped module exposing `.model.language_model.layers`."""

    def __init__(self, n_layers: int = 32, hidden_dim: int = 16, vocab_size: int = 64) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_dim)
        self.layers = torch.nn.ModuleList([_TinyBlock(hidden_dim, 100 + i) for i in range(n_layers)])
        self.model = self
        self.language_model = self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        del attention_mask, use_cache
        h = self.embed(input_ids % self.embed.num_embeddings)
        for block in self.layers:
            h = block(h)
        return h


class _TinyClefModel(torch.nn.Module):
    """Minimal Clef-shaped model exposing Layer-1 pre-hook injection and typed question logits."""

    def __init__(self, hidden_dim: int = 16, fail_on_forward: bool = False) -> None:
        super().__init__()
        self.fail_on_forward = fail_on_forward
        self.embed = torch.nn.Embedding(1024, hidden_dim)
        self.layers = torch.nn.ModuleList([_TinyBlock(hidden_dim, 200 + i) for i in range(4)])
        self.last_seen_layer1_input: torch.Tensor | None = None

    def forward(self, batch: dict[str, Any]) -> list[list[torch.Tensor]]:
        if self.fail_on_forward:
            raise RuntimeError("simulated Clef forward error")
        h = self.embed(batch["input_ids"] % self.embed.num_embeddings)
        h = self.layers[0](h)

        # Capture the exact input arriving at Layer 1 after pre-hook injection
        def _record_l1_in(_m: Any, args: tuple[Any, ...]) -> None:
            self.last_seen_layer1_input = args[0].detach().clone()

        rec_h = self.layers[1].register_forward_pre_hook(_record_l1_in)
        try:
            for block in self.layers[1:]:
                h = block(h)
        finally:
            rec_h.remove()

        # Score each question directly from dimension-0 mean across injected sequence
        signal = h[:, :, 0].mean(dim=-1)
        outputs: list[list[torch.Tensor]] = []
        for row_i, rec in enumerate(batch["records"]):
            q_logits = []
            for q in rec.questions:
                s = signal[row_i]
                if len(q.option_ids) == 2:
                    q_logits.append(torch.stack([s, -s], dim=0))
                else:
                    q_logits.append(torch.linspace(-1.0, 1.0, len(q.option_ids)) + s)
            outputs.append(q_logits)
        return outputs


def test_capture_spaced_layers_and_256_token_span_leaves_zero_hooks() -> None:
    source = _TinyQwenBackbone(n_layers=32, hidden_dim=16)
    clef = _TinyClefModel(hidden_dim=16)
    tok = _TinyTokenizer()
    reader = ActivationReader(
        clef,
        tok,
        encode_record_fn=_fake_encode_record,
        collate_records_fn=_fake_collate,
        device=torch.device("cpu"),
    )

    seqs = [list(range(2, 24)), list(range(5, 45))]
    acts_spaced = reader.capture(source, seqs, layers=DEFAULT_SPACED_LAYERS, tokens_per_layer=16)
    assert tuple(acts_spaced.shape) == (2, 8, 16, 16)
    assert count_registered_hooks(source) == 0

    long_seqs = [list(range(1, 265))]
    acts_dense = reader.capture(source, long_seqs, layers=(16,), tokens_per_layer=256)
    assert tuple(acts_dense.shape) == (1, 1, 256, 16)
    assert count_registered_hooks(source) == 0


@pytest.mark.parametrize(
    "mode",
    ("norm_matched_add", "unscaled_add", "norm_matched_replace", "unscaled_replace"),
)
def test_layer1_injection_modes_and_manifold_gating(mode: str) -> None:
    torch.manual_seed(42)
    clef = _TinyClefModel(hidden_dim=16)
    tok = _TinyTokenizer()
    reader = ActivationReader(
        clef,
        tok,
        encode_record_fn=_fake_encode_record,
        collate_records_fn=_fake_collate,
        device=torch.device("cpu"),
        mode=mode,
    )

    # Fit a clean manifold filter on positive-dim-0 coherent states
    rng = np.random.default_rng(7)
    clean_bank = np.zeros((24, 2, 4, 16), dtype=np.float32)
    clean_bank[:, :, :, :3] = 2.0 + 0.1 * rng.standard_normal((24, 2, 4, 3)).astype(np.float32)
    clean_bank[:, :, :, 3:] = 0.02 * rng.standard_normal((24, 2, 4, 13)).astype(np.float32)
    mf = ManifoldFilter.fit(clean_bank, n_components=4, n_folds=4)

    # Item 0: in-manifold positive signal; Item 1: off-manifold random noise
    eval_batch = np.zeros((2, 2, 4, 16), dtype=np.float32)
    eval_batch[0] = clean_bank[0]
    eval_batch[1] = 2.0 * rng.standard_normal((2, 4, 16)).astype(np.float32)

    report = reader.read(
        eval_batch,
        DEFAULT_DIAGNOSTIC_QUESTIONS,
        layers=(16, 28),
        manifold_filter=mf,
    )
    assert report.advisory_only is True
    assert report.in_manifold == [True, False]
    assert len(report.probabilities) == 2
    assert set(report.probabilities[0].keys()) == set(DEFAULT_DIAGNOSTIC_QUESTIONS.keys())
    for probs in report.probabilities[0].values():
        assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert count_registered_hooks(clef) == 0
    json.dumps(report.to_dict())


def test_read_from_model_and_hook_cleanup_on_error() -> None:
    source = _TinyQwenBackbone(n_layers=32, hidden_dim=16)
    clef_ok = _TinyClefModel(hidden_dim=16)
    tok = _TinyTokenizer()
    reader = ActivationReader(
        clef_ok,
        tok,
        encode_record_fn=_fake_encode_record,
        collate_records_fn=_fake_collate,
        device=torch.device("cpu"),
    )
    rep = reader.read_from_model(
        source,
        [list(range(2, 20)), list(range(3, 25))],
        layers=(16, 28),
        tokens_per_layer=4,
    )
    assert len(rep.probabilities) == 2
    assert count_registered_hooks(source) == 0
    assert count_registered_hooks(clef_ok) == 0

    clef_err = _TinyClefModel(hidden_dim=16, fail_on_forward=True)
    reader_err = ActivationReader(
        clef_err,
        tok,
        encode_record_fn=_fake_encode_record,
        collate_records_fn=_fake_collate,
        device=torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="simulated Clef forward error"):
        reader_err.read(np.ones((1, 2, 4, 16), dtype=np.float32), layers=(16, 28))
    assert count_registered_hooks(clef_err) == 0


def test_question_normalization_and_slot_mismatch_raises_value_error() -> None:
    normalized = normalize_clef_questions({"flag": {"type": "binary", "instructions": "Check"}})
    assert normalized["flag"]["type"] == "noul"

    tok = _TinyTokenizer()
    state = {"L16": " ? ? "}
    rec = _fake_encode_record(tok, {"state": state, "questions": normalized})
    slots = find_placeholder_slots(tok, rec.input_ids, state, expected_slots=2)
    assert len(slots) == 2

    with pytest.raises(ValueError, match="Expected 4 placeholder slots"):
        find_placeholder_slots(tok, rec.input_ids, state, expected_slots=4)
