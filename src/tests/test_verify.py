"""Offline zero-GPU unit tests for `microscope.verify`."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from microscope.verify import (
    apply_weight_deltas_bf16,
    audit_no_grad_scripts,
    load_weight_deltas,
    make_orthogonal_control,
    make_sparse_row_delta,
    restore_weight_deltas,
    save_weight_deltas,
    verify_checkpoint_purity,
    verify_disk_reload_parity,
)

MICROSCOPE_DIR = Path(__file__).resolve().parents[1] / "microscope"


class _TinyLM(torch.nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.mlp = torch.nn.Linear(hidden, hidden, bias=False)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> object:
        del use_cache, return_dict
        h = self.embed(input_ids)
        h = h + self.mlp(h)
        logits = self.lm_head(h)
        return type("_Out", (), {"logits": logits})()


def test_ast_audit_blocks_backprop_optim_and_holdout_reads_and_passes_library(tmp_path: Path) -> None:
    bad1 = tmp_path / "bad1.py"
    bad1.write_text("import torch.optim\nloss.backward()\np = 'sealed_holdout_splits.json'\n", encoding="utf-8")
    rep1 = audit_no_grad_scripts([bad1])
    assert rep1.passed is False
    assert len(rep1.violations) >= 3

    bad2 = tmp_path / "bad2.py"
    bad2.write_text(
        "from torch import autograd\nautograd.grad(y, x)\nopt.step()\nv = 'sealed_eval_vault.json'\n",
        encoding="utf-8",
    )
    rep2 = audit_no_grad_scripts([bad2])
    assert rep2.passed is False
    assert len(rep2.violations) >= 3

    clean = tmp_path / "clean.py"
    clean.write_text("import torch\nwith torch.no_grad():\n    w = a @ b\n", encoding="utf-8")
    assert audit_no_grad_scripts([clean]).passed is True

    # Every file in src/microscope/ itself must pass static gradient-free purity audit
    lib_files = sorted(MICROSCOPE_DIR.rglob("*.py"))
    assert len(lib_files) >= 8
    lib_rep = audit_no_grad_scripts(lib_files)
    assert lib_rep.passed is True, f"Library AST violations: {lib_rep.violations}"


def test_checkpoint_purity_catches_tampering(tmp_path: Path) -> None:
    base, patched = tmp_path / "base", tmp_path / "patched"
    base.mkdir()
    patched.mkdir()
    for folder in (base, patched):
        (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "hidden_size": 4096}), encoding="utf-8")
        (folder / "tokenizer.json").write_text('{"vocab":{}}', encoding="utf-8")
        (folder / "tokenizer_config.json").write_text('{"chat_template":"base"}', encoding="utf-8")

    assert verify_checkpoint_purity(base, patched).passed is True

    (patched / "tokenizer_config.json").write_text('{"chat_template":"edited"}', encoding="utf-8")
    (patched / "hook.py").write_text("# forbidden", encoding="utf-8")
    (patched / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "hidden_size": 4096, "auto_map": {"AutoModel": "hook.M"}}),
        encoding="utf-8",
    )
    rep = verify_checkpoint_purity(base, patched)
    assert rep.passed is False
    assert len(rep.violations) >= 3
    json.dumps(rep.to_dict())


def test_orthogonal_control_preserves_sparse_support_and_norm_with_zero_cosine() -> None:
    torch.manual_seed(9)
    dense = torch.zeros((16, 16), dtype=torch.float32)
    dense[2:5, :] = torch.randn((3, 16))
    sparse_dict = make_sparse_row_delta("lm_head.weight", [3, 11], torch.randn((2, 16)))

    deltas = {"mlp.weight": dense, **sparse_dict}
    ctrl = make_orthogonal_control(deltas, seed=1234)

    # Exact sparse support, exact norm match, |cos| < 1e-5 for dense tensor
    ctrl_dense = ctrl["mlp.weight"]
    assert torch.equal(ctrl_dense.abs() > 0, dense.abs() > 0)
    nz_orig = dense[dense.abs() > 0]
    nz_ctrl = ctrl_dense[dense.abs() > 0]
    assert abs(float(nz_ctrl.norm() / nz_orig.norm()) - 1.0) < 1e-5
    cos_dense = abs(float(torch.dot(nz_orig, nz_ctrl) / (nz_orig.norm() * nz_ctrl.norm())))
    assert cos_dense < 1e-5

    # Exact row IDs, exact norm match, |cos| < 1e-5 for sparse-row dict
    skey = next(iter(sparse_dict.keys()))
    orig_rows = sparse_dict[skey]["row_vals"].reshape(-1)
    ctrl_rows = ctrl[skey]["row_vals"].reshape(-1)
    assert torch.equal(ctrl[skey]["row_ids"], sparse_dict[skey]["row_ids"])
    assert abs(float(ctrl_rows.norm() / orig_rows.norm()) - 1.0) < 1e-5
    cos_sparse = abs(float(torch.dot(orig_rows, ctrl_rows) / (orig_rows.norm() * ctrl_rows.norm())))
    assert cos_sparse < 1e-5


def test_bf16_merge_safetensors_roundtrip_and_disk_reload_parity(tmp_path: Path) -> None:
    torch.manual_seed(17)
    model = _TinyLM(vocab=32, hidden=16).to(torch.bfloat16)
    orig_mlp = model.mlp.weight.detach().clone()
    orig_head = model.lm_head.weight.detach().clone()

    dense_dw = torch.zeros((16, 16), dtype=torch.float32)
    dense_dw[:4, :] = 0.25 * torch.randn((4, 16))
    sparse_dw = make_sparse_row_delta("lm_head.weight", [1, 7], 0.3 * torch.randn((2, 16)))
    deltas = {"mlp.weight": dense_dw, **sparse_dw}

    # Compact .safetensors save/load roundtrip
    delta_file = save_weight_deltas(deltas, tmp_path / "patch.safetensors")
    reloaded_deltas = load_weight_deltas(delta_file)
    assert torch.allclose(reloaded_deltas["mlp.weight"], dense_dw)
    skey = next(iter(sparse_dw.keys()))
    assert torch.allclose(reloaded_deltas[skey]["row_vals"], sparse_dw[skey]["row_vals"])

    # Merge into BF16 weights and save checkpoint to disk
    saved, audit = apply_weight_deltas_bf16(model, reloaded_deltas)
    assert audit["bf16_fidelity_ok"] is True
    assert audit["n_tensors"] == 2

    ckpt_path = tmp_path / "merged_state.pt"
    torch.save(model.state_dict(), ckpt_path)

    # Reload into a clean model with zero hooks and confirm 100% parity
    disk_model = _TinyLM(vocab=32, hidden=16).to(torch.bfloat16)
    disk_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    probes = [[1, 4, 7, 12], [3, 9, 2, 15], [8, 8, 5, 19]]

    parity = verify_disk_reload_parity(model, disk_model, probes, device=torch.device("cpu"))
    assert parity.passed is True
    assert parity.top1_parity == 1.0
    assert parity.max_abs_logit_diff == 0.0
    assert parity.reloaded_hook_count == 0
    json.dumps(parity.to_dict())

    # Attaching a runtime hook to the reloaded model must fail parity
    hook = disk_model.mlp.register_forward_hook(lambda _m, _i, o: o)
    try:
        hooked_parity = verify_disk_reload_parity(model, disk_model, probes, device=torch.device("cpu"))
        assert hooked_parity.passed is False
        assert hooked_parity.reloaded_hook_count == 1
    finally:
        hook.remove()

    # Restore must revert weights bit-exactly
    restore_weight_deltas(model, saved)
    assert torch.equal(model.mlp.weight, orig_mlp)
    assert torch.equal(model.lm_head.weight, orig_head)
