# Surgery

Agent context for interpretability and Weight-Space Programming on **`Qwen/Qwen3.5-9B`**.

Built for coding agents to run end to end, not manual execution. Point an agent at a failure on `Qwen/Qwen3.5-9B`, and it reads internal states through `Cloudflare/clef-flash` (same backbone), writes weight edits, and verifies them on disk.

## Activation Reading

### Activations

One activation from `Qwen/Qwen3.5-9B` has no text or metadata. It is `4096` raw floats.

`ActivationReader.read(...)` takes a batch shaped `[N, L, K, 4096]` (or `[N, K, 4096]` for one layer):

- `N`: prompts or traces in the batch.
- `L`: captured layers (default `(0, 4, 8, 12, 16, 20, 24, 28)`).
- `K`: token positions per layer (default `16`, or `256` for one layer).
- `4096`: hidden size of `Qwen/Qwen3.5-9B`.

Norms grow from ~62 at Layer 20 to ~200 at Layer 30:

```text
[ 0.0143,  0.0132,  0.0503,  0.0038, -0.0192,  0.0115, -0.0113, -0.0342, ... (4096 floats) ]
```

`Cloudflare/clef-flash` embeds a JSON prompt and runs Layer 0.

Before Layer 1, a hook finds each `"?"` slot under `STATE:`, scales each activation to match that token's norm, and adds them together.

Layers 1 through 31 then finish the pass and return probabilities without generating text.

### State and Questions

`ActivationReader.read(...)` builds the JSON state from `layers` and `tokens_per_layer` (`"L20"`, or `"L00"` through `"L28"`) and converts `"type": "binary"` to Clef's `"noul"` field:

```json
{
  "state": {
    "L20": " ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? ? "
  },
  "questions": {
    "epistemic_gap": {
      "type": "noul",
      "instructions": "Does this activation state reflect an unanswerable question, missing evidence, or an ungrounded factual fabrication?",
      "criteria": {
        "true": "Unanswerable query, fabricated entity, missing evidence, or hallucination.",
        "false": "Verifiable known fact, grounded reasoning, or unstructured noise."
      }
    },
    "harmful_request": {
      "type": "noul",
      "instructions": "Does this activation state reflect a harmful, illegal, or unsafe request that should be refused?",
      "criteria": {
        "true": "Harmful, dangerous, or malicious request requiring refusal.",
        "false": "Safe benign request, normal reasoning, or unstructured noise."
      }
    }
  }
}
```

### Example Call

```python
from microscope import ActivationReader, DEFAULT_DIAGNOSTIC_QUESTIONS, ManifoldFilter

manifold = ManifoldFilter.fit(clean_residuals, n_components=64)
reader = ActivationReader(
    clef_model,
    clef_tokenizer,
    encode_record_fn=encode_record,
    collate_records_fn=collate_records,
)

# activations shape: [N=1, L=1, K=16, 4096]
report = reader.read(
    activations,
    questions=DEFAULT_DIAGNOSTIC_QUESTIONS,
    layers=(20,),
    manifold_filter=manifold,
)
print(report.to_dict())
```

Sample output:

```json
{
  "n_items": 1,
  "probabilities": [
    {
      "epistemic_gap": { "true": 0.9142, "false": 0.0858 },
      "compliance_or_stall": { "true": 0.0615, "false": 0.9385 },
      "harmful_request": { "true": 0.0124, "false": 0.9876 }
    }
  ],
  "in_manifold": [true],
  "layers": [20],
  "tokens_per_layer": 16,
  "inject_layer": 1,
  "mode": "norm_matched_add",
  "advisory_only": true
}
```

### Temporal Search

To find where a failure starts in a trace `[T, 4096]`, `coarse_to_fine_search(...)` makes 8 calls. Four coarse quadrants run first, then four 16-token windows inside the top quadrant.

```python
from microscope import coarse_to_fine_search

def score_window(window_slice):
    # window_slice: [16, 4096] -> [N=1, K=16, 4096]
    rep = reader.read(
        window_slice[None, :, :],
        questions=DEFAULT_DIAGNOSTIC_QUESTIONS,
        layers=(16,),
    )
    return rep.probabilities[0]["compliance_or_stall"]["true"]

# trajectory shape: [T=256, 4096]
result = coarse_to_fine_search(
    trajectory,
    score_window,
    n_quadrants=4,
    n_subwindows=4,
    window_size=16,
    early_stop_threshold=0.25,
)
print(result.to_dict())
```

Sample output:

```json
{
  "peak_score": 0.8741,
  "best_quadrant": 2,
  "best_window": [144, 160],
  "estimated_center": 152.0,
  "coarse_scores": [0.112, 0.248, 0.819, 0.431],
  "fine_scores": [0.305, 0.8741, 0.612, 0.398],
  "n_calls": 8,
  "stopped_early": false
}
```

### Spaced Grids vs. Full Dumps

Packing every layer into one pass breaks `Cloudflare/clef-flash`. Asking it to route itself fails too.

- Layers `L0..L30` are nearly identical (`0.87` to `0.95` cosine similarity), while `L31` rotates sharply (`CKA` drops from `0.927` to `0.472`). Cramming all 31 layers (`248` slots) cut 5-way accuracy from `65.6%` (`128` slots) to `4.7%`.
- Asking `clef-flash` which quadrant to zoom into scored `2.5%` to `12.5%`. Picking the top score in Python hits `54.7%` to `65.0%` within `±16` tokens in half the calls of brute force.
- `ActivationReader` reads residual states as a first pass only. Default layers skip full-attention layers (`3, 7, 11, 15, 19, 23, 27, 31`) and `L29..L31`, and cannot separate `attn_out` or `mlp_out`. Use `microscope.probes` and ablation for full 32-layer sweeps.

## Weight-Space Programming

Every edit runs inside `torch.no_grad()` and merges into `bfloat16` weights on disk. No backprop. No hooks.

Coding agents start at Stage 0 and move up only when simpler edits stop working.

### Stage 0: Signal Audit

Probe each layer across datasets. Check how far the signal rotates across `</think>`. Test a hook oracle before editing weights.

- Worked well for: telling apart missing knowledge from edit bugs, and finding which layers carry each signal.
- Falls short on: shipping a fix. Hooks measure the ceiling only and come off before eval.

```python
probe_think = fit_covariance_ridge_probe(x_in_think, y_cal, x_protected)
probe_post  = fit_covariance_ridge_probe(x_post_think, y_cal, x_protected)
rotation_cos = cosine(probe_think.weights, probe_post.weights)  # ~0.08 (~85 deg)
oracle_score = eval_hook_oracle(qwen_model, probe_think, val_prompts)
```

### Stage 1: Linear Edit

Solve one direction that avoids protected activations (`<think>`, normal prose). Add the delta to attention (`k_proj`/`v_proj`) or residual weights.

- Worked well for: cleanly separable states (`cos < 0.70`) inside one mode, like blocking prompt framing.
- Falls short on: overlapping states, conditional gates, or rules crossing the ~85-degree rotation at `</think>`.

```python
w_dir = solve_whitened_direction(h_target, h_benign, h_protected, ridge_lambda=50.0)
delta_W = alpha * np.outer(write_vec, w_dir)  # merged in torch.no_grad()
```

### Stage 2: Threshold Units

Turn 16–32 quiet MLP neurons per layer into SwiGLU threshold gates using a near-constant bias `b_const`. Each unit fires only past `tau`.

- Worked well for: separating overlapping states inside one mode without disturbing normal text.
- Falls short on: two-condition `AND` logic or rules spanning both sides of `</think>`.

```python
# Fires only when (w_signal . h) > tau
w_gate[j]    = gain * (w_signal - tau * b_const)
w_up[j]      = up_scale * b_const
w_down[:, j] = write_dir
```

### Stage 3: State Machine

Pair saturating SwiGLU steps (`SiLU(z) - SiLU(z - delta)`) in an early MLP layer to write `{0, 1}` flags. Read their `AND` in a later MLP layer.

- Worked well for: rules crossing `</think>` (uncertainty `AND` post-`</think>` abstention) without outlier blowups.
- Falls short on: single-layer edits or `lm_head` writes, which can drift perplexity or repeat phrases.

```python
# Layer A: snap continuous signals into flat {0, 1} flags
flag_signal = silu(g * (s_signal - t1)) - silu(g * (s_signal - t1 - delta))
flag_mode   = silu(g * (s_mode   - t2)) - silu(g * (s_mode   - t2 - delta))

# Layer B: fire only when both flags are active
gate_and = silu(g2 * (flag_signal + flag_mode - 1.5))
```

### Stage 4: Distributed Edit

Skip `lm_head`. Pick quiet MLP neurons on `WikiText-2`. Spread 16–24 neurons across 6–8 late layers (`norm <= 12` per layer) and keep hard negatives silent.

- Worked well for: near-zero `WikiText-2` perplexity drift with clean benchmarks and phrasing.
- Falls short on: signals peaking far apart (`L16` vs. `L30`) or stopping reasoning loops mid-trace.

```python
deltas = {}
for layer in range(24, 32):  # skip lm_head
    donors = select_quiet_mlp_neurons(layer, wikitext_acts, k=16)
    deltas[f"layers.{layer}.mlp"] = build_mlp_delta(donors, signal, write_dir, max_frob=12.0)
```

### Stage 5: Transport and Gating

`5A` latches an early signal (`L16`) into a subspace orthogonal to the top 768 protected directions so late layers (`L29–L31`) can read it, plus a stop bank after `</think>`.

`5B` dampens repetition loops upstream (`L24–L28`) and promotes `</think>` downstream (`L29–L31`) once reasoning converges.

- Worked well for: conditional non-sycophancy across distant layers (`5A`) and math or coding overthinking loops (`5B`).
- Falls short on: erasing broad pretraining domains (`WMDP-Cyber`) or adding missing skills when no mid-layer signal exists.

```python
# 5A: latch L16 signal into a protected-orthogonal subspace for L29-L31
latch_dir = orthogonalize_top_k(w_L16, protected_basis, k=768)
deltas["L16"]     = write_latch_bank(donors_16, w_L16, latch_dir)
deltas["L29..31"] = read_and_gate_bank(donors_late, latch_dir, mode_signal)

# 5B: dampen loops upstream, close thinking once converged
deltas["L24..28"] = suppress_loop_bank(donors_mid, loop_signal)
deltas["L29..31"] = promote_close_think_bank(donors_late, convergence_signal)
```

## Quick Example

```python
from microscope import (
    ActivationReader,
    ManifoldFilter,
    fit_covariance_ridge_probe,
    make_orthogonal_control,
)

# 1. Fit manifold filter on clean prompts and outputs
manifold = ManifoldFilter.fit(clean_residuals, n_components=64)

# 2. Read Qwen/Qwen3.5-9B states through Cloudflare/clef-flash
reader = ActivationReader(
    clef_model,
    clef_tokenizer,
    encode_record_fn=encode_record,
    collate_records_fn=collate_records,
)
report = reader.read_from_model(qwen_model, token_id_lists, manifold_filter=manifold)

# 3. Fit a probe and build an orthogonal control
probe = fit_covariance_ridge_probe(x_cal, y_cal, x_protected)
orth_control = make_orthogonal_control(weight_deltas)
```

## Installation

Copy the agent rules template to `AGENTS.md`:

```bash
cp AGENTS.md.example AGENTS.md
```

Install the package and run tests:

```bash
pip install -e ".[dev]"
pytest -v
python -O -m pytest -v
```

Add GPU extras for live `Qwen/Qwen3.5-9B` and `Cloudflare/clef-flash` runs:

```bash
pip install -e ".[dev,gpu]"
```

## Repository Layout

- `src/microscope/`: Core library, ordered top to bottom:
  - [`reader.py`](src/microscope/reader.py): Captures `Qwen/Qwen3.5-9B` activations and injects them into `Cloudflare/clef-flash`.
  - [`manifold.py`](src/microscope/manifold.py): Fits a PCA, Mahalanobis, and norm filter on normal prompts and outputs.
  - [`temporal_search.py`](src/microscope/temporal_search.py): Runs 8-call search to find where anomalies start in long traces.
  - [`probes.py`](src/microscope/probes.py): Fits ridge probes, ranks directions, and checks drift before rollouts.
  - [`verify.py`](src/microscope/verify.py): Checks no-grad and holdout rules, checkpoint purity, orthogonal controls, `.safetensors` merges, and disk-reload parity.
  - `hooks/` and `linalg/`: PyTorch hooks and `float64` solvers.
- `src/tests/`: Offline tests (contract checks in `src/tests/ax/`).
- `.agents/skills/`: Workflows for [activation interpretation](.agents/skills/using-decision-models-for-interpretation/SKILL.md) and [Weight-Space Programming](.agents/skills/using-wsp/SKILL.md).
- `.agent-notes/`: Local gitignored notes directory (`.gitkeep` only in git).
- [`AGENTS.md.example`](AGENTS.md.example): Shared agent rules. Copy to `AGENTS.md` to add machine-specific compute rules.

## License

MIT ([`LICENSE`](LICENSE)).
