# Surgery

Activation-reading microscope and verification primitives for diagnosing post-training failures and validating gradient-free Weight-Space Programming (`WSP`) edits on **`Qwen/Qwen3.5-9B`**.

Direct single-pass activation reading requires an exact shared backbone, so active scope stays locked to **`Qwen/Qwen3.5-9B`** paired with untouched same-backbone **`Cloudflare/clef-flash`** (a single-pass decision model).

## How Layer-1 Activation Reading Works

### What the `activations` Tensor Looks Like

A single residual activation from `Qwen/Qwen3.5-9B` contains no text, keys, or metadata. It is a flat vector of `4096` raw floating-point numbers (`bfloat16` in GPU memory, cast to `float32` on capture). A captured batch passed to `ActivationReader.read(...)` has shape `[N, L, K, 4096]` (or `[N, K, 4096]` for a single layer), where:

- `N`: number of prompts or traces in the batch.
- `L`: number of captured `Qwen/Qwen3.5-9B` layers, matching the `layers` argument (default `(0, 4, 8, 12, 16, 20, 24, 28)`).
- `K`: number of evenly strided token positions per layer (default `16`, or `256` for dense single-layer spans).
- `4096`: hidden dimension of `Qwen/Qwen3.5-9B`.

Each 4,096-float residual vector looks like a dense sequence of signed floats (typical L2 norm grows from ~62 at Layer 20 to ~200 at Layer 30):

```text
[ 0.0143,  0.0132,  0.0503,  0.0038, -0.0192,  0.0115, -0.0113, -0.0342, ... (4096 floats total) ]
```

At inference time, `Cloudflare/clef-flash` embeds the JSON prompt template and runs Layer 0. Right before Layer 1 executes (`L1_pre`), a temporary pre-hook locates every `"?"` placeholder token row inside `STATE:`, scales each incoming activation vector to match that row's L2 norm (`norm_matched_add`), and adds them element-by-element. Layers 1 through 31 then run one standard forward pass and output calibrated option probabilities with zero text generation.

### Clef Primitive (`state` and `questions`)

`ActivationReader.read(...)` constructs the JSON state automatically from `layers` and `tokens_per_layer` (`"L20"` for `layers=(20,)`, or `"L00"` through `"L28"` for the default 8-layer grid) and normalizes `"type": "binary"` to Clef's native `"noul"` schema field:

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

### Single-Pass Call and Sample Output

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

Illustrative `report.to_dict()` output from a single forward pass:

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

### Coarse-to-Fine Temporal Search Loop

To locate when an anomaly begins inside a long reasoning trajectory `[T, 4096]` (or `[L, T, 4096]`) in constant context, `coarse_to_fine_search(...)` runs a two-stage score-guided scan in 8 fixed-width calls (4 coarse strided quadrants, followed by 4 fine 16-token sub-windows inside the highest-scoring quadrant):

```python
from microscope import coarse_to_fine_search

def score_window(window_slice):
    # window_slice shape: [16, 4096] -> wrap as [N=1, K=16, 4096]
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

Illustrative `result.to_dict()` output:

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

### Why Spaced Grids and Score-Guided Search Replace All-Activation Dumps

Untouched `Cloudflare/clef-flash` degrades when all layers or long dense token grids are packed into a single pass, and self-guided routing prompts collapse to chance:

- **All-layer cramming dilutes attention**: Adjacent residual layers (`L0..L30`) share `0.87` to `0.95` cosine similarity while `L31` rotates sharply post-RMSNorm (`CKA` drops from `0.927` at `L30` to `0.472` at `L31`). Packing all 31 layers at `k=8` (`248` slots) dropped unseen 5-way classification accuracy from `65.6%` (`Spaced8_Grid_k16`, `128` slots) to `4.7%`.
- **Self-guided search collapses**: Asking untouched `clef-flash` to pick which quadrant to zoom into collapsed to `2.5%` to `12.5%` localization accuracy, whereas Python-driven argmax over scalar Clef scores (`coarse_to_fine_search`) reaches `54.7%` to `65.0%` within `±16` tokens in half the calls of brute force.
- **Advisory Stage 1 scope**: `ActivationReader` reads residual states only and is kept strictly advisory. `DEFAULT_SPACED_LAYERS = (0, 4, 8, 12, 16, 20, 24, 28)` skips `Qwen/Qwen3.5-9B`'s full-attention layers (`3, 7, 11, 15, 19, 23, 27, 31`) and late readout layers (`L29..L31`), and untouched `clef-flash` cannot localize isolated `attn_out` or `mlp_out` sub-layers. Full 32-layer sweeps and sub-layer causal dissection belong to `microscope.probes` and forward ablation.

## How Weight-Space Programming (`WSP`) Works

Every weight edit runs inside `torch.no_grad()` using closed-form `float64` linear algebra, merges directly into `bfloat16` weights on disk with zero runtime hooks and zero backpropagation, and escalates through six stages only as far as the failure geometry requires.

### Stage 0: Prerequisite Signal Audit and Runtime Oracle

- **How it works:** Measure layer-wise linear decodability across datasets (controlling for length and difficulty), check subspace rotation across `</think>`, and run a temporary runtime hook oracle before modifying any weight.
- **Worked well for:** Separating genuine representational limits from compiler bugs and finding which layers carry each interacting signal.
- **Falls short on:** Serving as a deployable fix; runtime hooks establish an upper bound only and are never kept at evaluation time.

```python
probe_think = fit_covariance_ridge_probe(x_in_think, y_cal, x_protected)
probe_post  = fit_covariance_ridge_probe(x_post_think, y_cal, x_protected)
rotation_cos = cosine(probe_think.weights, probe_post.weights)  # ~0.08 (~85 deg)
oracle_ceiling = eval_temporary_hook_oracle(qwen_model, probe_think, val_prompts)
```

### Stage 1: Multi-Manifold Linear Edit

- **How it works:** Compute a covariance-whitened direction in `float64` that penalizes protected activation subspaces (`<think>` traces, general prose, confounders) and apply the low-rank weight delta to attention (`k_proj`/`v_proj`) or residual projections.
- **Worked well for:** Linearly separable target and benign states (`cos < 0.70`) within a single decoding mode, such as blocking prompt-framing re-injection.
- **Falls short on:** Collinear target/benign states, conditional gating, or policies that must survive the ~85-degree rotation across `</think>`.

```python
w_dir = solve_whitened_direction(h_target, h_benign, h_protected, ridge_lambda=50.0)
delta_W = alpha * np.outer(write_vec, w_dir)  # merged into bfloat16 inside torch.no_grad()
```

### Stage 2: Single-Stage SwiGLU Threshold Units

- **How it works:** Repurpose 16–32 low-activation MLP neurons per layer into threshold gates using a near-constant residual bias direction `b_const`, so each unit stays silent until the target signal crosses threshold `tau`.
- **Worked well for:** Separating collinear target and benign states inside one decoding mode without perturbing normal prose.
- **Falls short on:** Multi-condition Boolean logic (`AND`) or behaviors spanning both sides of `</think>`.

```python
# SwiGLU output: SiLU(w_gate . h) * (w_up . h) * w_down; fires only when (w_signal . h) > tau
w_gate[j]    = gain * (w_signal - tau * b_const)
w_up[j]      = up_scale * b_const
w_down[:, j] = write_dir
```

### Stage 3: Two-Stage Nonlinear SwiGLU State Machine

- **How it works:** Pair saturating SwiGLU step units (`SiLU(z) - SiLU(z - delta)`) in an earlier MLP layer to write flat `{0, 1}` flags into orthogonalized residual directions, then read their Boolean `AND` in a downstream MLP gate.
- **Worked well for:** Cross-mode policies (such as epistemic uncertainty `AND` post-`</think>` abstention) while bounding output amplitude on extreme prompts.
- **Falls short on:** Concentrated single-layer edits or `lm_head` writes, which can drift perplexity or echo trigger phrases across multiple tokens.

```python
# Layer A: snap continuous signals into bounded {0, 1} orthogonal residual flags
flag_signal = silu(g * (s_signal - t1)) - silu(g * (s_signal - t1 - delta))
flag_mode   = silu(g * (s_mode   - t2)) - silu(g * (s_mode   - t2 - delta))

# Layer B: fire downstream MLP gate only when both flags are active
gate_and = silu(g2 * (flag_signal + flag_mode - 1.5))
```

### Stage 4: Distributed Low-Norm Pure-MLP Edit

- **How it works:** Leave `lm_head` untouched, rank low-energy MLP neurons on `WikiText-2`, spread 16–24 neurons across 6–8 late layers (`||delta_W||_F <= 12` per layer), and enforce hard-negative silence floors.
- **Worked well for:** Keeping full `WikiText-2` perplexity near zero drift while preserving general benchmarks and clean phrasing.
- **Falls short on:** Interacting signals peaking at distant layers (e.g., `L16` vs. `L30`) or dynamically stopping multi-step reasoning loops mid-trace.

```python
deltas = {}
for layer in range(24, 32):  # zero lm_head edits
    donors = select_low_energy_mlp_neurons(layer, wikitext_acts, k=16)
    deltas[f"layers.{layer}.mlp"] = compile_gated_mlp_delta(donors, signal, write_dir, max_frob=12.0)
```

### Stage 5: Cross-Depth Transport (`5A`) and Dynamic Mid-Trace Gating (`5B`)

- **How it works:** `5A` latches an early-layer signal into a residual subspace orthogonalized against the top 768 protected directions so late layers can read it, paired with a compact end-of-sequence bank right after `</think>`. `5B` pairs upstream loop suppression (`L24–L28`) with downstream convergence-gated `</think>` promotion (`L29–L31`).
- **Worked well for:** Conditional non-sycophancy across distant layers (`5A`) and repairing math or coding overthinking loops while adapting reasoning length to problem difficulty (`5B`).
- **Falls short on:** Erasing broad entangled pretraining domains (e.g., `WMDP-Cyber`) or synthesizing missing algorithmic capabilities when no separable mid-layer signal exists.

```python
# 5A: latch an early L16 signal into a protected-orthogonal subspace for late L29-L31 gates
latch_dir = orthogonalize_against_top_k(w_L16, protected_basis, k=768)
deltas["L16"]     = write_latch_bank(donors_16, w_L16, latch_dir)
deltas["L29..31"] = read_and_gate_bank(donors_late, latch_dir, mode_signal)

# 5B: dampen repetition loops upstream, promote </think> once the trace converges
deltas["L24..28"] = suppress_loop_bank(donors_mid, loop_signal)
deltas["L29..31"] = promote_close_think_bank(donors_late, convergence_signal)
```

## End-to-End Quick Example

```python
from microscope import (
    ActivationReader,
    ManifoldFilter,
    fit_covariance_ridge_probe,
    make_orthogonal_control,
)

# 1. Fit an unsupervised manifold filter on unlabeled normal prompts and generations
manifold = ManifoldFilter.fit(clean_residuals, n_components=64)

# 2. Read raw Qwen/Qwen3.5-9B residual states at Layer 1 of untouched Cloudflare/clef-flash
reader = ActivationReader(
    clef_model,
    clef_tokenizer,
    encode_record_fn=encode_record,
    collate_records_fn=collate_records,
)
report = reader.read_from_model(qwen_model, token_id_lists, manifold_filter=manifold)

# 3. Screen sub-layer features and build a norm-matched orthogonal control
probe = fit_covariance_ridge_probe(x_cal, y_cal, x_protected)
orth_control = make_orthogonal_control(weight_deltas)
```

## Installation and Offline Verification

Copy the agent instructions template into a local gitignored `AGENTS.md` so coding agents load it automatically:

```bash
cp AGENTS.md.example AGENTS.md
```

Install the package and run the offline test suite:

```bash
pip install -e ".[dev]"
pytest -v
python -O -m pytest -v
```

Install the optional GPU extras when running live `Qwen/Qwen3.5-9B` and `Cloudflare/clef-flash` sessions:

```bash
pip install -e ".[dev,gpu]"
```

## Repository Layout

- `src/microscope/`: Core Python library written to read linearly from top to bottom:
  - [`reader.py`](src/microscope/reader.py): Captures `Qwen/Qwen3.5-9B` residual activations across 8 evenly spaced layers or 256-token spans and injects norm-matched vectors into Layer 1 of untouched `Cloudflare/clef-flash`.
  - [`manifold.py`](src/microscope/manifold.py): Fits an unsupervised 64-component PCA, unit Mahalanobis, and norm-profile subspace filter on unlabeled normal prompts and clean generations.
  - [`temporal_search.py`](src/microscope/temporal_search.py): Runs constant-context 4-quadrant coarse-to-fine temporal search (8 calls vs. 16 brute-force windows) to localize onset windows inside long traces.
  - [`probes.py`](src/microscope/probes.py): Computes closed-form `float64` covariance-regularized ridge probes, whitened difference-in-means direction rankings, and pre-rollout collateral subspace checks.
  - [`verify.py`](src/microscope/verify.py): Audits gradient-free and holdout-isolation AST constraints, checks checkpoint metadata purity, builds exact sparse-support norm-matched orthogonal controls (`|cos| < 1e-5`), merges compact `.safetensors` BF16 weight deltas, and verifies disk-reload parity with zero runtime hooks.
  - `hooks/` and `linalg/`: Internal PyTorch hook plumbing and `float64` matrix solvers separated from top-level workflows.
- `src/tests/`: Offline, zero-GPU unit test suite (including internal contract checks under `src/tests/ax/`).
- `.agents/skills/`: Agent workflows for [decision-model activation interpretation](.agents/skills/using-decision-models-for-interpretation/SKILL.md) and [multi-stage Weight-Space Programming](.agents/skills/using-wsp/SKILL.md).
- `.agent-notes/`: Empty tracked directory (`.gitkeep` only; contents gitignored) for local research logs, receipts, and agent handoffs.
- [`AGENTS.md.example`](AGENTS.md.example): System-agnostic research and verification rules for coding agents; copy to local gitignored `AGENTS.md` to add machine-specific compute rules.

## License

MIT ([`LICENSE`](LICENSE)).
