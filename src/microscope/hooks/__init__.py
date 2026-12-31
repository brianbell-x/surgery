"""Internal PyTorch hook utilities for residual extraction and Layer-1 activation injection."""

from microscope.hooks.clef import (
    DEFAULT_INJECT_ALPHA,
    DEFAULT_INJECT_LAYER,
    VALID_INJECT_MODES,
    build_placeholder_state,
    find_placeholder_slots,
    inject_and_score_clef,
    normalize_clef_questions,
)
from microscope.hooks.residuals import (
    DEFAULT_SPACED_LAYERS,
    count_registered_hooks,
    extract_residual_activations,
    resolve_transformer_layers,
    strided_indices,
)

__all__ = [
    "DEFAULT_INJECT_ALPHA",
    "DEFAULT_INJECT_LAYER",
    "DEFAULT_SPACED_LAYERS",
    "VALID_INJECT_MODES",
    "build_placeholder_state",
    "count_registered_hooks",
    "extract_residual_activations",
    "find_placeholder_slots",
    "inject_and_score_clef",
    "normalize_clef_questions",
    "resolve_transformer_layers",
    "strided_indices",
]
