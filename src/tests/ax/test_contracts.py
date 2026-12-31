"""Internal contract verification suite (`ax`).

Enforces public API exports, gradient-free purity, zero legacy/jargon leakage,
skill formatting and conciseness, secret/path hygiene, and `python -O` safety.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import microscope
from microscope.verify import audit_no_grad_scripts
from tests.ax.contracts import (
    BANNED_PUBLIC_TERMS,
    PERSONAL_PATH_RE,
    REPO_ROOT,
    SECRET_TOKEN_RE,
    parse_skill_frontmatter_and_body,
    scan_files_for_patterns,
)

REQUIRED_SKILLS = (
    "using-decision-models-for-interpretation",
    "using-wsp",
)


def _public_tracked_files() -> list[Path]:
    files: list[Path] = []
    for rel in ("README.md", "AGENTS.md.example", "pyproject.toml"):
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    files.extend(sorted((REPO_ROOT / "src" / "microscope").rglob("*.py")))
    skills_root = REPO_ROOT / ".agents" / "skills"
    if skills_root.is_dir():
        files.extend(sorted(skills_root.rglob("*.md")))
    return files


def test_public_exports_and_version_contract() -> None:
    assert isinstance(microscope.__version__, str) and microscope.__version__
    for name in microscope.__all__:
        assert hasattr(microscope, name), f"Missing exported symbol: {name}"
    for submod in ("reader", "manifold", "temporal_search", "probes", "verify"):
        mod = importlib.import_module(f"microscope.{submod}")
        assert hasattr(mod, "__all__") and len(mod.__all__) > 0


def test_all_library_modules_pass_no_grad_ast_audit_and_have_no_runtime_asserts() -> None:
    py_files = sorted((REPO_ROOT / "src" / "microscope").rglob("*.py"))
    assert len(py_files) >= 8
    rep = audit_no_grad_scripts(py_files)
    assert rep.passed is True, f"AST purity violations: {rep.violations}"

    assert_hits: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                assert_hits.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not assert_hits, f"Avoid load-bearing assert statements in library code: {assert_hits}"


def test_zero_banned_legacy_or_coined_terms_in_public_surface() -> None:
    hits = scan_files_for_patterns(_public_tracked_files(), BANNED_PUBLIC_TERMS)
    assert not hits, f"Banned legacy/jargon terms found:\n" + "\n".join(hits)


def test_zero_personal_paths_or_secrets_in_public_surface() -> None:
    hits = scan_files_for_patterns(_public_tracked_files(), (PERSONAL_PATH_RE, SECRET_TOKEN_RE))
    assert not hits, f"Personal path or secret leak found:\n" + "\n".join(hits)


def test_agents_skills_exist_are_concise_and_have_valid_frontmatter() -> None:
    for skill_name in REQUIRED_SKILLS:
        skill_path = REPO_ROOT / ".agents" / "skills" / skill_name / "SKILL.md"
        assert skill_path.is_file(), f"Missing required skill: {skill_path}"
        meta, body_lines = parse_skill_frontmatter_and_body(skill_path)
        assert meta.get("name") == skill_name
        assert meta.get("description") and len(meta["description"]) >= 20
        assert len(body_lines) <= 12, f"{skill_name} exceeds 12 body lines ({len(body_lines)})"


def test_root_layout_and_agent_notes_gitkeep_contract() -> None:
    assert (REPO_ROOT / ".agent-notes" / ".gitkeep").is_file()
    assert (REPO_ROOT / "AGENTS.md.example").is_file()
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "pyproject.toml").is_file()
    for retired in ("s1_microscope", "spt", "tests", "case_studies", "docs", "findings", "site", ".env"):
        assert not (REPO_ROOT / retired).exists(), f"Retired path still exists at root: {retired}"

    # Verify agents template carries no personal GPU-provider or model-vendor instructions
    example_text = (REPO_ROOT / "AGENTS.md.example").read_text(encoding="utf-8").lower()
    for personal_word in ("prime intel", "colab-acct", "beam serverless", "gemini neon", "anthropic"):
        assert personal_word not in example_text, f"Personal workflow leaked into AGENTS.md.example: {personal_word}"
