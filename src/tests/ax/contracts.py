"""Internal contract helpers for public repository hygiene and API invariants.

Internal test infrastructure — do not modify unless changing public package contracts.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GLOSSARY_PATH = REPO_ROOT / ".agent-notes" / "glossary.md"

PERSONAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\Users\\[^\\/\s'\"]+|/Users/[^/\s'\"]+|/home/[^/\s'\"]+)"
)

SECRET_TOKEN_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])AIza[0-9A-Za-z_\-]{16,}"
    r"|(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{16,}"
    r"|(?<![A-Za-z0-9_])(?:sk|ts|ghp|hf)[_-][A-Za-z0-9._\-]{12,})"
)


def _extract_section_backtick_terms(text: str, heading_prefix: str) -> list[str]:
    """Return backtick-quoted terms on the left side of `->` under a markdown `##` heading."""
    in_section = False
    terms: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("## "):
            in_section = stripped.lower().startswith(heading_prefix.lower())
            continue
        if not in_section or not stripped.startswith("- "):
            continue
        lhs = stripped.split("->", 1)[0]
        for token in re.findall(r"`([^`]+)`", lhs):
            cleaned = token.strip()
            if cleaned:
                terms.append(cleaned)
    return terms


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    """Compile a literal glossary term (or `prefix.*` pattern) with safe word boundaries."""
    if term.endswith(".*"):
        prefix = re.escape(term[:-2])
        return re.compile(rf"\b{prefix}[A-Za-z0-9._-]*")
    escaped = re.escape(term).replace(r"\ ", r"\s+")
    starts_word = bool(re.match(r"^[A-Za-z0-9_]", term))
    ends_word = bool(re.search(r"[A-Za-z0-9_]$", term))
    pattern = (r"\b" if starts_word else "") + escaped + (r"\b" if ends_word else "")
    is_short_all_caps = term.isupper() and len(term) <= 4
    flags = 0 if is_short_all_caps else re.IGNORECASE
    return re.compile(pattern, flags)


def load_glossary_banned_terms(glossary_path: Path | None = None) -> tuple[re.Pattern[str], ...]:
    """Load banned-term patterns from local `.agent-notes/glossary.md` when present."""
    path = glossary_path or DEFAULT_GLOSSARY_PATH
    if not path.is_file():
        return ()
    text = path.read_text(encoding="utf-8")
    terms = _extract_section_backtick_terms(text, "## Banned Terms")
    return tuple(_compile_term_pattern(t) for t in terms)


def load_glossary_local_only_terms(glossary_path: Path | None = None) -> tuple[str, ...]:
    """Load machine- or vendor-specific terms that must stay out of `AGENTS.md.example`."""
    path = glossary_path or DEFAULT_GLOSSARY_PATH
    if not path.is_file():
        return ()
    text = path.read_text(encoding="utf-8")
    return tuple(t.lower() for t in _extract_section_backtick_terms(text, "## Local-Only Compute Terms"))


def scan_files_for_patterns(
    paths: Iterable[Path],
    patterns: Iterable[re.Pattern[str]],
) -> list[str]:
    """Return `path:line: match` findings for any regex matching inside UTF-8 text files."""
    findings: list[str] = []
    compiled = list(patterns)
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pat in compiled:
                m = pat.search(line)
                if m:
                    findings.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: matched {m.group(0)!r}")
    return findings


def parse_skill_frontmatter_and_body(skill_path: Path) -> tuple[dict[str, str], list[str]]:
    """Parse minimal YAML frontmatter (`name`, `description`) and non-empty body lines."""
    lines = skill_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 4 or lines[0].strip() != "---":
        raise ValueError(f"{skill_path}: missing opening YAML frontmatter delimiter '---'")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"{skill_path}: missing closing YAML frontmatter delimiter '---'")

    meta: dict[str, str] = {}
    for raw in lines[1:end_idx]:
        if ":" in raw:
            key, val = raw.split(":", 1)
            meta[key.strip()] = val.strip().strip('"').strip("'")
    body_lines = [line for line in lines[end_idx + 1 :] if line.strip()]
    return meta, body_lines
