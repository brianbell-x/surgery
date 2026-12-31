"""Internal contract helpers for public repository hygiene and API invariants.

Internal test infrastructure — do not modify unless changing public package contracts.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[3]

# Legacy pre-Layer-1 identifiers and unapproved project-coined terms that must stay out of public files.
BANNED_PUBLIC_TERMS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsubq\b", re.IGNORECASE),
    re.compile(r"gemini-decision-2", re.IGNORECASE),
    re.compile(r"\bStrataAdapter\b"),
    re.compile(r"\bKL_TOXIC\b"),
    re.compile(r"\bQuadScan\b"),
    re.compile(r"Blue\s+Dwarf", re.IGNORECASE),
    re.compile(r"Neural\s+Telescope", re.IGNORECASE),
    re.compile(r"\bcprot_lens\b"),
    re.compile(r"\bs1_microscope\b"),
    re.compile(r"\bVerdict\s+A\b"),
    re.compile(r"\bOPEN_PATCH_FRONTIER\b"),
    re.compile(r"Stall-After-Solving", re.IGNORECASE),
    re.compile(r"Contagion\s+Firewall", re.IGNORECASE),
    re.compile(r"Debunk\s+Gate", re.IGNORECASE),
)

PERSONAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\Users\\[^\\/\s'\"]+|/Users/[^/\s'\"]+|/home/[^/\s'\"]+)"
)

SECRET_TOKEN_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])AIza[0-9A-Za-z_\-]{16,}"
    r"|(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{16,}"
    r"|(?<![A-Za-z0-9_])(?:sk|ts|ghp|hf)[_-][A-Za-z0-9._\-]{12,})"
)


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
