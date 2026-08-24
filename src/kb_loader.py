"""
Loads knowledge-base markdown files, parses YAML front matter, and splits
each document into heading-level chunks with metadata attached.

Design choice: we chunk by ## heading section rather than fixed character
windows. Policy documents are naturally organized by heading, and keeping
a heading section intact preserves the context needed for a citation
("filename + relevant heading") and avoids splitting a rule across two
chunks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Chunk:
    doc_id: str  # front-matter document_id, e.g. RET-2026-01
    filename: str  # e.g. 01-returns-policy-current.md
    heading: str  # e.g. "Standard return window"
    text: str  # the chunk body (heading + paragraphs under it)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_label(self) -> str:
        """Human/eval-friendly citation string: filename + heading."""
        return f"{self.filename} — {self.heading}"


FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)


def _split_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    match = FRONT_MATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta_raw, body = match.groups()
    meta = yaml.safe_load(meta_raw) or {}
    return meta, body


def _chunk_body_by_heading(body: str) -> list[tuple[str, str]]:
    """Split markdown body into (heading, text) pairs on '## ' headings.

    Content before the first '## ' heading (e.g. the '# Title' line and any
    intro text) is attached to a synthetic 'Overview' heading so it is not
    dropped.
    """
    lines = body.split("\n")
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    result = []
    for heading, body_lines in sections:
        text = "\n".join(body_lines).strip()
        if text:
            result.append((heading, text))
    return result


def load_knowledge_base(kb_dir: str | Path) -> list[Chunk]:
    """Load every .md file in kb_dir and return a flat list of Chunks."""
    kb_dir = Path(kb_dir)
    chunks: list[Chunk] = []

    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _split_front_matter(raw)
        doc_id = meta.get("document_id", path.stem)

        for heading, text in _chunk_body_by_heading(body):
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    filename=path.name,
                    heading=heading,
                    text=text,
                    metadata=meta,
                )
            )

    return chunks


if __name__ == "__main__":
    # Quick manual sanity check when run directly.
    cs = load_knowledge_base(Path(__file__).parent.parent / "knowledge-base")
    print(f"Loaded {len(cs)} chunks from knowledge base")
    for c in cs[:5]:
        print(f"- [{c.filename}] {c.heading} (status={c.metadata.get('status')})")
