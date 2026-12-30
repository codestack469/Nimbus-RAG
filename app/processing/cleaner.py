"""Text cleaning and normalization preserving Markdown tables and headings."""

import re
import unicodedata

PAGE_BANNER_RE = re.compile(
    r"^(?:Page\s+\d+|Nimbus Retail\s*\(fictional\)[^\n]*|\d{1,3})$",
    re.IGNORECASE,
)


def clean_text(raw_text: str) -> str:
    """Normalize Unicode, standardize line endings, strip page boilerplate, keep tables intact."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")

    cleaned_lines: list[str] = []
    blank_streak = 0

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            blank_streak += 1
            if blank_streak <= 1 and cleaned_lines:
                cleaned_lines.append("")
            continue

        blank_streak = 0
        if PAGE_BANNER_RE.match(line):
            continue

        # Collapse repeated internal spaces except inside Markdown table cells
        if line.startswith("|") and line.endswith("|"):
            normalized = re.sub(r"[ \t]+", " ", line)
        else:
            normalized = re.sub(r"[ \t]+", " ", line)

        # Collapse exact consecutive duplicate lines (common in overprinted PDF headings)
        if cleaned_lines and cleaned_lines[-1] == normalized:
            continue

        cleaned_lines.append(normalized)

    joined = "\n".join(cleaned_lines).strip()
    return _dedupe_repeated_sentences(joined)


def _dedupe_repeated_sentences(text: str) -> str:
    """Collapse identical back-to-back sentences inside boilerplate blocks (e.g. handbooks)."""
    out_blocks: list[str] = []
    for block in text.split("\n\n"):
        lines = block.splitlines()
        if any(ln.startswith("|") and ln.endswith("|") for ln in lines):
            out_blocks.append(block)
            continue
        # Only collapse within prose paragraphs when consecutive sentences match verbatim
        joined = " ".join(lines)
        parts = re.split(r"(?<=[.!?])\s+", joined)
        deduped: list[str] = []
        seen_in_block: set[str] = set()
        for p in parts:
            s = p.strip()
            if not s:
                continue
            if s in seen_in_block:
                continue
            seen_in_block.add(s)
            deduped.append(s)
        out_blocks.append(" ".join(deduped))
    return "\n\n".join(out_blocks).strip()
