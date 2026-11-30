"""Parse a run's `dialog_log.txt` into sections for the web page.

A section starts with a whole-line `[TAG]` or `[TAG] @Agent` header that follows a blank line or
starts the file. Requiring the blank line keeps lines such as `[STATE] turn 9` inside a section
from being read as headers.
"""
from __future__ import annotations

import re
from pathlib import Path

_HEADER = re.compile(r"^\[([A-Z][A-Z0-9_-]*)\](?: @(\S+))?$")


def parse(text: str) -> list[dict]:
    """Split transcript text into sections of {kind, agent, text}."""
    sections: list[dict] = []
    current: dict | None = None
    body: list[str] = []
    prev_blank = True
    for line in text.split("\n"):
        m = _HEADER.match(line) if prev_blank else None
        if m:
            if current is not None:
                current["text"] = "\n".join(body).strip("\n")
                sections.append(current)
            current = {"kind": m.group(1), "agent": m.group(2)}
            body = []
        elif current is not None:
            body.append(line)
        prev_blank = line.strip() == ""
    if current is not None:
        current["text"] = "\n".join(body).strip("\n")
        sections.append(current)
    return sections


def read(path: Path) -> list[dict]:
    """Parse the file, holding back a final section that may still be being written.

    Every section ends with a blank line, so a file that does not end in one is mid-write.
    """
    try:
        text = path.read_text(errors="replace")
    except FileNotFoundError:
        return []
    sections = parse(text)
    if sections and not text.endswith("\n\n"):
        sections.pop()
    return sections
