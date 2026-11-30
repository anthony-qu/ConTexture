"""Assemble system prompts from one base prompt and optional clauses.

`prompts/base_prompt.txt` carries `{{marker}}` lines: each is replaced by a clause or a
run-time note when its component is on, and removed when it is off. The module also
provides the role prompts and a digest of a configuration's full prompt text.
"""
import hashlib
import re
from pathlib import Path

from . import tools   # for MULTI_AGENT_TOPOLOGIES; tools.py does not import prompts

PROMPT_DIR = Path(__file__).parent / "prompts"
BASE_PROMPT = PROMPT_DIR / "base_prompt.txt"
ROLE_DIR = PROMPT_DIR / "roles"

# -- clause markers ------------------------------------------------------------
# Each `{{marker}}` in base_prompt.txt is replaced by a clause file when its predicate
# holds, and its whole line is removed otherwise. `discovery_clause` has no file: it is
# filled at run time with the notes set by set_discovery_note() and set_evolve_note().
CLAUSE_DIR = PROMPT_DIR / "clauses"


def _is_multi(cfg: dict) -> bool:
    return cfg.get("topology") in tools.MULTI_AGENT_TOPOLOGIES


# marker name -> (predicate over cfg, clause file stem or None for a runtime value).
# Order here is irrelevant; position in base_prompt.txt is what places the text.
_MARKERS: dict = {
    # The notes are module globals, so _note_for also gates each on its setting.
    "discovery_clause":  (lambda cfg: bool(_note_for(cfg)), None),
    "topology_clause_1": (_is_multi, "topology_clause_1"),
    "topology_clause_2": (_is_multi, "topology_clause_2"),
    "topology_clause_3": (_is_multi, "topology_clause_3"),
    "adapt_clause_1":    (lambda cfg: cfg.get("topology") == "adaptive", "adapt_clause_1"),
    "ledger_clause_1":   (lambda cfg: bool(cfg.get("ledger")), "ledger_clause_1"),
}


# -- discovery note ------------------------------------------------------------
# A package found by the method scout is an environment fact, so it goes into the
# system prompt beside the other installed-package lines rather than into the goal text.
# DISCOVERY_SENTINEL is not read by prompt assembly, which uses `discovery_clause`.
DISCOVERY_SENTINEL = "{{DISCOVERY_NOTE}}\n"

_discovery_note: str | None = None


def set_discovery_note(note: str | None) -> None:
    """Record what the method scout found, for the system prompt's discovery marker.

    Set once per run, before the agent is built. None removes the line.
    """
    global _discovery_note
    _discovery_note = note or None


def discovery_note() -> str | None:
    return _discovery_note


# -- skill-evolution note ------------------------------------------------------
# When the skill maker wrote a skill for this run, the analysis agent is told so in the
# system prompt, beside the scout's note. Included only when `evolve` is on.
_evolve_note: str | None = None


def set_evolve_note(note: str | None) -> None:
    """Record what the skill maker wrote, for the system prompt.
    Set once per run by skillmaker.attach(); None removes the line."""
    global _evolve_note
    _evolve_note = note or None


def evolve_note() -> str | None:
    return _evolve_note


def _note_for(cfg: dict) -> str:
    """The discovery marker's text: the scout's note, the skill maker's note, both, or
    an empty string. Each is included only when its setting is on and the note is set;
    an empty string removes the marker line."""
    parts = []
    if cfg.get("discovery") and discovery_note():
        parts.append(discovery_note().strip("\n"))
    if cfg.get("discovery") and cfg.get("evolve") and evolve_note():
        parts.append(evolve_note().strip("\n"))
    return "\n".join(parts)


def _clause_text(stem: str) -> str:
    """Read one clause file. A missing file raises rather than yielding an empty clause."""
    path = CLAUSE_DIR / f"{stem}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt clause missing: {path}. base_prompt.txt references it via a "
            f"{{{{{stem}}}}} marker."
        )
    return path.read_text()


def _fill_markers(text: str, cfg: dict) -> str:
    """Resolve every {{marker}} in the base prompt.

    On: replaced by its text, with continuation lines indented to the marker's column.
    Off: the entire line is removed, so no empty bullet remains. An unknown marker raises.
    """
    out = []
    for line in text.split("\n"):
        m = re.search(r"\{\{([^}]+)\}\}", line)
        if not m:
            out.append(line)
            continue
        name = m.group(1).strip()
        if name not in _MARKERS:
            raise KeyError(
                f"base_prompt.txt uses an unknown marker {{{{{name}}}}}. "
                f"Known: {sorted(_MARKERS)}"
            )
        predicate, stem = _MARKERS[name]
        if not predicate(cfg):
            continue
        body = _note_for(cfg) if stem is None else _clause_text(stem)
        body = (body or "").strip("\n")
        if not body:
            continue
        prefix = line[:m.start()]
        indent = " " * len(prefix)
        lines = [l.rstrip() for l in body.split("\n")]
        pad = min((len(l) - len(l.lstrip()) for l in lines[1:] if l.strip()), default=0)
        out.append(prefix + lines[0].lstrip())
        out.extend(indent + l[pad:] if l.strip() else "" for l in lines[1:])
    return "\n".join(out)


def build(cfg: dict) -> str:
    """The system prompt for this configuration: base_prompt.txt with its markers resolved.
    With every component off, all marker lines are removed."""
    return _fill_markers(BASE_PROMPT.read_text(), cfg).rstrip() + "\n"


# -- role prompts --------------------------------------------------------------
# Role prompts carry role and scope only; methodology stays in skills/ (via get_skill).

def roles(cfg: dict) -> list[str]:
    """The roles a configuration uses: none for the flat topology (it uses build()),
    the orchestrator and the modality specialist for a multi-agent topology."""
    if cfg.get("topology") not in tools.MULTI_AGENT_TOPOLOGIES:
        return []
    return ["orchestrator", "modality_specialist"]


def build_role(role: str, cfg: dict) -> str:
    """The system prompt for one role in a multi-agent configuration.

    The orchestrator uses build(cfg), the base prompt with the topology markers on;
    every other role reads its own file in prompts/roles/.
    """
    if role == "orchestrator":
        return build(cfg)
    path = ROLE_DIR / f"{role}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Role prompt missing: {path}. Every orchestrated role except "
            f"`orchestrator` needs a .txt in prompts/roles/."
        )
    return path.read_text()


def build_scout_role() -> str:
    """The method scout's prompt (discovery mode), read by discovery.run_scout().

    Not part of roles(): the scout runs before the analysis agents, has its own tools
    and takes no clauses.
    """
    path = ROLE_DIR / "method_scout.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Scout prompt missing: {path}. discovery=True needs it."
        )
    return path.read_text()


def build_reporter_role() -> str:
    """The data reporter's prompt (discovery mode), read by discovery.run_reporter().
    Not part of roles(), like the scout's."""
    path = ROLE_DIR / "data_reporter.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Data reporter prompt missing: {path}. discovery=True needs it."
        )
    return path.read_text()


def build_skill_maker_role() -> str:
    """The skill maker's prompt (discovery mode with evolve on), read by
    skillmaker.run_skill_maker(). Not part of roles(), like the scout's."""
    path = ROLE_DIR / "skill_maker.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Skill maker prompt missing: {path}. evolve=True needs it."
        )
    return path.read_text()


def build_planner_role() -> str:
    """The planner's prompt (discovery mode), read by discovery.run_planner().
    Not part of roles(), like the scout's."""
    path = ROLE_DIR / "planner.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Planner prompt missing: {path}. discovery=True needs it."
        )
    return path.read_text()


def _effective_prompt_text(cfg: dict) -> str:
    """The full instruction text of this configuration's agents, the input to sha().

    The assembled prompt for the flat topology, or the concatenated role prompts for a
    multi-agent one; the discovery-mode prompts are appended when discovery is on.
    """
    rs = roles(cfg)
    text = build(cfg) if not rs else "\n\n".join(
        f"=== {r} ===\n{build_role(r, cfg)}" for r in rs)
    if cfg.get("discovery"):
        text = (f"{text}\n\n=== method_scout ===\n{build_scout_role()}"
                f"\n\n=== data_reporter ===\n{build_reporter_role()}"
                f"\n\n=== planner ===\n{build_planner_role()}")
    # The skill maker's prompt is included only when evolve is on.
    if cfg.get("discovery") and cfg.get("evolve"):
        text = f"{text}\n\n=== skill_maker ===\n{build_skill_maker_role()}"
    return text


def sha(cfg: dict) -> str:
    """Short digest of this configuration's full prompt text, recorded in each run's log."""
    return hashlib.sha256(_effective_prompt_text(cfg).encode()).hexdigest()[:12]


def fragment_names(cfg: dict) -> list[str]:
    """Names of the markers whose predicate holds for this configuration, recorded in
    the run log's [SESSION] header."""
    return [n for n, (pred, _stem) in _MARKERS.items() if pred(cfg)]