"""The analysis agent's tools (`execute_python`, `get_skill`) and the per-run state they
share: configuration, REPL namespace, dialog log, acting-agent stack and step budget."""
import contextlib
import io
import os
import traceback
from pathlib import Path

from agents import function_tool

from . import ledger

_SKILLS_DIR = Path(__file__).parent / "skills"

# -- configuration -------------------------------------------------------------
# FLAT_BASELINE is the all-off configuration: what `configure(None)` resolves to, and
# the set of setting names configure() accepts.
FLAT_BASELINE: dict = {
    "ledger": False,            # provenance record appended to execute_python output
    "skills": "base",           # base | additional
    "topology": "flat",         # flat | orchestrated | adaptive
    "selector": "none",         # reserved; not implemented
    "discovery": False,         # find and install a package before analysing (discovery.py)
    "evolve": False,            # compose a skill for an unseen assay before analysing
                                # (skillmaker.py); requires discovery
}
# `discovery` adds no tool: its agents run before the analysis agent, and their findings
# reach it only through the system prompt's discovery note (prompts.set_discovery_note).

_config: dict = dict(FLAT_BASELINE)

# Topologies that build a multi-agent graph, defined once and read by prompts.py,
# topology.py and agent.py. `adaptive` builds the same agents as `orchestrated` but
# decides at run time, from the data, whether to dispatch them (topology._routing_guard).
MULTI_AGENT_TOPOLOGIES = ("orchestrated", "adaptive")

# The configuration the command-line entry point runs. `adaptive` lets the agent route
# itself on either an .h5ad or an .h5mu input.
DEPLOYMENT_DEFAULT: dict = {
    "ledger": True,
    "skills": "additional",
    "topology": "adaptive",
    "selector": "none",
    "discovery": False,                    # opt-in: adds several minutes before the analysis
    "evolve": False,                       # opt-in; requires discovery
}

# Persistent namespace across all execute_python calls within one Runner.run()
# session. Common scientific libraries are pre-imported on first use.
_repl_namespace: dict = {}
_repl_initialized: bool = False

_dialog_log_path: str | None = None

# Directory of the skills the skill maker wrote for this run (`<output>/discovery/evolved/`),
# set by skillmaker.attach(). configure() does not clear it; _skill_files() reads it only
# when the live config has `evolve` on.
_evolved_dir: Path | None = None


def set_evolved_dir(path: str | None) -> None:
    global _evolved_dir
    _evolved_dir = Path(path) if path else None


def evolved_dir() -> Path | None:
    return _evolved_dir

# Stack of agents currently acting (root ... innermost), maintained by the run hooks and
# used only to tag dialog-log entries in multi-agent topologies. A stack, so the tag
# returns to the parent when a specialist's nested run ends.
_agent_stack: list[str] = []
_current_agent: str | None = None


def push_agent(name: str) -> None:
    """A nested agent run has started (on_agent_start)."""
    global _current_agent
    _agent_stack.append(name)
    _current_agent = name


def pop_agent() -> None:
    """A nested agent run has ended (on_agent_end); restore its parent."""
    global _current_agent
    if _agent_stack:
        _agent_stack.pop()
    _current_agent = _agent_stack[-1] if _agent_stack else None


def restore_agent(name: str | None) -> None:
    """Force the acting agent back to `name`, discarding anything above it.

    `on_agent_end` does not reliably fire for a nested as_tool run, so
    topology._routing_guard calls this with the dispatcher when a specialist returns.
    """
    global _current_agent
    if name is None:
        _agent_stack.clear()
        _current_agent = None
        return
    if name in _agent_stack:
        del _agent_stack[_agent_stack.index(name) + 1:]
    else:
        _agent_stack.clear()
        _agent_stack.append(name)
    _current_agent = name


def _agent_tag() -> str:
    """Return `" @<agent>"` in a multi-agent topology and `""` otherwise.

    Gated on topology because the flat run also fires on_agent_start; flat logs carry
    no tag.
    """
    if _current_agent and _config.get("topology") in MULTI_AGENT_TOPOLOGIES:
        return f" @{_current_agent}"
    return ""


# -- shared step budget --------------------------------------------------------
# The SDK's max_turns bounds one Runner.run, and each nested as_tool run gets its own.
# This module-level counter is shared by every agent in the graph, so it bounds the
# whole run. agent.main() sets it for multi-agent topologies; None disables it.
_step_budget: int | None = None
_step_count: int = 0


def set_step_budget(n: int | None) -> None:
    """Bound total execute_python calls across all agents in this run."""
    global _step_budget, _step_count
    _step_budget = n
    _step_count = 0


def _reserve() -> int:
    """Steps held back for whoever owns the deliverable."""
    return max(3, (_step_budget or 0) // 4)


def _step_guard() -> str | None:
    """Return None when the call may proceed, or a refusal message once the shared
    budget is spent. Counts each call it permits.

    The same rule applies to every agent; the orchestrator's reserve is enforced at
    dispatch time instead (topology._routing_guard).
    """
    global _step_count
    if _step_budget is None:
        return None

    left = _step_budget - _step_count

    if left <= 0:
        return (
            "STEP BUDGET EXHAUSTED — this run has used all "
            f"{_step_budget} of its execution steps, so no further code will run.\n"
            "Write your final deliverable NOW using only what you already know. "
            "If you cannot, state plainly what is missing and stop."
        )
    _step_count += 1
    return None


def steps_remaining() -> int | None:
    return None if _step_budget is None else max(0, _step_budget - _step_count)


def _budget_notice() -> str:
    """A warning appended to the tool result once few steps remain; empty otherwise.

    It arrives while steps are still left, so the agent can save its deliverable before
    execute_python is refused.
    """
    left = steps_remaining()
    if left is None or left > max(3, _step_budget // 4):
        return ""
    if left == 0:
        return ""          # the refusal message covers this case
    return (f"\n\n[BUDGET] {left} execution step(s) remain of {_step_budget}. "
            f"Save your deliverable to disk now — once the budget is spent no further "
            f"code will run, and anything not yet written is lost.")


def configure(cfg: dict | None = None) -> dict:
    """Set the configuration for this run and reset all per-run state (REPL, ledger,
    agent stack, step count). Call before build_tools() and prompts.build().

    The dialog log path is not reset: entry points set it explicitly per run.
    """
    global _config, _repl_namespace, _repl_initialized, _current_agent, _step_count
    ledger.reset()
    _current_agent = None
    _agent_stack.clear()
    _step_count = 0          # the budget itself is set per run by agent.main()
    unknown = set(cfg or {}) - set(FLAT_BASELINE)
    if unknown:
        raise ValueError(
            f"Unknown config knob(s): {sorted(unknown)}. "
            f"Known knobs: {sorted(FLAT_BASELINE)}. (Did arms.yaml drift from tools.FLAT_BASELINE?)"
        )
    _config = dict(FLAT_BASELINE) | dict(cfg or {})

    # The skill maker runs inside the discovery sequence and needs its data report.
    if _config.get("evolve") and not _config.get("discovery"):
        raise ValueError("evolve=True requires discovery=True (the skill maker runs inside "
                         "the discovery sequence; see skill-evolve/PLAN.md).")

    # Fail rather than run silently without the requested skill tier.
    tier = _config.get("skills", "base")
    if tier not in ("base", "none") and not any((_SKILLS_DIR / tier).glob("*.md")):
        raise ValueError(
            f"skills='{tier}' but {_SKILLS_DIR / tier}/ contains no .md files — this arm "
            f"would run as flat_baseline and report a meaningless null delta."
        )

    _repl_namespace = {}
    _repl_initialized = False
    return dict(_config)


def get_config() -> dict:
    return dict(_config)


def set_dialog_log(path: str) -> None:
    global _dialog_log_path
    _dialog_log_path = path


def set_output_dir(path: str) -> None:
    plots_dir = f"{path}/plots"
    os.makedirs(plots_dir, exist_ok=True)
    _repl_namespace["output_dir"] = path
    _repl_namespace["plots_dir"] = plots_dir


def _append_dialog(section: str, content: str) -> None:
    if _dialog_log_path:
        with open(_dialog_log_path, "a") as f:
            f.write(f"{section}\n{content.strip()}\n\n")


def _ensure_initialized() -> None:
    global _repl_initialized
    if _repl_initialized:
        return
    exec(
        "import os\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import scanpy as sc\n"
        "import anndata as ad\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        # squidpy may fail to import in a discovery environment resolved around a
        # discovered method's version pins; that must not stop every execute_python call.
        "try:\n"
        "    import squidpy as sq\n"
        "except Exception as _sq_err:\n"
        "    sq = None\n"
        "    print(f'[note] squidpy unavailable in this environment ({_sq_err}); '\n"
        "          f'`sq` is None. Everything else is unaffected.')\n",
        _repl_namespace,
    )
    _repl_namespace["agent_message"] = lambda msg: None
    _repl_initialized = True


@function_tool
def execute_python(code: str) -> str:
    """Execute Python code in a persistent session.

    Variables assigned in one call are available in the next.
    np, pd, sc, ad, plt, os, sq are pre-imported.

    Use print() to return values — bare expressions produce no output.
    Save figures with plt.savefig(); plt.show() is a no-op.
    Returns the captured stdout, or a traceback on error.
    """
    # Shared step budget; a no-op when no budget is set (see set_step_budget).
    exhausted = _step_guard()
    if exhausted is not None:
        _append_dialog(f"[BUDGET]{_agent_tag()}", exhausted)
        return exhausted

    _ensure_initialized()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, _repl_namespace)
        output = buf.getvalue() or "(no output — use print() to return values)"
    except Exception:
        output = traceback.format_exc()
    tag = _agent_tag()   # "" in the flat topology
    _append_dialog(f"[CODE]{tag}", code)
    _append_dialog(f"[OUTPUT]{tag}", output)

    # Provenance record, appended only when the ledger is on.
    if _config.get("ledger"):
        state = ledger.observe(_repl_namespace)   # "" when nothing changed
        if state:
            _append_dialog(f"[STATE]{tag}", state)
            output = f"{output}\n\n{state}"

    # Empty unless a budget is set and running low.
    notice = _budget_notice()
    if notice:
        _append_dialog(f"[BUDGET]{tag}", notice.strip())
        output = f"{output}{notice}"

    return output


# -- skills --------------------------------------------------------------------

def _skill_tiers() -> list[str]:
    """Skill directories this configuration exposes: `base` alone, or `base` and `additional`."""
    return ["base"] if _config.get("skills", "base") == "base" else ["base", "additional"]


def _skill_files() -> dict[str, Path]:
    """Map skill name to path for the exposed tiers, plus this run's evolved skills."""
    found: dict[str, Path] = {}
    for tier in _skill_tiers():
        for path in sorted((_SKILLS_DIR / tier).glob("*.md")):
            found[path.stem] = path
    # Evolved skills join only when `evolve` is on. The glob is one level deep, so proposed
    # transforms in evolved/transforms/ are never exposed; a name that collides with a
    # hand-written skill is skipped.
    if _config.get("evolve") and _evolved_dir is not None and _evolved_dir.is_dir():
        for path in sorted(_evolved_dir.glob("*.md")):
            if path.stem not in found and path.stem != "README":
                found[path.stem] = path
    return found


@function_tool
def get_skill(skill_name: str | None = None) -> str:
    """Load a methodology skill guide, or list all available skills.

    Two-step usage:
      1. Call with no argument to get the menu of available skills and their
         descriptions. Do this during the LOAD SKILLS phase after planning.
      2. Call again with a specific skill_name to load the full guide for each
         skill relevant to your plan. Make one call per relevant skill type.

    If no skills are relevant to the task, skip this tool entirely after step 1.

    Args:
        skill_name: Name of the skill to load. Omit to list available skills.
    """
    files = _skill_files()
    available = sorted(files)
    tag = _agent_tag()   # "" in the flat topology

    if skill_name is None:
        lines = ["Available skills:"]
        for name in available:
            text_lines = files[name].read_text().split("\n")
            use_for = next(
                (l[len("use_for:"):].strip() for l in text_lines[:5] if l.startswith("use_for:")),
                text_lines[0].lstrip("# ").strip(),
            )
            lines.append(f"  - \"{name}\": {use_for}")
        menu = "\n".join(lines)
        _append_dialog(f"[SKILL]{tag}", f"MENU\n{menu}")
        return menu

    if skill_name in files:
        content = files[skill_name].read_text()
        _append_dialog(f"[SKILL]{tag}", f"LOADED: {skill_name}")
        return content

    msg = f"Skill '{skill_name}' not found. Available: {available}."
    _append_dialog(f"[SKILL]{tag}", f"NOT FOUND: {skill_name} — available: {available}")
    return msg


# -- tool registry -------------------------------------------------------------

def build_tools(cfg: dict | None = None) -> list:
    """The tool list for a configuration; a component that is off contributes no tool."""
    cfg = cfg if cfg is not None else _config
    tools = [execute_python]
    if cfg.get("skills", "base") != "none":
        tools.append(get_skill)
    return tools


# Both tools, for callers that import the list directly.
all_tools = [execute_python, get_skill]
