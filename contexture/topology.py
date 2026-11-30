"""Build the agent graph the Runner drives, selected by the `topology` setting.

`flat` builds one OmicsAgent. `orchestrated` builds an Orchestrator that delegates
per-modality preparation to a ModalitySpecialist through Agent.as_tool and performs the
cross-modal step itself. `adaptive` builds the same graph and guards the delegation tool
so that a specialist starts only when the shared session holds two or more modalities.
"""
import dataclasses

from agents import Agent, RunConfig
from agents.model_settings import ModelSettings
from agents.extensions.models.litellm_provider import LitellmProvider

from . import ledger
from . import prompts
from . import tools

# Turn limit for each nested specialist run (the SDK default is 10). The orchestrator
# uses the outer max_turns passed to Runner.run.
_SPECIALIST_MAX_TURNS = 18


# Required for token accounting: on the streaming path LiteLLM requests usage only when
# include_usage is set; otherwise the SDK silently records zero tokens.
_USAGE_SETTINGS = ModelSettings(include_usage=True)


# Per-model extra request arguments, keyed on the model id without its provider prefix.
_MODEL_QUIRKS: dict[str, dict] = {}
# GPT-5.6 models reject function tools on the chat-completions endpoint when LiteLLM sets
# reasoning_effort, so they are sent through the Responses API. Only the string passed to
# LiteLLM changes; the recorded model id does not.
_MODEL_ROUTE = {"gpt-5.6-luna": "openai/responses/gpt-5.6-luna",
                "gpt-5.6-sol": "openai/responses/gpt-5.6-sol",
                "gpt-5.6-terra": "openai/responses/gpt-5.6-terra"}


def route_model(model: str) -> str:
    """Return the model string to pass to LiteLLM; unchanged except for GPT-5.6 models."""
    return _MODEL_ROUTE.get(model.split("/")[-1], model)


# Anthropic caches a prompt only when asked. A request-level ephemeral cache_control
# (passed through ModelSettings.extra_args) lets each turn re-read the resent transcript
# at the cached-input price.
_ANTHROPIC_CACHE = {"cache_control": {"type": "ephemeral"}}


def _settings_for(model) -> ModelSettings:
    """Model settings: usage accounting, Anthropic prompt caching and any per-model arguments."""
    name = str(model or "")
    extra: dict = {}
    quirk = _MODEL_QUIRKS.get(name.split("/")[-1])
    if quirk:
        extra.update(quirk)
    if name.startswith("anthropic/"):
        extra.update(_ANTHROPIC_CACHE)
    if not extra:
        return _USAGE_SETTINGS
    return dataclasses.replace(_USAGE_SETTINGS, extra_args=extra)


settings_for = _settings_for   # public name used by discovery.py and skillmaker.py


def _nested_run_config(model: str) -> RunConfig:
    """Run config for nested as_tool runs. Without an explicit LitellmProvider they fall
    back to the SDK's OpenAI provider; the model settings record their token usage."""
    return RunConfig(model_provider=LitellmProvider(), model_settings=_settings_for(model))


# -- adaptive routing ----------------------------------------------------------
# Delegation is cross-modal, so it needs at least two modalities.
_MIN_MODALITIES = 2


def inspect_shared() -> dict:
    """Describe the data loaded in the shared REPL, read from the objects themselves.

    Returns {"var", "kind", "mods", "n"}, where n is the modality count (0 when nothing
    is loaded, 1 for an AnnData, len(mod) for a MuData). MuData is checked first because
    its modalities are themselves AnnData objects.
    """
    ns = getattr(tools, "_repl_namespace", None) or {}
    items = [(k, v) for k, v in list(ns.items()) if not k.startswith("_")]

    for name, obj in items:
        try:
            if ledger._is_mudata(obj):
                mods = list(obj.mod)
                return {"var": name, "kind": "MuData", "mods": mods, "n": len(mods)}
        except Exception:
            continue

    for name, obj in items:
        try:
            if ledger._is_anndata(obj):
                return {"var": name, "kind": "AnnData", "mods": [], "n": 1}
        except Exception:
            continue

    return {"var": None, "kind": None, "mods": [], "n": 0}


def _refusal(tool_name: str, rec: dict) -> str:
    """The message returned instead of starting a sub-agent: what was observed, why the
    call was refused, and what to do instead."""
    if rec["n"] == 0:
        return (
            f"ROUTING REFUSED — `{tool_name}` did not run and no sub-agent was started.\n"
            "No AnnData/MuData is loaded in the shared session yet, so the number of "
            "modalities is unknown and delegation cannot be routed.\n"
            "Do STEP 1 (INSPECT) first: load the data into a stable variable with "
            "execute_python, print the modalities and shapes, and print the ROUTING line."
        )
    mods = f", modalities {rec['mods']}" if rec["mods"] else ""
    return (
        f"ROUTING REFUSED — `{tool_name}` did not run and no sub-agent was started.\n"
        f"The shared session holds {rec['kind']} `{rec['var']}` with "
        f"n_modalities={rec['n']}{mods}. This is path=single: there is no second "
        "modality to prepare separately and nothing to integrate across.\n"
        "Prepare this one modality yourself with execute_python (load guidance with "
        "get_skill), then verify and write the deliverable. "
        f"Do not call `{tool_name}` again for this dataset."
    )


def _routing_guard(tool):
    """Wrap a delegation tool so it runs only when the shared session holds at least
    _MIN_MODALITIES modalities, and only while the step budget is above the reserve.

    Replaces `on_invoke_tool` in place rather than using dataclasses.replace(), which
    could drop the private fields that mark the tool as an agent tool.
    """
    inner = tool.on_invoke_tool
    name = tool.name

    async def _invoke(ctx, input_json: str):
        # The budget reserve is enforced at dispatch: only the orchestrator reaches this
        # point, so the agent that writes the deliverable is never blocked.
        left = tools.steps_remaining()
        if left is not None and left <= tools._reserve():
            msg = (
                f"DISPATCH REFUSED — only {left} execution steps remain of "
                f"{tools._step_budget}, which are reserved for you to finish.\n"
                "Do not start another specialist. Integrate what has already been "
                "prepared, then write the final deliverable to disk yourself, now."
            )
            tools._append_dialog("[ROUTING]", f"REFUSED {name} — budget reserve ({left} left)")
            return msg

        rec = inspect_shared()
        if rec["n"] < _MIN_MODALITIES:
            tools._append_dialog(
                "[ROUTING]",
                f"REFUSED {name} — path=single (n_modalities={rec['n']}, "
                f"var={rec['var']}, kind={rec['kind']}); no sub-agent started",
            )
            return _refusal(name, rec)
        tools._append_dialog(
            "[ROUTING]",
            f"ALLOWED {name} — path=multi ({rec['kind']} `{rec['var']}`, "
            f"n_modalities={rec['n']}, modalities={rec['mods']})",
        )
        # Restore the dispatcher as the acting agent when the specialist returns, since
        # on_agent_end does not reliably fire for nested as_tool runs.
        dispatcher = tools._current_agent
        try:
            return await inner(ctx, input_json)
        finally:
            tools.restore_agent(dispatcher)

    tool.on_invoke_tool = _invoke
    return tool


def build_root_agent(cfg: dict, model: str, hooks=None) -> Agent:
    """Build the agent the Runner drives for this configuration.

    The model string is routed once here, so every agent in the graph uses the same route.
    """
    model = route_model(model)
    if cfg.get("topology", "flat") not in tools.MULTI_AGENT_TOPOLOGIES:
        # Flat topology: one agent with the assembled base prompt.
        return Agent(
            name="OmicsAgent",
            instructions=prompts.build(cfg),
            tools=tools.build_tools(cfg),
            model=model,
        )
    return _build_orchestrated(cfg, model, hooks)


def _build_orchestrated(cfg: dict, model: str, hooks) -> Agent:
    # `adaptive` builds the same graph and adds the runtime routing guard.
    guard = cfg.get("topology") == "adaptive"
    base_tools = tools.build_tools(cfg)   # [execute_python, get_skill]

    # One generic specialist, called once per modality named in its input. All agents
    # share the REPL namespace, so specialists modify the loaded object in place.
    specialist = Agent(
        name="ModalitySpecialist",
        instructions=prompts.build_role("modality_specialist", cfg),
        tools=base_tools,
        model=model,
    )
    prepare_modality = specialist.as_tool(
        tool_name="prepare_modality",
        tool_description=(
            "Delegate per-modality preparation to a modality specialist. Call ONCE "
            "PER MODALITY. Pass a short instruction that names exactly ONE modality "
            "to prepare and the variable holding the shared object, e.g. \"Prepare "
            "the 'rna' modality of the shared object `mdata`: QC, normalize, HVG, "
            "PCA + neighbors.\" The specialist operates on the SHARED in-memory "
            "object, so its work persists for you and the other specialists."
        ),
        run_config=_nested_run_config(model),
        max_turns=_SPECIALIST_MAX_TURNS,
        hooks=hooks,
    )
    if guard:
        prepare_modality = _routing_guard(prepare_modality)

    # The orchestrator performs the cross-modal step itself.
    orch_tools = [prepare_modality, *base_tools]

    return Agent(
        name="Orchestrator",
        instructions=prompts.build_role("orchestrator", cfg),
        tools=orch_tools,
        model=model,
    )
