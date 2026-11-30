"""Run one ConTexture analysis: the run loop with its logging hooks, and the command-line
entry point."""
import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from agents import Agent, Runner, RunConfig, MaxTurnsExceeded, RunHooks
from agents.extensions.models.litellm_provider import LitellmProvider

from . import prompts
import json as _json

from . import tools
from . import topology


class _ToolLogger(RunHooks):
    """Run hooks that write the dialog log and record per-call token usage.
    Observer only: they never change what the agent does."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict] = []
        self.stream_path: str | None = None   # set once output_dir is known

    async def on_llm_end(self, context, agent, response) -> None:
        # Accounting must never break a run.
        try:
            u = getattr(response, "usage", None)
            if u is None:
                return
            # Cached input tokens are recorded separately because providers bill them at a
            # different rate; reasoning tokens are billed as output.
            ind = getattr(u, "input_tokens_details", None)
            outd = getattr(u, "output_tokens_details", None)
            self.calls.append({
                "agent": getattr(agent, "name", None),
                "requests": getattr(u, "requests", None),
                "input_tokens": getattr(u, "input_tokens", None),
                "cached_input_tokens": getattr(ind, "cached_tokens", None),
                "output_tokens": getattr(u, "output_tokens", None),
                "reasoning_tokens": getattr(outd, "reasoning_tokens", None),
                "total_tokens": getattr(u, "total_tokens", None),
            })
            # Append each call as it happens: the summary is written in a `finally`, which
            # does not run if the process is killed.
            if self.stream_path:
                with open(self.stream_path, "a") as fh:
                    fh.write(_json.dumps(self.calls[-1]) + "\n")
        except Exception:
            pass

    def usage_summary(self) -> dict:
        def tot(k):
            return sum(c[k] or 0 for c in self.calls if c.get(k) is not None)
        cached = tot("cached_input_tokens")
        return {
            "model_calls": len(self.calls),
            "requests": tot("requests"),
            "input_tokens": tot("input_tokens"),
            "cached_input_tokens": cached,
            # input tokens billed at the full rate
            "uncached_input_tokens": tot("input_tokens") - cached,
            "output_tokens": tot("output_tokens"),
            "reasoning_tokens": tot("reasoning_tokens"),
            "total_tokens": tot("total_tokens"),
            "per_call": self.calls,
        }

    async def on_agent_start(self, context, agent) -> None:
        # Track the acting agent so tools.py can tag dialog-log entries; the tag and the
        # [AGENT-START] line appear only in multi-agent topologies.
        tools.push_agent(agent.name)
        if tools.get_config().get("topology") in tools.MULTI_AGENT_TOPOLOGIES:
            tools._append_dialog("[AGENT-START]", agent.name)

    async def on_agent_end(self, context, agent, output) -> None:
        # A (possibly nested) agent run finished; restore its parent as current.
        tools.pop_agent()

    async def on_tool_start(self, context, agent, tool) -> None:
        import json as _json
        name = getattr(context, "tool_name", None) or getattr(tool, "name", str(tool))
        raw = getattr(context, "tool_arguments", "") or ""
        try:
            parsed = _json.loads(raw)
            args = _json.dumps(parsed, indent=2, ensure_ascii=False)
        except Exception:
            args = raw
        tools._append_dialog("[TOOL]", f"{name}(\n{args}\n)")


def _extract_message_text(item) -> str:
    content = getattr(getattr(item, "raw_item", None), "content", None) or []
    parts = [block.text for block in content if hasattr(block, "text")]
    return "\n".join(parts).strip()

load_dotenv()

# Any LiteLLM model string works (e.g. "gpt-4o", "gemini/gemini-2.5-pro") once the
# provider's API key is set.
DEFAULT_MODEL = "anthropic/claude-sonnet-4-6"


async def main(
    data_path: str,
    goal: str,
    output_dir: str,
    model: str,
    max_turns: int = 30,
    config: dict | None = None,
) -> None:
    """Run one analysis, writing the dialog log and token usage to `output_dir`.

    `config` holds the component settings (see tools.FLAT_BASELINE); None means all off.
    """
    # configure() first: it resets the REPL namespace that set_output_dir() writes into.
    cfg = tools.configure(config)

    # max_turns bounds only the root run, so multi-agent topologies also get a step
    # budget shared by every agent in the graph.
    if cfg.get("topology") in tools.MULTI_AGENT_TOPOLOGIES:
        tools.set_step_budget(max_turns)

    # One hooks instance, shared by the root run and every nested as_tool run, so the
    # whole graph writes one dialog log. Built first because specialists need it.
    hooks = _ToolLogger()

    agent = topology.build_root_agent(cfg, model, hooks=hooks)

    prompt = (
        f"Goal: {goal}\n"
        f"Data: {data_path}\n"
        f"Output directory: {output_dir}\n\n"
        f"Begin the analysis."
    )

    tools.set_output_dir(output_dir)
    tools.set_dialog_log(f"{output_dir}/dialog_log.txt")
    if hasattr(hooks, "stream_path"):
        hooks.stream_path = f"{output_dir}/usage.jsonl"

    from datetime import datetime
    tools._append_dialog(
        "[SESSION]",
        f"timestamp : {datetime.now().isoformat(timespec='seconds')}\n"
        f"model     : {model}\n"
        f"data      : {data_path}\n"
        f"output_dir: {output_dir}\n"
        f"goal      : {goal}\n"
        f"config    : {cfg}\n"
        f"prompt_sha: {prompts.sha(cfg)}\n"
        f"fragments : {prompts.fragment_names(cfg) or '(none — base prompt verbatim)'}\n"
        f"skills    : {sorted(tools._skill_files())}\n"
        f"tools     : {[t.name for t in tools.build_tools(cfg)]}",
    )

    try:
        streamed = Runner.run_streamed(
            agent,
            prompt,
            run_config=RunConfig(model_provider=LitellmProvider(),
                                 model_settings=topology._settings_for(model)),
            max_turns=max_turns,
            hooks=hooks,
        )
        async for event in streamed.stream_events():
            if (
                event.type == "run_item_stream_event"
                and event.name == "message_output_created"
            ):
                text = _extract_message_text(event.item)
                if text:
                    tools._append_dialog("[AGENT]", text)
        print(streamed.final_output)
    except MaxTurnsExceeded:
        print("Agent stopped: max turns reached. Pipeline may be incomplete.")
        print(f"Check partial outputs in: {output_dir}")
    finally:
        # Written in `finally` so runs that stop early still record their usage.
        try:
            import json as _json
            summary = hooks.usage_summary() if hasattr(hooks, "usage_summary") else {}
            summary.update({"model": model, "output_dir": output_dir,
                            "config": cfg, "max_turns": max_turns})
            with open(f"{output_dir}/usage.json", "w") as fh:
                _json.dump(summary, fh, indent=2)
            tools._append_dialog(
                "[USAGE]",
                f"model_calls: {summary.get('model_calls')}  "
                f"input: {summary.get('input_tokens')} "
                f"(cached {summary.get('cached_input_tokens')})  "
                f"output: {summary.get('output_tokens')} "
                f"(reasoning {summary.get('reasoning_tokens')})  "
                f"total: {summary.get('total_tokens')}")
        except Exception as e:
            print(f"[usage] could not write usage.json: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="contexture run",
                                     description="Run one ConTexture analysis in the terminal.")
    parser.add_argument("data_path", help="Path to input .h5ad or .h5mu file")
    parser.add_argument("goal", help='Research goal, e.g. "identify cell types"')
    # Default output goes to the working directory, not into the installed package.
    parser.add_argument("--output-dir", default=str(Path.cwd() / "contexture-output"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="LiteLLM model string")
    parser.add_argument(
        "--topology", default=None, choices=["flat", "orchestrated", "adaptive"],
        help="Override the deployment default (adaptive: the agent inspects the data "
             "and routes itself). 'flat' = single agent; 'orchestrated' = always "
             "dispatch per modality, which is wrong for single-modality input.",
    )
    parser.add_argument(
        "--max-turns", type=int, default=30,
        help="Turn budget for the whole graph. run_arm.py uses 45 for benchmark arms; "
             "match it when comparing a CLI run against one.",
    )
    parser.add_argument(
        "--discovery", action="store_true",
        help="Method discovery: before the analysis, a data reporter describes the data, a "
             "planner writes the plan and names any step that needs a method not installed, "
             "and a method discovery agent searches the literature and GitHub for one, installs "
             "and tests it. With conda and `contexture setup-discovery`, the install goes into a "
             "fresh environment copy for this run only. Off by default.",
    )
    parser.add_argument(
        "--evolve", action="store_true",
        help="Skill evolution (requires --discovery): before the analysis, a skill maker "
             "composes a methodology guide for an assay no skill covers, from the existing "
             "skills and the platform transformations, tests its code on the data, and adds it "
             "to this run's skill menu. Off by default.",
    )
    parser.add_argument(
        "--discovery-model", default=None, metavar="MODEL",
        help="The model for the data reporter, the skill maker and the method discovery agent "
             "(the planner always runs on --model). Default: the same as --model. The paper's "
             "runs used anthropic/claude-opus-5 for these three. A DISCOVERY_REPORTER_MODEL, "
             "SKILL_MAKER_MODEL or DISCOVERY_SCOUT_MODEL variable set in the environment wins "
             "over the default, and this option wins over both.",
    )
    args = parser.parse_args()
    if args.evolve and not args.discovery:
        parser.error("--evolve requires --discovery (the skill maker runs inside the "
                     "discovery sequence)")

    cfg = dict(tools.DEPLOYMENT_DEFAULT)
    if args.topology:
        cfg["topology"] = args.topology
    if args.discovery:
        cfg["discovery"] = True
    if args.evolve:
        cfg["evolve"] = True

    if cfg.get("discovery"):
        import os
        import sys

        from . import discovery, discoveryenv                        # noqa: E402
        # Models for the three discovery agents: --discovery-model sets all three;
        # otherwise a variable already set wins, then the analysis model.
        for var in ("DISCOVERY_REPORTER_MODEL", "SKILL_MAKER_MODEL", "DISCOVERY_SCOUT_MODEL"):
            if args.discovery_model:
                os.environ[var] = args.discovery_model
            else:
                os.environ.setdefault(var, args.model)
        if not discovery.in_discovery_env():
            print("[DISCOVERY] " + discoveryenv.explain())   # also exports CONDA_EXE when found
        tools.set_output_dir(args.output_dir)
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        tools.set_dialog_log(f"{args.output_dir}/dialog_log.txt")
        env_python = discovery.bootstrap(
            data_path=args.data_path, goal=args.goal, output_dir=args.output_dir,
            evolve=bool(cfg.get("evolve")), model=args.model)
        if env_python:
            print(f"[DISCOVERY] re-executing under {env_python}")
            # Restart as `python -m contexture.agent` in the per-run environment clone, with
            # a copy of this package on PYTHONPATH (discoveryenv.exec_in).
            discoveryenv.exec_in(env_python, args.output_dir, sys.argv[1:])
            # exec_in does not return. bootstrap() short-circuits on the way back in.

        if cfg.get("evolve"):
            from . import skillmaker                                  # noqa: E402
            ev = skillmaker.attach(args.output_dir)
            print(f"[EVOLVE] status={(ev or {}).get('status', 'no_report')} "
                  f"skills={sorted((ev or {}).get('skills', {}))}")

        report = asyncio.run(discovery.run_scout(
            goal=args.goal, data_path=args.data_path, output_dir=args.output_dir,
            model=args.model))
        # The note goes into the system prompt, beside the other installed-package lines.
        prompts.set_discovery_note(discovery.scout_note(report))
        (Path(args.output_dir) / "discovery" / "prompt_note.txt").write_text(
            (prompts.discovery_note() or "") + "\n")      # the note as given; the prompt is never logged
        print(f"[DISCOVERY] status={report['status']} "
              f"chosen={report.get('chosen') or '(none)'}")

    try:
        asyncio.run(main(
            data_path=args.data_path,
            goal=args.goal,
            output_dir=args.output_dir,
            model=args.model,
            max_turns=args.max_turns,
            config=cfg,
        ))
    finally:
        if cfg.get("discovery"):
            from . import discovery                                  # noqa: E402
            discovery.restore_input(args.output_dir)
