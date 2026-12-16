"""Interactive entry point: every user turn goes through the same pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from .config import CompactConfig
from .factory import build_agent
from .middleware import ContextCompactMiddleware
from .model import build_chat_models, load_model_settings


def _last_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = getattr(message, "text", None) or message.content
            if str(text).strip():
                return str(text)
    return "(no text response)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="context-compact",
        description="用 LangChain create_agent middleware 实现四步上下文压缩",
    )
    parser.add_argument("--workdir", default=".", help="工具操作的根目录（默认当前目录）")
    parser.add_argument("--thread", default="context-compact", help="checkpointer 线程 id")
    parser.add_argument("--quiet", action="store_true", help="不打印压缩过程日志")
    parser.add_argument(
        "--context-limit",
        type=int,
        default=None,
        help=(
            "上下文长度上限（字符）。第三步阈值是它的 80%%；"
            f"默认 {CompactConfig().context_char_limit}"
        ),
    )
    args = parser.parse_args(argv)

    settings = load_model_settings()
    model, summary_model = build_chat_models(settings)
    workdir = Path(args.workdir).resolve()

    config = CompactConfig()
    if args.context_limit is not None:
        config = replace(config, context_char_limit=args.context_limit)
        config.validate()

    agent, compacting, store = build_agent(
        model=model,
        summary_model=summary_model,
        workdir=workdir,
        config=config,
        verbose=not args.quiet,
    )

    print("Context Compact (LangChain create_agent middleware)")
    print(f"  model        : {settings.model}")
    print(f"  summary      : {settings.summary_model}")
    print(f"  endpoint     : {settings.base_url or 'https://api.openai.com/v1'}")
    print(f"  workdir      : {workdir}")
    print(
        f"  context limit: {config.context_char_limit} chars / "
        f"trigger at {config.context_trigger_chars}"
    )
    print(f"  transcripts  : {store.transcript_dir}")
    print(f"  tool results : {store.tool_results_dir}")
    print("输入问题回车发送，q 退出。\n")

    runtime_config = {"configurable": {"thread_id": args.thread}}
    while True:
        try:
            query = input("\033[36mcompact >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query.strip():
            continue
        if query.strip().lower() in {"q", "quit", "exit"}:
            break

        result = agent.invoke({"messages": [HumanMessage(query)]}, runtime_config)
        messages = result["messages"]
        estimate = ContextCompactMiddleware._estimate(messages)
        print()
        print(_last_text(messages))
        print(
            f"\033[90m[state] {len(messages)} messages, ~{estimate} chars; "
            f"compaction events so far: {len(compacting.events)}\033[0m\n"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
