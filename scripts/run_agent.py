"""Run the research agent from the command line."""

from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from fin_research_agent.agent.orchestrator import AgentOrchestrator
from fin_research_agent.config import get_config

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the financial research agent")
    parser.add_argument("--query", required=True, help="Research question")
    parser.add_argument("--ticker", default=None, help="Optional ticker hint")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--output", default=None, help="Save memo to file")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    config = get_config()
    agent = AgentOrchestrator(config)

    console.print(Panel(args.query, title="Research Query", border_style="blue"))
    console.print()

    # Stream tool calls for visibility
    tool_count = 0
    final_text = ""

    for event_type, data in agent.run_streaming(args.query, args.ticker):
        if event_type == "tool_call":
            tool_count += 1
            console.print(
                f"  [dim]🔧 [{tool_count}] {data['tool']}[/dim]"
                f"  [dim italic]{str(data['args'])[:80]}[/dim italic]"
            )
        elif event_type == "tool_result":
            console.print(f"  [green]✓[/green] [dim]{data['result_preview'][:60]}...[/dim]")
        elif event_type == "done":
            final_text = data["final_text"]
            console.print()
            console.print(Panel(
                f"[green]{data['tool_calls']} tool calls[/green] in "
                f"[blue]{data['elapsed']:.1f}s[/blue]",
                title="Complete",
                border_style="green",
            ))

    # Display memo
    console.print()
    console.print(Markdown(final_text))

    # Optionally save to file
    if args.output:
        with open(args.output, "w") as f:
            f.write(final_text)
        console.print(f"\n[dim]Memo saved to {args.output}[/dim]")


if __name__ == "__main__":
    main()
