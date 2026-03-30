"""Agent orchestrator: custom tool-calling loop over the OpenAI/Anthropic API.

This is the core of the system. It implements a multi-turn conversation
where the LLM decides which tools to call, receives results, and
iterates until it has enough information to produce a research memo.

Implements the tool-calling loop over the OpenAI API.
The loop sends messages, checks for tool calls, executes
them, appends results, and repeats until the LLM responds with text.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from fin_research_agent.agent.prompts import SYSTEM_PROMPT
from fin_research_agent.agent.tools import TOOL_DEFINITIONS
from fin_research_agent.analysis.divergence import DivergenceDetector
from fin_research_agent.analysis.sentiment import SentimentAnalyzer
from fin_research_agent.config import AppConfig, get_config
from fin_research_agent.data.market import MarketDataClient
from fin_research_agent.retrieval.retriever import FilingRetriever

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 15  # Safety cap on tool-calling loops
MAX_CONTEXT_CHARS = 80_000  # Truncate tool results to prevent context overflow


@dataclass
class AgentState:
    ticker: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_call_count: int = 0
    market_data: Any = None
    sentiment_data: list = field(default_factory=list)
    divergence_signals: list = field(default_factory=list)
    start_time: float = 0.0

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time


class ToolExecutionError(Exception):
    pass


class AgentOrchestrator:

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()

        self._llm = OpenAI(api_key=self.config.llm.openai_api_key)
        self._model = self.config.llm.model

        self._retriever: FilingRetriever | None = None
        self._market_client: MarketDataClient | None = None
        self._sentiment: SentimentAnalyzer | None = None
        self._divergence: DivergenceDetector | None = None

    def run(self, user_query: str, ticker: str | None = None) -> str:
        state = AgentState(
            ticker=ticker or "",
            start_time=time.time(),
        )

        state.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]

        logger.info("Agent started: %s", user_query[:100])

        # Tool-calling loop
        for iteration in range(MAX_ITERATIONS):
            response = self._call_llm(state.messages)
            message = response.choices[0].message

            # Append the assistant's response to conversation history
            state.messages.append(self._message_to_dict(message))

            # Check if the LLM wants to call tools
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    result = self._execute_tool(tool_call, state)
                    # Append tool result to conversation
                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": self._truncate(result),
                    })
                    state.tool_call_count += 1

                logger.info(
                    "Iteration %d: %d tool calls, elapsed %.1fs",
                    iteration,
                    len(message.tool_calls),
                    state.elapsed,
                )
            else:
                
                final_response = message.content or ""
                logger.info(
                    "Agent finished, %d tool calls in %.1fs",
                    state.tool_call_count,
                    state.elapsed,
                )
                return final_response

        # Safety: if we hit the iteration cap, return whatever we have
        logger.warning("Agent hit iteration cap (%d)", MAX_ITERATIONS)
        return state.messages[-1].get("content", "Analysis incomplete, iteration limit reached.")

    def run_streaming(self, user_query: str, ticker: str | None = None):
        state = AgentState(ticker=ticker or "", start_time=time.time())
        state.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]

        for iteration in range(MAX_ITERATIONS):
            response = self._call_llm(state.messages)
            message = response.choices[0].message
            state.messages.append(self._message_to_dict(message))

            if message.tool_calls:
                for tool_call in message.tool_calls:
                    args = json.loads(tool_call.function.arguments)
                    yield ("tool_call", {"tool": tool_call.function.name, "args": args})

                    result = self._execute_tool(tool_call, state)
                    state.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": self._truncate(result),
                    })
                    state.tool_call_count += 1

                    yield ("tool_result", {
                        "tool": tool_call.function.name,
                        "result_preview": result[:200],
                    })
            else:
                final = message.content or ""
                yield ("done", {
                    "final_text": final,
                    "tool_calls": state.tool_call_count,
                    "elapsed": state.elapsed,
                })
                return

    def _call_llm(self, messages: list[dict]) -> Any:
        return self._llm.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
            temperature=self.config.llm.temperature,
            max_tokens=self.config.llm.max_tokens,
        )

    def _execute_tool(self, tool_call: Any, state: AgentState) -> str:
        name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        logger.info("Executing tool: %s(%s)", name, json.dumps(args)[:200])

        try:
            if name == "search_filings":
                return self._tool_search_filings(args)
            elif name == "get_financial_metrics":
                return self._tool_financial_metrics(args, state)
            elif name == "analyze_sentiment":
                return self._tool_sentiment(args, state)
            elif name == "detect_divergences":
                return self._tool_divergences(args, state)
            elif name == "generate_memo":
                return self._tool_generate_memo(args, state)
            else:
                return f"Error: Unknown tool '{name}'"
        except Exception as e:
            logger.error("Tool %s failed: %s", name, e, exc_info=True)
            return f"Error executing {name}: {str(e)}"

    def _tool_search_filings(self, args: dict) -> str:
        if self._retriever is None:
            self._retriever = FilingRetriever(config=self.config.retriever)
        return self._retriever.retrieve(
            query=args["query"],
            filing_type=args.get("filing_type"),
            section=args.get("section"),
        )

    def _tool_financial_metrics(self, args: dict, state: AgentState) -> str:
        if self._market_client is None:
            self._market_client = MarketDataClient()
        ticker = args["ticker"]
        state.ticker = ticker
        snapshot = self._market_client.get_snapshot(ticker)
        state.market_data = snapshot
        return snapshot.to_context_string()

    def _tool_sentiment(self, args: dict, state: AgentState) -> str:
        if self._sentiment is None:
            self._sentiment = SentimentAnalyzer(config=self.config.sentiment)
        if self._retriever is None:
            self._retriever = FilingRetriever(config=self.config.retriever)

        ticker = args["ticker"]
        filing_type = args.get("filing_type", "10-K")

        # Retrieve section texts for sentiment analysis
        sections_context = self._retriever.retrieve_by_section(
            ticker=ticker,
            sections=["business", "risk_factors", "mda"],
            top_k_per_section=5,
        )

        section_sentiments = self._sentiment.analyze_sections(sections_context)
        state.sentiment_data = section_sentiments
        return self._sentiment.format_analysis(section_sentiments)

    def _tool_divergences(self, args: dict, state: AgentState) -> str:
        if self._divergence is None:
            self._divergence = DivergenceDetector()

        if state.market_data is None:
            return "Error: Call get_financial_metrics first to load market data."
        if not state.sentiment_data:
            return "Error: Call analyze_sentiment first to load sentiment data."

        signals = self._divergence.detect(
            market=state.market_data,
            sentiment=state.sentiment_data,
        )
        state.divergence_signals = signals
        return self._divergence.format_signals(signals)

    def _tool_generate_memo(self, args: dict, state: AgentState) -> str:
        return (
            f"Generate a comprehensive research memo for {args['ticker']}.\n"
            f"Research question: {args['research_question']}\n"
            f"Key findings from analysis:\n{args['key_findings']}\n\n"
            f"Structure the memo with: Executive Summary, Business Overview, "
            f"Financial Performance, Sentiment Analysis, Divergence Signals, "
            f"Risk Factors, and Conclusion. Be specific, cite data points, "
            f"and maintain a balanced analytical tone."
        )

    @staticmethod
    def _message_to_dict(message: Any) -> dict:
        msg: dict[str, Any] = {
            "role": message.role,
            "content": message.content,
        }
        if message.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]
        return msg

    @staticmethod
    def _truncate(text: str) -> str:
        if len(text) <= MAX_CONTEXT_CHARS:
            return text
        half = MAX_CONTEXT_CHARS // 2
        return (
            text[:half]
            + f"\n\n[...truncated {len(text) - MAX_CONTEXT_CHARS} chars...]\n\n"
            + text[-half:]
        )

    @property
    def retriever(self) -> FilingRetriever:
        if self._retriever is None:
            self._retriever = FilingRetriever(config=self.config.retriever)
        return self._retriever
