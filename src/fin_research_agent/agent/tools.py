"""Tool definitions (JSON schema) for the agent."""

from __future__ import annotations

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_filings",
            "description": (
                "Search SEC filings (10-K, 10-Q, 8-K) for a company using "
                "semantic search over a vector database of indexed filing text. "
                "Use this to find specific information about a company's business, "
                "risk factors, financial discussion, or any other filing content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Natural language search query. Be specific about what "
                            "information you need, e.g. 'revenue growth drivers' or "
                            "'cybersecurity risk factors' rather than just the company name."
                        ),
                    },
                    "filing_type": {
                        "type": "string",
                        "enum": ["10-K", "10-Q", "8-K"],
                        "description": "Filter by filing type. 10-K for annual, 10-Q for quarterly.",
                    },
                    "section": {
                        "type": "string",
                        "enum": ["business", "risk_factors", "mda", "financial_statements", "full_text"],
                        "description": "Filter by filing section.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_financial_metrics",
            "description": (
                "Retrieve current market data and fundamental financial metrics "
                "for a stock ticker. Returns price performance, valuation ratios "
                "(P/E, EV/EBITDA, P/B), profitability metrics (ROE, margins), "
                "and risk metrics (volatility, debt ratios)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. 'AAPL', 'MSFT', 'GOOGL'.",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_sentiment",
            "description": (
                "Run FinBERT sentiment analysis on SEC filing sections. Returns "
                "per-section sentiment scores (positive/negative/neutral), polarity, "
                "and a summary of management tone. Requires that filings have already "
                "been ingested for this company."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol.",
                    },
                    "filing_type": {
                        "type": "string",
                        "enum": ["10-K", "10-Q"],
                        "description": "Which filing type to run sentiment on.",
                        "default": "10-K",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_divergences",
            "description": (
                "Identify cross-signal divergences between quantitative market data "
                "and qualitative filing sentiment. Detects: (1) bullish divergence "
                "(stock down but sentiment positive), (2) bearish divergence (stock "
                "up but sentiment cautious), (3) risk escalation (risk factor language "
                "intensifying), (4) tone shifts in MDA vs. prior quarter. This is the "
                "most analytically valuable tool, use it after gathering both market "
                "data and sentiment to produce actionable insights."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol.",
                    },
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_memo",
            "description": (
                "Generate the final structured research memo. Call this LAST, after "
                "you have gathered all relevant data from the other tools. The memo "
                "synthesizes filing content, financial metrics, sentiment analysis, "
                "and divergence signals into a formatted research report."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol.",
                    },
                    "research_question": {
                        "type": "string",
                        "description": (
                            "The user's original question or research focus. "
                            "The memo will be structured around answering this."
                        ),
                    },
                    "key_findings": {
                        "type": "string",
                        "description": (
                            "Your synthesis of the key findings from all prior tool "
                            "calls. Include specific data points, sentiment scores, "
                            "and divergence signals."
                        ),
                    },
                },
                "required": ["ticker", "research_question", "key_findings"],
            },
        },
    },
]
