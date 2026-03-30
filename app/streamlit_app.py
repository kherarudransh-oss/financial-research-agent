"""Streamlit interface for the research agent."""

import streamlit as st

from fin_research_agent.agent.orchestrator import AgentOrchestrator
from fin_research_agent.config import get_config
from fin_research_agent.data.edgar import EdgarClient
from fin_research_agent.data.processing import DocumentProcessor
from fin_research_agent.retrieval.vectorstore import VectorStore

st.set_page_config(
    page_title="Financial Research Agent",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Financial Research Agent")
st.caption(
    "LLM-powered equity research with RAG over SEC filings, "
    "FinBERT sentiment analysis, and cross-signal divergence detection."
)


@st.cache_resource
def init_config():
    return get_config()


@st.cache_resource
def init_vector_store():
    config = init_config()
    return VectorStore(config=config.retriever)


@st.cache_resource
def init_agent():
    config = init_config()
    return AgentOrchestrator(config)


config = init_config()
vector_store = init_vector_store()
agent = init_agent()

with st.sidebar:
    st.header("📁 Filing Ingestion")
    st.markdown("Index SEC filings before running research queries.")

    ticker_input = st.text_input("Ticker Symbol", value="AAPL", max_chars=10)
    filing_types = st.multiselect(
        "Filing Types",
        options=["10-K", "10-Q", "8-K"],
        default=["10-K", "10-Q"],
    )
    max_filings = st.slider("Max Filings", min_value=1, max_value=30, value=10)

    if st.button("Ingest Filings", type="primary", use_container_width=True):
        with st.status(f"Ingesting filings for {ticker_input.upper()}...", expanded=True) as status:
            try:
                st.write("Resolving CIK and fetching filing list...")
                with EdgarClient(config=config.edgar) as client:
                    filings = client.get_recent_filings(
                        ticker=ticker_input,
                        filing_types=filing_types,
                        max_filings=max_filings,
                    )
                    st.write(f"Found {len(filings)} filings. Downloading...")

                    for i, filing in enumerate(filings):
                        client.download_filing(filing)
                        st.write(f"  [{i+1}/{len(filings)}] {filing.filing_type} ({filing.filed_date})")

                st.write("Chunking and embedding...")
                processor = DocumentProcessor(config=config.retriever)
                chunks = processor.process_filings(filings)

                st.write(f"Indexing {len(chunks)} chunks into vector store...")
                vector_store.upsert_chunks(chunks)

                status.update(label="Ingestion complete!", state="complete")
                st.success(
                    f"Indexed {len(filings)} filings, {len(chunks)} chunks "
                    f"for {ticker_input.upper()}"
                )

            except Exception as e:
                status.update(label="Ingestion failed", state="error")
                st.error(f"Error: {e}")

    st.divider()
    stats = vector_store.get_collection_stats()
    st.metric("Indexed Documents", stats["document_count"])

st.header("🔍 Research Query")

query = st.text_area(
    "Ask a research question",
    placeholder="e.g., Analyze Apple's risk factors and compare management tone with recent stock performance",
    height=100,
)

col1, col2 = st.columns([1, 4])
with col1:
    ticker_hint = st.text_input("Ticker (optional)", max_chars=10)
with col2:
    pass

if st.button("Run Research", type="primary", disabled=not query):
    # Progress tracking
    progress_container = st.container()
    memo_container = st.container()

    with progress_container:
        st.subheader("Agent Progress")
        progress_placeholder = st.empty()
        tool_log: list[str] = []

        with st.spinner("Agent is researching..."):
            for event_type, data in agent.run_streaming(
                query, ticker_hint or None
            ):
                if event_type == "tool_call":
                    tool_log.append(f"🔧 Calling **{data['tool']}**: {data['args']}")
                    progress_placeholder.markdown("\n\n".join(tool_log))

                elif event_type == "tool_result":
                    tool_log.append(f"  ✅ {data['tool']} returned ({data['result_preview'][:80]}...)")
                    progress_placeholder.markdown("\n\n".join(tool_log))

                elif event_type == "done":
                    with memo_container:
                        st.subheader("📋 Research Memo")
                        st.markdown(data["final_text"])
                        st.divider()
                        st.caption(
                            f"Completed in {data['elapsed']:.1f}s "
                            f"with {data['tool_calls']} tool calls"
                        )
