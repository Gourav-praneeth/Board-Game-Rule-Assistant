"""
app.py

Streamlit UI for the Catan rules assistant. The deployment downloads the
official public rulebook and builds the ignored vector store on first startup.
"""

import html
import os

import streamlit as st

from ingest import prepare_vector_store
from query import answer_question, load_vector_store


EXAMPLE_QUESTIONS = [
    "What happens when I roll a 7?",
    "Where can I build a settlement?",
    "How does the longest road work?",
]

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,650&family=IBM+Plex+Mono:wght@500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --harbor: #143642;
    --wheat: #E3B341;
    --brick: #B75237;
    --parchment: #F7F1DF;
    --ink: #1C262B;
}

.stApp {
    background:
        radial-gradient(circle at 78% 8%, rgba(227, 179, 65, .16), transparent 24rem),
        linear-gradient(180deg, #fbf8ed 0%, var(--parchment) 100%);
    color: var(--ink);
}

html, body, [class*="css"] {
    font-family: "IBM Plex Sans", sans-serif;
}

.block-container {
    max-width: 860px;
    padding-top: 3.4rem;
    padding-bottom: 5rem;
}

.hero {
    display: grid;
    grid-template-columns: 76px 1fr;
    gap: 1.2rem;
    align-items: center;
    margin-bottom: .7rem;
}

.brand-mark {
    width: 72px;
    height: 80px;
    display: grid;
    place-items: center;
    color: white;
    background: var(--brick);
    clip-path: polygon(50% 0, 96% 25%, 96% 75%, 50% 100%, 4% 75%, 4% 25%);
    font: 600 1.7rem "IBM Plex Mono", monospace;
    transform: rotate(-4deg);
}

.eyebrow {
    color: var(--brick);
    font: 500 .72rem "IBM Plex Mono", monospace;
    letter-spacing: .14em;
    text-transform: uppercase;
    margin-bottom: .35rem;
}

.hero h1 {
    color: var(--harbor);
    font: 650 clamp(2.25rem, 7vw, 4.3rem)/.98 "Fraunces", serif;
    letter-spacing: -.04em;
    margin: 0;
}

.intro {
    max-width: 650px;
    color: #526066;
    font-size: 1.03rem;
    line-height: 1.65;
    margin: .8rem 0 1.7rem 92px;
}

.source-row {
    display: flex;
    flex-wrap: wrap;
    gap: .45rem;
    margin-top: .8rem;
}

.source-chip {
    border: 1px solid rgba(20, 54, 66, .24);
    border-radius: 999px;
    color: var(--harbor);
    background: rgba(255, 255, 255, .48);
    padding: .28rem .65rem;
    font: 500 .69rem "IBM Plex Mono", monospace;
}

[data-testid="stSidebar"] {
    background: var(--harbor);
}

[data-testid="stSidebar"] * {
    color: #f7f1df;
}

[data-testid="stSidebar"] h2 {
    font-family: "Fraunces", serif;
}

[data-testid="stChatMessage"] {
    border-radius: 14px;
    border: 1px solid rgba(20, 54, 66, .09);
    background: rgba(255, 255, 255, .46);
    padding: .3rem .6rem;
}

.stButton > button {
    border: 1px solid rgba(20, 54, 66, .2);
    border-radius: 999px;
    background: transparent;
    color: var(--harbor);
    min-height: 2.7rem;
}

.stButton > button:hover {
    border-color: var(--brick);
    color: var(--brick);
}

@media (max-width: 640px) {
    .block-container { padding-top: 2rem; }
    .hero { grid-template-columns: 58px 1fr; gap: .8rem; }
    .brand-mark { width: 56px; height: 63px; font-size: 1.25rem; }
    .intro { margin-left: 0; }
}
</style>
"""


def configure_api_key():
    """Copy a Streamlit Cloud secret into the environment used by LangChain."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (FileNotFoundError, KeyError):
        return
    os.environ["OPENAI_API_KEY"] = api_key


@st.cache_resource(show_spinner=False)
def get_vector_store():
    configure_api_key()
    prepare_vector_store()
    return load_vector_store()


def ask_question(question, vector_store=None):
    store = vector_store if vector_store is not None else get_vector_store()
    return answer_question(question, store)


def render_sources(sources):
    unique_sources = {
        (str(source["source"]), str(source["page"])) for source in sources
    }
    chips = "".join(
        (
            '<span class="source-chip">'
            f"{html.escape(source)} · p. {html.escape(page)}"
            "</span>"
        )
        for source, page in sorted(unique_sources)
    )
    st.markdown(f'<div class="source-row">{chips}</div>', unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="Catan Rules Assistant",
        page_icon="🎲",
        layout="centered",
    )
    st.markdown(STYLES, unsafe_allow_html=True)

    with st.sidebar:
        st.header("How it settles a rule")
        st.markdown(
            """
            **1 · Find**

            Searches the official rulebook for the closest passages.

            **2 · Answer**

            Uses only those passages—never general model knowledge.

            **3 · Verify**

            Shows the source pages so you can check the ruling.
            """
        )
        st.divider()
        st.caption("Powered by OpenAI embeddings, ChromaDB, and GPT-4o-mini.")

    st.markdown(
        """
        <div class="hero">
            <div class="brand-mark">7</div>
            <div>
                <div class="eyebrow">Official rules · cited answers</div>
                <h1>Settle the rule,<br>not the argument.</h1>
            </div>
        </div>
        <p class="intro">
            Ask a Catan rules question. Every answer is grounded in the
            official rulebook and points back to the relevant pages.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    example_question = None
    if not st.session_state.messages:
        columns = st.columns(len(EXAMPLE_QUESTIONS))
        for column, example in zip(columns, EXAMPLE_QUESTIONS):
            if column.button(example, use_container_width=True):
                example_question = example

    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=message["avatar"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input("Ask about building, trading, the robber…")
    question = question or example_question
    if not question:
        return

    st.session_state.messages.append(
        {"role": "user", "content": question, "avatar": "🙂"}
    )
    with st.chat_message("user", avatar="🙂"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🎲"):
        try:
            with st.spinner("Checking the rulebook…"):
                result = ask_question(question)
            st.markdown(result["answer"])
            render_sources(result["sources"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "avatar": "🎲",
                }
            )
        except Exception:
            st.error(
                "The rulebook service could not answer right now. "
                "Check the deployment secret and try again."
            )


if __name__ == "__main__":
    main()
