"""
app.py

Simple Gradio UI so you have something interviewers can actually click and
try, rather than just reading code. Deploy for free on Hugging Face Spaces:
    1. Create a new Space (SDK: Gradio)
    2. Push this repo to it (include chroma_db/ or rebuild it on start)
    3. Add OPENAI_API_KEY as a Space secret
"""

import gradio as gr

from query import answer_question, load_vector_store

vector_store = load_vector_store()


def respond(question, history):
    result = answer_question(question, vector_store)
    sources_str = "\n".join(
        f"- {s['source']}, page {s['page']}" for s in result["sources"]
    )
    return f"{result['answer']}\n\n**Sources:**\n{sources_str}"


demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="Catan Rules Assistant",
    description=(
        "Ask any Catan rules question. Answers are grounded in the official "
        "rulebook (and FAQ/errata if included) with citations."
    ),
    examples=[
        "Can I build a settlement on any empty intersection?",
        "What happens when I roll a 7?",
        "Can I trade resources I don't have yet?",
    ],
)

if __name__ == "__main__":
    demo.launch()
