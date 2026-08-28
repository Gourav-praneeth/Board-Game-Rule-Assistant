# Catan Rules Assistant (RAG)

[![Tests](https://github.com/Gourav-praneeth/Board-Game-Rule-Assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Gourav-praneeth/Board-Game-Rule-Assistant/actions/workflows/tests.yml)

A retrieval-augmented question-answering bot grounded in the official Catan
rulebook (and FAQ/errata), built to practice production RAG patterns:
chunking strategy, retrieval, citation, and evaluation.

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-...
```

Download the official Catan base game rulebook PDF from
[catan.com/understand-catan/game-rules](https://www.catan.com/understand-catan/game-rules)
(the "Game Rules & Almanac" PDF) into a `data/` folder — it's left out of
this repo since it's Catan Studio's copyrighted material, but it's free to
download directly from them. Then build the vector store:

```bash
python ingest.py
```

## Usage

CLI:
```bash
python query.py
```

Web UI:
```bash
streamlit run app.py
```

Evaluation:
```bash
python eval.py --save results.json
```

Automated tests (no OpenAI calls):
```bash
pip install -r requirements-dev.txt
pytest
```

## Deployment

This repository is configured for
[Streamlit Community Cloud](https://share.streamlit.io/):

1. Connect the GitHub repository and select `app.py` as the entry point.
2. Open **Advanced settings → Secrets** and add:
   ```toml
   OPENAI_API_KEY = "your-key"
   ```
3. Deploy the app.

The rulebook PDF and generated Chroma index remain excluded from Git. When an
index is absent, the app downloads the official public rulebook directly from
catan.com and builds it during startup.

## Design decisions

- **Chunking**: `RecursiveCharacterTextSplitter` with structural separators
  (section breaks → paragraphs → sentences), chunk_size=800, overlap=150.
  Rulebooks pack exceptions right next to the rule they modify, so naive
  fixed-size chunking without overlap tends to sever a rule from its own
  caveat — this was the main early source of wrong answers.
- **Citations**: every answer must reference the source excerpt (file +
  page). This mirrors how production RAG systems reduce hallucination risk
  and makes wrong answers easy to spot/debug.
- **Eval-driven iteration**: `eval_questions.json` is a hand-written test
  set including a few genuinely tricky/disputed rules. Score answers by
  hand after each pipeline change and track whether accuracy improves.

## Results

Ran the full `eval_questions.json` set (10 hand-written questions, including
a couple of intentionally tricky/disputed rules) against the base pipeline:

- **Baseline (chunk_size=800, overlap=150, k=4): 9/10 correct**, each with a
  correct page citation (full transcript in `results.json`).
- The one "miss" (*"Can two players trade resources they don't currently
  have?"*) isn't a retrieval bug — I checked the source PDF directly and the
  rulebook never explicitly states this. Bumping retrieval to k=8 confirmed
  the relevant page still doesn't address it. The model correctly said it
  couldn't answer confidently instead of guessing, which is the
  anti-hallucination behavior the system prompt is designed to produce —
  arguably a correct outcome even though it doesn't match my expected
  answer.
- This validates the "cite your source, refuse over guess" design decision:
  a wrong confident answer is worse than an honest "the rulebook doesn't
  say," especially for something people use to settle real arguments mid-game.

## Next steps / stretch ideas

- Add re-ranking (e.g. Cohere rerank or a cross-encoder) after initial
  retrieval and compare accuracy
- Try chunking by rulebook section number instead of character count
- Add an LLM-as-judge grader to `eval.py` so scoring isn't manual
- Support multiple games by namespacing the vector store per game
- Ingest the FAQ/errata PDF alongside the rulebook to cover disputed rules
  the base rulebook doesn't spell out (like the trade-promises case above)
