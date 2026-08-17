# Catan Rules Assistant (RAG)

A retrieval-augmented question-answering bot grounded in the official Catan
rulebook (and FAQ/errata), built to practice production RAG patterns:
chunking strategy, retrieval, citation, and evaluation.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-...
```

Drop the official Catan rulebook PDF (and FAQ/errata PDF if available) into
a `data/` folder, then build the vector store:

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
python app.py
```

Evaluation:
```bash
python eval.py --save results.json
```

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

_Fill this in after running eval.py:_
- Baseline (chunk_size=800, k=4): X/10 correct
- After trying [change]: Y/10 correct

## Next steps / stretch ideas

- Add re-ranking (e.g. Cohere rerank or a cross-encoder) after initial
  retrieval and compare accuracy
- Try chunking by rulebook section number instead of character count
- Add an LLM-as-judge grader to `eval.py` so scoring isn't manual
- Support multiple games by namespacing the vector store per game
