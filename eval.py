"""
eval.py

Runs eval_questions.json through the RAG pipeline and prints each answer
next to the expected answer so you can score it by hand (right / partial /
wrong) and keep a record over time.

This is the file that turns "I built a RAG bot" into "I built a RAG bot and
measured that it got 17/20 test questions right, including tricky ones like
X" — the second sentence is what gets you further in an interview.

Run:
    python eval.py                 # scores against current pipeline
    python eval.py --save results.json   # also saves results for tracking
"""

import argparse
import json
from pathlib import Path

from query import answer_question, load_vector_store

EVAL_FILE = Path("eval_questions.json")


def run_eval(save_path: str = None):
    with open(EVAL_FILE) as f:
        questions = json.load(f)

    vector_store = load_vector_store()
    results = []

    for i, item in enumerate(questions, start=1):
        result = answer_question(item["question"], vector_store)
        results.append({
            "question": item["question"],
            "expected": item["expected_answer"],
            "actual": result["answer"],
            "sources": result["sources"],
        })

        print(f"\n{'='*70}")
        print(f"[{i}/{len(questions)}] Q: {item['question']}")
        print(f"Expected: {item['expected_answer']}")
        print(f"Actual:   {result['answer']}")
        print(f"Sources:  {result['sources']}")

    print(f"\n{'='*70}")
    print(f"Ran {len(questions)} questions. Score them by hand above, or "
          f"extend this script with an LLM-as-judge grader once you've "
          f"learned that pattern.")

    if save_path:
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved full results to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default=None, help="Path to save results JSON")
    args = parser.parse_args()
    run_eval(args.save)
