"""Evaluation.

    python evaluate.py answers      ask the chatbot the 10 test questions (needs GOOGLE_API_KEY)
    python evaluate.py app          hit rate of the retriever the app uses
    python evaluate.py retrieval    bonus: compare chunk sizes and embedding models by hit rate
"""
import argparse
import json

import config
from crawler import load_book
from ingest import BanglaEmbeddings, build_index, make_chunks, normalize

DATA = config.ROOT / "data"
CHUNKINGS = [(400, 80), (800, 150)]
MODELS = ["BAAI/bge-m3", "intfloat/multilingual-e5-small"]
KS = (1, 3, 6)


def load(name: str) -> list[dict]:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def first_hit(docs: list, evidence: list[str]) -> int | None:
    """Rank of the first retrieved chunk that contains an evidence phrase."""
    for rank, doc in enumerate(docs, 1):
        text = normalize(doc.page_content)
        if any(normalize(phrase) in text for phrase in evidence):
            return rank
    return None


def book_questions() -> list[dict]:
    return [q for q in load("test_questions") if q["in_book"]] + load("retrieval_questions")


def app() -> None:
    from rag import load_retriever

    retriever, questions = load_retriever(), book_questions()
    missed = [q["question"] for q in questions
              if first_hit(retriever.invoke(q["question"]), q["evidence"]) is None]
    print(f"App retriever: {len(questions) - len(missed)}/{len(questions)} questions found. "
          f"Missed: {'; '.join(missed) or 'none'}")


def retrieval() -> None:
    questions = book_questions()
    book = load_book()
    rows, misses = [], {}
    for model in MODELS:
        embeddings = BanglaEmbeddings(model)
        for size, overlap in CHUNKINGS:
            chunks = make_chunks(book, size, overlap)
            retriever = build_index(chunks, embeddings).as_retriever(search_kwargs={"k": max(KS)})
            ranks = [first_hit(retriever.invoke(q["question"]), q["evidence"]) for q in questions]
            hits = [sum(r is not None and r <= k for r in ranks) for k in KS]
            mrr = sum(1 / r for r in ranks if r) / len(ranks)
            rows.append((model, f"{size}/{overlap}", len(chunks), hits, mrr))
            misses[f"{model} {size}/{overlap}"] = [q["question"] for q, r in zip(questions, ranks) if not r]
        del embeddings

    n = len(questions)
    lines = [f"{n} questions. A hit means a retrieved chunk contains the evidence phrase.", "",
             "| Embedding model | Chunk/overlap | Chunks | " + " | ".join(f"Hit@{k}" for k in KS) + " | MRR |",
             "|---" * (4 + len(KS)) + "|"]
    for model, chunking, count, hits, mrr in rows:
        cells = " | ".join(f"{h / n:.0%} ({h}/{n})" for h in hits)
        lines.append(f"| {model} | {chunking} | {count} | {cells} | {mrr:.2f} |")
    lines += ["", f"Not found in the top {max(KS)}:", ""]
    lines += [f"- **{name}**: {'; '.join(qs) or 'none'}" for name, qs in misses.items()]
    report = "\n".join(lines)
    print(report)
    (DATA / "retrieval_results.md").write_text(report + "\n", encoding="utf-8")


def answers() -> None:
    from rag import BookChatbot, citation

    bot = BookChatbot()
    lines, correct = [], 0
    questions = load("test_questions")
    for q in questions:
        answer = bot.ask(q["question"])
        # Automatic check: right found/not-found decision, and an evidence passage is cited.
        ok = answer.found == q["in_book"] and (
            not q["in_book"] or first_hit(answer.sources, q["evidence"]) is not None)
        correct += ok
        block = [f"### {q['id']}. {q['question']}", "", f"- Expected: {q['expected_answer']}",
                 f"- Answer: {answer.text}"]
        block += [f"- Source: {citation(d)}" for d in answer.sources]
        block += [f"- Check: {'PASS' if ok else 'FAIL'}", ""]
        print("\n".join(block), flush=True)
        lines += block
    summary = (f"{correct}/{len(questions)} passed the automatic check (found/not-found decision "
               f"and cited evidence). Model: {config.GEMINI_MODEL}. Compare the wording yourself.")
    print(summary)
    (DATA / "answer_results.md").write_text("\n".join([summary, "", *lines]), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["answers", "app", "retrieval"])
    {"answers": answers, "app": app, "retrieval": retrieval}[parser.parse_args().mode]()
