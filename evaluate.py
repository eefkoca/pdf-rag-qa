"""Compare chunking strategies and retrievers on a fixed question set.

Retrieval metrics (fast, no model needed):
    hit@1 / hit@k - share of answerable questions whose evidence sentence is in the
                    first / first k retrieved chunks.
Generation metrics (--generate, loads the language model):
    answer acc    - answerable questions whose answer contains an accepted answer.
    abstain acc   - unanswerable questions answered with "I do not know".
    overall acc   - both together, over every question.

Examples:
    python evaluate.py                         # retrieval only, all configurations
    python evaluate.py --generate              # adds answer accuracy (slower)
    python evaluate.py --retrievers tfidf bm25 # skip the embedding model
    python evaluate.py --generate --retrievers embedding --chunkings section-100 --min-score 0.3
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from rag.chunking import chunk_documents
from rag.loader import load_pdfs
from rag.pipeline import RAGPipeline
from rag.retrievers import make_retriever

ROOT = Path(__file__).resolve().parent

# (label, strategy, size in words, overlap)
CHUNKINGS = [
    ("fixed-50", "fixed", 50, 0),
    ("fixed-100", "fixed", 100, 0),
    ("fixed-100+overlap20", "fixed", 100, 20),
    ("sentence-100", "sentence", 100, 1),
    ("section-100", "section", 100, 0),
]
RETRIEVERS = ["tfidf", "bm25", "embedding", "hybrid"]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def contains_answer(output: str, answers: list[str]) -> bool:
    out = normalize(output)
    return any(re.search(rf"(?<![\w.]){re.escape(normalize(a))}(?!\w|\.\d)", out) for a in answers)


@dataclass
class Row:
    chunking: str
    retriever: str
    chunks: int
    hit1: float
    hitk: float
    answer_acc: float | None = None
    abstain_acc: float | None = None
    overall_acc: float | None = None
    seconds: float = 0.0


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def run(args: argparse.Namespace) -> list[Row]:
    docs = load_pdfs(args.data)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    answerable = [q for q in questions if q["answers"]]
    unanswerable = [q for q in questions if not q["answers"]]

    generator = None
    if args.generate:
        from rag.generator import Generator

        generator = Generator(args.model)

    rows, details = [], []
    for label, strategy, size, overlap in CHUNKINGS:
        if args.chunkings and label not in args.chunkings:
            continue
        chunks = chunk_documents(docs, strategy, size, overlap)
        for name in args.retrievers:
            start = time.time()
            retriever = make_retriever(name).fit(chunks)
            pipeline = RAGPipeline(retriever, generator, top_k=args.k, min_score=args.min_score)

            hit1 = hitk = 0
            for q in answerable:
                hits = pipeline.retrieve(q["question"])
                found = [normalize(q["evidence"]) in normalize(h.chunk.text) for h in hits]
                hit1 += found[0]
                hitk += any(found)
            row = Row(label, name, len(chunks), hit1 / len(answerable), hitk / len(answerable))

            if generator is not None:
                correct = abstained = 0
                for q in questions:
                    ans = pipeline.answer(q["question"])
                    ok = (not ans.abstained and contains_answer(ans.text, q["answers"])) if q["answers"] else ans.abstained
                    if q["answers"]:
                        correct += ok
                    else:
                        abstained += ok
                    details.append({"chunking": label, "retriever": name, "id": q["id"], "type": q["type"],
                                    "question": q["question"], "answer": ans.text, "correct": ok})
                row.answer_acc = correct / len(answerable)
                row.abstain_acc = abstained / len(unanswerable) if unanswerable else None
                row.overall_acc = (correct + abstained) / len(questions)
            row.seconds = time.time() - start
            rows.append(row)
            print(f"{label:22} {name:10} chunks={row.chunks:3} hit@1={pct(row.hit1):>4} hit@{args.k}={pct(row.hitk):>4}"
                  + (f" answer={pct(row.answer_acc):>4} abstain={pct(row.abstain_acc):>4} overall={pct(row.overall_acc):>4}"
                     if generator else ""))

    write_reports(rows, details, args)
    return rows


def write_reports(rows: list[Row], details: list[dict], args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = any(r.answer_acc is not None for r in rows)
    header = ["Chunking", "Retriever", "Chunks", "hit@1", f"hit@{args.k}"]
    if gen:
        header += ["Answer acc.", "Abstain acc.", "Overall acc."]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        cells = [r.chunking, r.retriever, str(r.chunks), pct(r.hit1), pct(r.hitk)]
        if gen:
            cells += [pct(r.answer_acc), pct(r.abstain_acc), pct(r.overall_acc)]
        lines.append("| " + " | ".join(cells) + " |")
    suffix = "generation" if gen else "retrieval"
    if gen and args.min_score is not None:
        suffix += f"_min{args.min_score}"
    (out / f"{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / f"{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([h.lower().replace(" ", "_").replace(".", "") for h in header])
        for r in rows:
            writer.writerow([r.chunking, r.retriever, r.chunks, round(r.hit1, 3), round(r.hitk, 3)]
                            + ([round(r.answer_acc, 3), r.abstain_acc and round(r.abstain_acc, 3), round(r.overall_acc, 3)]
                               if gen else []))
    if details:
        (out / ("answers.json" if args.min_score is None else f"answers_min{args.min_score}.json")).write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved reports to {out}/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=ROOT / "data", help="folder with PDF files")
    parser.add_argument("--questions", default=ROOT / "data" / "questions.json")
    parser.add_argument("--retrievers", nargs="+", default=RETRIEVERS, choices=RETRIEVERS)
    parser.add_argument("--chunkings", nargs="+", choices=[c[0] for c in CHUNKINGS])
    parser.add_argument("-k", type=int, default=3, help="chunks retrieved per question")
    parser.add_argument("--generate", action="store_true", help="also generate answers with the language model")
    parser.add_argument("--model", default="google/flan-t5-base")
    parser.add_argument("--min-score", type=float, default=None,
                        help="answer 'I do not know.' without the model when the best chunk scores lower")
    parser.add_argument("--out", default=ROOT / "results")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
