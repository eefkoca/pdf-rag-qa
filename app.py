"""A small web interface: upload PDFs (or use the sample handbook) and ask questions.

Run:  python app.py      (opens http://127.0.0.1:7860)
In Colab, launch(share=True) gives a public link.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import gradio as gr

from rag.chunking import STRATEGIES, chunk_documents
from rag.generator import Generator
from rag.loader import load_pdf
from rag.pipeline import RAGPipeline
from rag.retrievers import make_retriever

SAMPLE = Path(__file__).resolve().parent / "data" / "northbridge_handbook.pdf"
EXAMPLES = [
    "When does the main library open from Monday to Friday?",
    "What GPA do I need to finish my degree with high honours?",
    "How many family members can come to watch me receive my degree?",
    "How much does a parking permit cost?",
]


@lru_cache(maxsize=1)
def get_generator(model_name: str) -> Generator:
    return Generator(model_name)


@lru_cache(maxsize=8)
def get_pipeline(files: tuple[str, ...], strategy: str, size: int, retriever: str, top_k: int, model: str) -> RAGPipeline:
    docs = [load_pdf(f) for f in files]
    chunks = chunk_documents(docs, strategy, size, overlap=1 if strategy != "fixed" else size // 5)
    return RAGPipeline(make_retriever(retriever).fit(chunks), get_generator(model), top_k=top_k)


def ask(question, uploads, strategy, size, retriever, top_k, model):
    if not question or not question.strip():
        return "Please type a question.", []
    files = tuple(sorted(str(getattr(u, "name", u)) for u in uploads)) if uploads else (str(SAMPLE),)
    pipeline = get_pipeline(files, strategy, int(size), retriever, int(top_k), model)
    answer = pipeline.answer(question.strip())
    rows = [[h.rank, f"{h.score:.3f}", f"{h.chunk.source} p.{h.chunk.page}", h.chunk.text] for h in answer.hits]
    return answer.text, rows


def build(model: str) -> gr.Blocks:
    with gr.Blocks(title="PDF Question Answering (RAG)") as demo:
        gr.Markdown("# PDF Question Answering with RAG\n"
                    "Ask a question about your PDFs. Without an upload, the fictional *Northbridge University "
                    "Student Handbook* is used. The answer comes only from the retrieved passages shown below.")
        with gr.Row():
            with gr.Column(scale=2):
                question = gr.Textbox(label="Question", placeholder="When does the library open?")
                button = gr.Button("Ask", variant="primary")
                answer = gr.Textbox(label="Answer", interactive=False)
            with gr.Column(scale=1):
                uploads = gr.File(label="PDF files (optional)", file_types=[".pdf"], file_count="multiple")
                strategy = gr.Dropdown(list(STRATEGIES), value="section", label="Chunking")
                size = gr.Slider(30, 300, value=100, step=10, label="Chunk size (words)")
                retriever = gr.Dropdown(["tfidf", "bm25", "embedding", "hybrid"], value="embedding", label="Retriever")
                top_k = gr.Slider(1, 5, value=3, step=1, label="Passages given to the model (top-k)")
        sources = gr.Dataframe(headers=["Rank", "Score", "Source", "Passage"], wrap=True, label="Retrieved passages")
        model_box = gr.State(model)
        inputs = [question, uploads, strategy, size, retriever, top_k, model_box]
        button.click(ask, inputs, [answer, sources])
        question.submit(ask, inputs, [answer, sources])
        gr.Examples(EXAMPLES, inputs=question)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/flan-t5-base")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()
    build(args.model).launch(share=args.share)
