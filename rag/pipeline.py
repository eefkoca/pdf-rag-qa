"""Retrieval -> Augmentation -> Generation."""

from __future__ import annotations

from dataclasses import dataclass, field

from .retrievers import Hit, Retriever

NO_ANSWER = "I do not know."

PROMPT_TEMPLATE = """Answer the question using only the context below.
If the context does not contain the answer, reply exactly: I do not know.

Context:
{context}

Question: {question}

Answer:"""

_ABSTAIN_MARKERS = ("do not know", "don't know", "dont know", "unanswerable", "not mentioned", "no answer")


def is_abstention(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _ABSTAIN_MARKERS)


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)
    prompt: str = ""
    below_threshold: bool = False

    @property
    def abstained(self) -> bool:
        return self.below_threshold or is_abstention(self.text)

    def sources(self) -> list[str]:
        return [f"{h.chunk.source} p.{h.chunk.page} (score {h.score:.3f})" for h in self.hits]


class RAGPipeline:
    """Ties a fitted retriever to a generator.

    ``min_score`` lets the program answer "I do not know." without calling the model
    when even the best chunk is a poor match. Only meaningful for retrievers whose
    scores are on a fixed scale (cosine: tfidf, embedding).
    """

    def __init__(self, retriever: Retriever, generator=None, top_k: int = 3, min_score: float | None = None):
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.min_score = min_score

    def build_prompt(self, question: str, hits: list[Hit]) -> str:
        # passages are separated by blank lines, not numbered: with "[1] ..." labels
        # FLAN-T5 sometimes answers with the label itself ("[1]") instead of the fact
        context = "\n\n".join(h.chunk.text for h in hits)
        return PROMPT_TEMPLATE.format(context=context, question=question)

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.search(question, k=self.top_k)

    def answer(self, question: str) -> Answer:
        hits = self.retrieve(question)  # 1. Retrieval
        if self.min_score is not None and (not hits or hits[0].score < self.min_score):
            return Answer(question, NO_ANSWER, hits, below_threshold=True)
        prompt = self.build_prompt(question, hits)  # 2. Augmentation
        if self.generator is None:
            raise RuntimeError("No generator configured; use retrieve() for retrieval only")
        text = self.generator.generate(prompt)  # 3. Generation
        if is_abstention(text):
            text = NO_ANSWER
        return Answer(question, text, hits, prompt)
