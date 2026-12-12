"""Fast tests: no language model or embedding model is downloaded."""

from pathlib import Path

import pytest

from evaluate import contains_answer
from rag.chunking import chunk_document, chunk_documents
from rag.loader import Document, load_pdf
from rag.pipeline import NO_ANSWER, RAGPipeline, is_abstention
from rag.retrievers import BM25Retriever, HybridRetriever, TfidfRetriever

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "northbridge_handbook.pdf"

DOC = Document(
    source="mini.pdf",
    pages=[
        "Library\nThe library opens at 9 AM. It closes at 6 PM on weekdays.\n"
        "Examinations\nThe final examination is worth 60 percent. The midterm is worth 40 percent.",
        "Computer laboratory\nThe laboratory has 30 computers. Food is not allowed in the laboratory.",
    ],
)


class FakeGenerator:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.reply


# --- loading ---------------------------------------------------------------

def test_loader_strips_running_header_and_page_numbers():
    doc = load_pdf(SAMPLE)
    assert len(doc.pages) >= 2
    for page in doc.pages:
        assert "Northbridge University Student Handbook" not in page
        assert "Page " not in page
    assert "The main library opens at 8 AM" in " ".join(doc.text.split())


# --- chunking --------------------------------------------------------------

def test_fixed_chunks_respect_size_and_cover_every_word():
    chunks = chunk_document(DOC, "fixed", size=5)
    assert all(len(c) <= 5 for c in chunks)
    assert sum(len(c) for c in chunks) == sum(len(p.split()) for p in DOC.pages)


def test_fixed_overlap_repeats_words():
    chunks = chunk_document(DOC, "fixed", size=6, overlap=2)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-2:] == second[:2]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_document(DOC, "fixed", size=5, overlap=5)


def test_sentence_chunks_never_cut_a_sentence():
    chunks = chunk_document(DOC, "sentence", size=12)
    sentences = ["The library opens at 9 AM.", "It closes at 6 PM on weekdays.",
                 "The final examination is worth 60 percent.", "The laboratory has 30 computers."]
    for sentence in sentences:
        assert any(sentence in c.text for c in chunks)
    # a heading is never left dangling at the end of a chunk
    assert not any(c.text.endswith(("Examinations", "Computer laboratory")) for c in chunks)


def test_section_chunks_keep_their_heading():
    chunks = chunk_document(DOC, "section", size=100)
    headings = [c.heading for c in chunks]
    assert headings == ["Library", "Examinations", "Computer laboratory"]
    lab = chunks[2]
    assert lab.text.startswith("Computer laboratory:") and lab.page == 2


def test_chunk_ids_are_unique_across_documents():
    chunks = chunk_documents([DOC, DOC], "section", size=100)
    assert [c.id for c in chunks] == list(range(len(chunks)))


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk_document(DOC, "paragraph")


# --- retrieval -------------------------------------------------------------

@pytest.mark.parametrize("retriever", [TfidfRetriever, BM25Retriever])
def test_lexical_retrievers_find_the_right_section(retriever):
    r = retriever().fit(chunk_document(DOC, "section", size=100))
    assert r.search("How many computers does the laboratory have?", k=1)[0].chunk.heading == "Computer laboratory"
    assert r.search("What is the final examination worth?", k=1)[0].chunk.heading == "Examinations"


def test_bm25_gives_zero_for_unknown_words():
    r = BM25Retriever().fit(chunk_document(DOC, "section", size=100))
    assert r.scores("zebra giraffe").max() == 0


def test_hybrid_fuses_rankings():
    chunks = chunk_document(DOC, "section", size=100)
    r = HybridRetriever(TfidfRetriever(), BM25Retriever()).fit(chunks)
    hits = r.search("library opening time", k=3)
    assert hits[0].chunk.heading == "Library"
    assert [h.rank for h in hits] == [1, 2, 3]


def test_sample_handbook_retrieval_sanity():
    chunks = chunk_documents([load_pdf(SAMPLE)], "section", size=100)
    hit = BM25Retriever().fit(chunks).search("What is the scholarship application deadline?", k=1)[0]
    assert "15 October" in hit.chunk.text


# --- pipeline --------------------------------------------------------------

def test_pipeline_puts_retrieved_chunks_into_the_prompt():
    generator = FakeGenerator("60 percent")
    pipeline = RAGPipeline(TfidfRetriever().fit(chunk_document(DOC, "section", 100)), generator, top_k=2)
    answer = pipeline.answer("What is the final examination worth?")
    assert answer.text == "60 percent" and not answer.abstained
    assert "60 percent" in generator.prompts[0] and "Question: What is the final examination worth?" in generator.prompts[0]


def test_pipeline_threshold_skips_the_model():
    generator = FakeGenerator("Paris")
    pipeline = RAGPipeline(TfidfRetriever().fit(chunk_document(DOC, "section", 100)), generator, min_score=0.2)
    answer = pipeline.answer("Who painted the Mona Lisa?")
    assert answer.text == NO_ANSWER and answer.below_threshold and generator.prompts == []


def test_model_abstention_is_normalised():
    pipeline = RAGPipeline(BM25Retriever().fit(chunk_document(DOC, "section", 100)), FakeGenerator("unanswerable"))
    assert pipeline.answer("What is the capital of France?").text == NO_ANSWER
    assert is_abstention("I don't know") and not is_abstention("9 AM")


# --- evaluation helpers ----------------------------------------------------

def test_contains_answer_matches_whole_tokens():
    assert contains_answer("It costs 4 euros.", ["4 euros"])
    assert not contains_answer("It costs 14 euros.", ["4 euros"])
    assert contains_answer("3.50", ["3.50", "3.5"])
    assert not contains_answer("3.50", ["3"])
