# pdf-rag-qa

[![tests](https://github.com/eefkoca/pdf-rag-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/eefkoca/pdf-rag-qa/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eefkoca/pdf-rag-qa/blob/main/notebooks/demo.ipynb)

Question answering over PDF documents with **Retrieval-Augmented Generation (RAG)**.
The project compares how the way a document is **chunked** and the way passages are **retrieved**
change the quality of the answers, and measures it on a labelled question set.

```
PDF ─► text per page ─► chunks ─► retriever (TF-IDF · BM25 · embeddings · hybrid) ─► top-k passages
                                                                                              │
                         answer ◄── FLAN-T5 ◄── prompt = instructions + passages + question ◄─┘
```

## Features

- **PDF loading** with `pypdf`, keeping page numbers and removing running headers and page numbers.
- **Three chunking strategies**
  - `fixed` – every *N* words, with optional overlap
  - `sentence` – packs whole sentences up to *N* words
  - `section` – one chunk per heading; the heading is kept in every chunk ("Library: opens at 8 AM …")
- **Four retrievers**
  - `tfidf` – TF-IDF + cosine similarity
  - `bm25` – Okapi BM25, implemented from the formula in NumPy
  - `embedding` – dense sentence embeddings (`all-MiniLM-L6-v2`), matches meaning rather than words
  - `hybrid` – BM25 and embeddings combined with Reciprocal Rank Fusion
- **Generation** with `google/flan-t5-base`; the prompt tells the model to answer only from the
  passages and to say *"I do not know."* otherwise. An optional score threshold can skip the model.
- **Evaluation script** that runs every chunking × retriever combination on 38 questions.
- **Gradio web app**: upload your own PDFs, pick the settings, see the answer and its sources.
- **Unit tests** (pytest) and GitHub Actions CI.

## Results

Evaluated on `data/northbridge_handbook.pdf`, a fictional 3-page university handbook
(922 words, 16 sections) written for this project, so the model cannot know the answers in advance.
The question set has three kinds of questions:

| Type | Count | Example |
|---|---|---|
| direct | 16 | *How many ECTS credits are needed to graduate?* |
| paraphrase | 14 | *How many family members can come to watch me receive my degree?* (the text says "guests" and "ceremony") |
| unanswerable | 8 | *How much does a parking permit cost?* (not in the document) |

### Retrieval

`hit@k` = share of the 30 answerable questions whose evidence sentence is in the top *k* retrieved chunks.

| Chunking ↓ / Retriever → | TF-IDF | BM25 | Embedding | Hybrid |
|---|---|---|---|---|
| fixed-50 (19 chunks) | 73% / 77% | 73% / 77% | 80% / 87% | 77% / 83% |
| fixed-100 (10) | 83% / 87% | 83% / 90% | 83% / 97% | 83% / 90% |
| fixed-100 + 20-word overlap (12) | 87% / 90% | 87% / 87% | 83% / 97% | 83% / 90% |
| sentence-100 (12) | 87% / 90% | 87% / 90% | 80% / 97% | 90% / 93% |
| section-100 (17) | 87% / 90% | 87% / 90% | **93% / 100%** | 90% / 93% |

Each cell is `hit@1 / hit@3`.

### Answers (FLAN-T5-base, top-3 passages)

`answer` = answerable questions answered correctly · `abstain` = unanswerable questions answered
with "I do not know" · `overall` = all 38 questions.

Overall accuracy (answer accuracy · abstain accuracy in brackets):

| Chunking ↓ / Retriever → | TF-IDF | BM25 | Embedding | Hybrid |
|---|---|---|---|---|
| fixed-50 | 63% (73 · 25) | 63% (73 · 25) | 76% (87 · 38) | 71% (80 · 38) |
| fixed-100 | 68% (80 · 25) | 71% (83 · 25) | 76% (87 · 38) | 71% (83 · 25) |
| fixed-100 + overlap | 74% (83 · 38) | 71% (80 · 38) | 74% (87 · 25) | 74% (83 · 38) |
| sentence-100 | 76% (87 · 38) | 76% (87 · 38) | 74% (90 · 12) | 74% (87 · 25) |
| section-100 | 79% (87 · 50) | 79% (87 · 50) | **87% (97 · 50)** | 82% (90 · 50) |

Run on Google Colab (T4 GPU), transformers 5.24.1, `google/flan-t5-base`, `all-MiniLM-L6-v2`, greedy decoding.

### Findings

1. **Chunking matters as much as the retriever.** The 50-word fixed window (the course setup) is the
   weakest everywhere: it cuts sentences in half (the evidence sentence of 3 questions is split across two
   chunks, so no retriever can return it whole) and separates facts from their headings. Section chunks,
   which keep each heading with its text, are the best for every retriever.
2. **Embeddings solve the paraphrase problem.** TF-IDF and BM25 miss questions that use other words than
   the document (*"family members … receive my degree"* vs *"guests … ceremony"*). With dense embeddings
   hit@3 rises from 90% to 97–100%.
3. **Best setup: section chunks + embeddings** – 29 of 30 answerable questions correct, 87% overall
   (baseline fixed-50 + TF-IDF: 63%).
4. **Hybrid search did not beat pure embeddings here.** On this small document BM25's misses pull
   good embedding hits down in the fused ranking; hybrid search tends to pay off on larger, keyword-heavy corpora.
5. **The weak point is saying "I do not know".** FLAN-T5-base answered half of the unanswerable questions
   with a confident wrong answer, built from a nearby fact: library phone number → *"5555"* (the campus
   security number), tuition fee → *"50 percent"*, first-semester language → *"Python"*. With the
   50-word chunks it even answered *"Paris"* to *"What is the capital of France?"* from its own knowledge.
6. **A similarity threshold does not fix it.** Top-1 similarity of unanswerable questions (0.16–0.57)
   overlaps with answerable ones (from 0.22), so any threshold that blocks bad answers also blocks good ones:

   | min_score | Answer acc. | Abstain acc. | Overall |
   |---|---|---|---|
   | none | 97% | 50% | **87%** |
   | 0.25 / 0.30 | 90% | 50% | 82% |
   | 0.35 / 0.40 | 87% | 62% | 82% |

   A better answerability check (a larger instruction-tuned model, or an entailment model that verifies the
   answer against the passage) is the next step.
7. **Two lessons from building the benchmark.** Numbering the passages in the prompt (`[1] …`) made the model
   sometimes answer *"[1]"*; separating them with blank lines fixed it. And exact string matching first
   counted *"50"* as wrong for *"50 percent"*, so the accepted answers now list both forms.

Full tables: [`results/`](results/). `python evaluate.py --generate` also writes every generated answer to `results/answers.json`.

## Quick start

```bash
git clone https://github.com/eefkoca/pdf-rag-qa.git
cd pdf-rag-qa
pip install -r requirements.txt

python app.py                      # web interface on http://127.0.0.1:7860
python evaluate.py                 # retrieval metrics for every configuration
python evaluate.py --generate      # + answer accuracy (downloads FLAN-T5, ~1 GB)
pytest -q                          # unit tests
```

Or run everything in the browser with the **Open in Colab** badge above.

### Use it from Python

```python
from rag import load_pdf, make_retriever, RAGPipeline
from rag.chunking import chunk_documents
from rag.generator import Generator

chunks = chunk_documents([load_pdf("my_document.pdf")], strategy="section", size=100)
rag = RAGPipeline(make_retriever("embedding").fit(chunks), Generator("google/flan-t5-base"), top_k=3)

answer = rag.answer("When does the library open?")
print(answer.text)
print(answer.sources())   # ['my_document.pdf p.1 (score 0.032)', ...]
```

## Project structure

```
rag/
  loader.py       PDF -> text per page, header/footer removal
  chunking.py     fixed / sentence / section chunking
  retrievers.py   TF-IDF, BM25, embedding, hybrid (RRF)
  generator.py    FLAN-T5 wrapper (works with transformers 4.x and 5.x)
  pipeline.py     retrieval -> augmentation -> generation
app.py            Gradio interface
evaluate.py       benchmark of every chunking x retriever combination
data/             sample PDF + labelled questions
scripts/          builds the sample PDF
tests/            pytest suite (no model download needed)
notebooks/        Colab demo
results/          evaluation output
```

## Background

The project started from a university course exercise on RAG (TF-IDF retrieval over a two-page PDF
with fixed 50- and 100-word chunks). That exercise showed that a fixed word window can cut an answer
in half and send the wrong passage to the model. This repository rebuilds the idea as a reusable
package and tests the fixes: structure-aware chunking, overlap, BM25, dense embeddings, hybrid
retrieval and an explicit "I do not know" path.

## Limitations

- The evaluation set is small (38 questions, one document); differences of one question are 3 percentage points.
- Answer correctness is checked by matching accepted answer strings, so a correct answer phrased
  differently can be counted as wrong.
- FLAN-T5 reads at most 512 tokens, so `top_k` × chunk size must stay small.
- Scanned PDFs (images without a text layer) need OCR first.

## License

MIT
