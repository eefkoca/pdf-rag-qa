| Chunking | Retriever | Chunks | hit@1 | hit@3 | Answer acc. | Abstain acc. | Overall acc. |
|---|---|---|---|---|---|---|---|
| fixed-50 | tfidf | 19 | 73% | 77% | 73% | 25% | 63% |
| fixed-50 | bm25 | 19 | 73% | 77% | 73% | 25% | 63% |
| fixed-50 | embedding | 19 | 80% | 87% | 87% | 38% | 76% |
| fixed-50 | hybrid | 19 | 77% | 83% | 80% | 38% | 71% |
| fixed-100 | tfidf | 10 | 83% | 87% | 80% | 25% | 68% |
| fixed-100 | bm25 | 10 | 83% | 90% | 83% | 25% | 71% |
| fixed-100 | embedding | 10 | 83% | 97% | 87% | 38% | 76% |
| fixed-100 | hybrid | 10 | 83% | 90% | 83% | 25% | 71% |
| fixed-100+overlap20 | tfidf | 12 | 87% | 90% | 83% | 38% | 74% |
| fixed-100+overlap20 | bm25 | 12 | 87% | 87% | 80% | 38% | 71% |
| fixed-100+overlap20 | embedding | 12 | 83% | 97% | 87% | 25% | 74% |
| fixed-100+overlap20 | hybrid | 12 | 83% | 90% | 83% | 38% | 74% |
| sentence-100 | tfidf | 12 | 87% | 90% | 87% | 38% | 76% |
| sentence-100 | bm25 | 12 | 87% | 90% | 87% | 38% | 76% |
| sentence-100 | embedding | 12 | 80% | 97% | 90% | 12% | 74% |
| sentence-100 | hybrid | 12 | 90% | 93% | 87% | 25% | 74% |
| section-100 | tfidf | 17 | 87% | 90% | 87% | 50% | 79% |
| section-100 | bm25 | 17 | 87% | 90% | 87% | 50% | 79% |
| section-100 | embedding | 17 | 93% | 100% | 97% | 50% | 87% |
| section-100 | hybrid | 17 | 90% | 93% | 90% | 50% | 82% |
