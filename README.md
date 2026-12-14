# MaintenanceLens

**Evidence-based question answering for industrial maintenance documents.**

MaintenanceLens is a local Python application that retrieves relevant passages from PDF manuals and extracts answers using a pretrained transformer model. It returns the answer, its source page, and supporting evidence, or abstains when no candidate passes the model's answerability threshold.

This project explores retrieval, extractive question answering, evaluation, and error analysis as an end-to-end AI engineering workflow. Version 1 uses TF-IDF as a reproducible lexical retrieval baseline rather than a generative LLM or a vector database.

## Features

- PDF text extraction with one-based page references.
- Overlapping, page-aware text chunks.
- TF-IDF retrieval ranked by cosine similarity.
- Extractive question answering with Hugging Face MiniLM, fine-tuned on SQuAD 2.0.
- No-answer detection based on the difference between answer-span and null scores.
- Local Gradio interface with highlighted evidence and an expandable source passage.
- Automated tests and a benchmark covering answer quality, retrieval, abstention, and latency.

## Demo

### Answer with supporting evidence

The interface displays the extracted answer, its PDF page number, and a highlighted excerpt. The complete retrieved passage is available in an expandable section.

![Answer with highlighted supporting evidence](docs/screenshots/answer-with-evidence.png)

### No-answer detection

The system abstains when no retrieved candidate passes the answerability threshold.

![No-answer detection](docs/screenshots/no-answer.png)

### Real-world technical document

The same pipeline can process a real technical handbook, such as the U.S. Department of Energy's *Mechanical Science*, Volume 1.

![Question answering on the DOE mechanical science handbook](docs/screenshots/real-world-manual.png)

## Architecture

```mermaid
flowchart TD
    A[PDF manual] --> B[Text extraction - pypdf]
    B --> C[Page-aware chunking]
    C --> D[TF-IDF index]
    Q[User question] --> E[Cosine similarity retrieval]
    D --> E
    E --> F[Top-k candidate chunks]
    Q --> G[MiniLM extractive QA reader]
    F --> G
    G --> H{Accepted answer span?}
    H -->|Yes| I[Best answer + page + evidence]
    H -->|No| J[Abstain]
    I --> K[Gradio interface]
    J --> K
```

The default configuration uses 150-word chunks with 30-word overlap, retrieves up to three positive-similarity chunks, and limits answer spans to 30 model tokens. The reader compares the best valid start/end span score against the CLS null score. The engine selects the accepted answer with the highest score margin across retrieved chunks. The default margin threshold is `0.0`.

The score margin is a model score, not a calibrated probability. Answers are extracted from retrieved text, not generated from external knowledge.

## Technology stack

| Component | Technology |
| --- | --- |
| Language and environment | Python 3.12, uv |
| PDF extraction | pypdf |
| Lexical retrieval | scikit-learn |
| Extractive QA | PyTorch, Hugging Face Transformers |
| Pretrained model | [`deepset/minilm-uncased-squad2`](https://huggingface.co/deepset/minilm-uncased-squad2) |
| User interface | Gradio |
| Testing | pytest |

## Getting started

Prerequisites: Git, [uv](https://docs.astral.sh/uv/), and Python 3.12. Internet access is needed on the first run to download the pretrained model weights unless they are already cached.

```bash
git clone https://github.com/sayashm/maintenance-lens.git
cd maintenance-lens
uv sync
```

### Run the local application

```bash
uv run python app.py
```

Open the local URL printed by Gradio. Upload a text-based PDF and enter an English question. The application reuses the most recently cached document engine to avoid reloading the model and rebuilding the index for every question about the same PDF.

### Example

Using `data/manuals/centrifugal_pump_manual.pdf`:

| Question | Expected baseline output |
| --- | --- |
| What is the bearing lubrication interval? | `every 500 operating hours` — PDF page 3 |
| What is the purchase price of the pump? | No reliable answer found. |

The first example returns a supporting passage with the answer highlighted. The second demonstrates abstention when the manual does not contain the requested information. The manual is fictional and these example values are not real maintenance instructions.

### Python API

```python
from maintenance_lens.engine import QAEngine

engine = QAEngine("data/manuals/centrifugal_pump_manual.pdf")
result = engine.ask("What is the bearing lubrication interval?")

print(result["answer"])
print(result["page_number"])
print(result["source"])
```

The engine also returns `has_answer`, `score_margin`, `chunk_id`, and `retrieval_score`.

## Project structure

```text
maintenance-lens/
├── app.py                       # Local Gradio application
├── src/maintenance_lens/
│   ├── document_loader.py       # PDF extraction
│   ├── chunker.py               # Overlapping text chunks
│   ├── retriever.py             # TF-IDF and cosine similarity
│   ├── reader.py                # Extractive QA and abstention
│   ├── engine.py                # End-to-end question answering
│   ├── metrics.py               # Evaluation metrics
│   └── evaluation.py            # Benchmark execution and reporting
├── data/
│   ├── manuals/                 # Evaluation PDFs
│   └── evaluation.json          # Annotated questions
├── docs/
│   └── screenshots/
│       ├── answer-with-evidence.png
│       ├── no-answer.png
│       └── real-world-manual.png
├── results/
│   └── tfidf_baseline.json       # Baseline evaluation output
├── tests/                       # Automated tests
├── pyproject.toml
├── uv.lock
└── README.md
```

## Evaluation

The small-scale benchmark contains 20 manually annotated questions across two PDFs: a synthetic centrifugal pump manual and the U.S. Department of Energy's *Mechanical Science*, Volume 1 (DOE-HDBK-1018/1-93). It includes direct, paraphrased, unanswerable, and ambiguous questions.

Eighteen questions contribute to aggregate answer metrics (14 answerable and four unanswerable). Two ambiguous questions are retained for qualitative analysis but excluded from aggregate scores. Page recall is calculated only for answerable questions; repeated page numbers count once toward recall but still occupy ranks in the retrieved chunk list. Answer quality is measured with the default engine settings (`top_k=3`, `threshold=0.0`); retrieval at other depths is measured independently.

### TF-IDF baseline results

| Metric | Result |
| --- | ---: |
| Exact Match (EM) | 72.22% (13/18) |
| Token-level F1 | 75.00% |
| Page Recall@1 | 78.57% |
| Page Recall@3 | 78.57% |
| Page Recall@5 | 85.71% |
| No-answer precision | 50.00% (3/6) |
| No-answer recall | 75.00% (3/4) |
| Mean question latency | 123.67 ms |

Page Recall@1, @3, and @5 were independently recalculated from the regenerated report and matched its summary (11/14, 11/14, and 12/14, respectively). The other metrics above are from the originally reported baseline summary.

Mean latency measures `engine.ask()` and excludes PDF loading, index construction, and model initialization. The first measured question took approximately 897 ms; the other 17 scored questions averaged approximately 78 ms. These measurements are from one run, not a controlled latency benchmark.

### Error analysis

| Observation | Evidence |
| --- | --- |
| Lexical retrieval misses relevant pages | `q002`, `q017`, and `q018` missed the reference page within the default top three chunks in the original question-level report. |
| Extracted spans can be unnecessarily long | `q007` returns `F02 Fault F02` rather than `F02` despite retrieving the reference page. |
| Answerability detection is imperfect | `q008` returns an unrelated passage for an unanswerable question. Three answerable questions incorrectly receive no answer. |
| Paraphrased questions are harder in this sample | Direct EM: 7/9; paraphrased EM: 3/5; unanswerable EM: 3/4. |

The question-level examples above come from the original baseline report; the regenerated report was used to verify the aggregate page-recall values. These results identify useful failure modes for a future semantic retriever. They do not establish production-level accuracy or generalization to industrial manuals beyond this small dataset.

### Reproduce the benchmark

From the repository root, with the annotated PDFs present under `data/manuals/`:

```bash
mkdir -p results
uv run python -m maintenance_lens.evaluation > results/tfidf_baseline.json
```

The report contains aggregate metrics and per-question diagnostics. To print only the summary:

```bash
uv run python -c "import json; print(json.dumps(json.load(open('results/tfidf_baseline.json'))['summary'], indent=2))"
```

## Testing

```bash
uv run pytest -q
```

The test suite covers PDF loading, chunking, retrieval, answer-span selection, engine behavior, evaluation metrics, evaluation reporting, and UI helper functions. The final development test run reported **104 passing tests**. Model-dependent tests are opt-in to keep the default suite independent of model downloads:

```bash
RUN_MODEL_TESTS=1 uv run pytest -q
```

The UI tests cover evidence highlighting, HTML escaping, missing inputs, successful answers, abstention, and document-processing errors. They use mocked engine responses and do not require model downloads. These are function-level tests, not automated browser tests.

## Known limitations

- TF-IDF depends on lexical overlap and can miss relevant passages expressed using different vocabulary.
- PDF extraction and word-based chunking may lose document layout, table structure, or context across pages. Scanned PDFs require OCR, which is not implemented.
- The English extractive QA model cannot synthesize answers across multiple passages and may select incomplete or irrelevant spans.
- Abstention is threshold-based, not a guarantee of correctness. A returned source passage is not proof that the answer is valid.
- Page-level recall is a coarse retrieval measure: retrieving a chunk from the correct page does not guarantee that the chunk contains the required evidence.
- The normalization rules preserve common decimal and signed values but can still conflate technical identifiers; token overlap is not a measure of engineering correctness.
- Evidence highlighting uses simple sentence-boundary heuristics. The original retrieved passage remains available for inspection.
- The demo is intended for local, single-user use; it is not a production deployment.

## Roadmap

- **Version 1:** TF-IDF baseline, extractive QA, source attribution, evaluation, and local demo. The baseline evaluation and UI helper tests are complete. Public release remains subject to confirming project licensing and third-party data permissions.
- **Version 2:** Introduce a semantic embedding retriever while preserving the TF-IDF baseline; compare both with the same reader, dataset, retrieval depths, and answerability settings. Report retrieval quality, answer quality, latency, and error categories.

## Data, attribution, and safety

- `centrifugal_pump_manual.pdf`: a synthetic training manual created for controlled evaluation. It is not documentation for an actual pump.
- `DOE-HDBK-1018-93_VOL1.pdf`: U.S. Department of Energy, *DOE Fundamentals Handbook: Mechanical Science, Volume 1*, DOE-HDBK-1018/1-93. Obtain the document from an authorized source and verify redistribution terms before distributing a copy.
- Pretrained model: [`deepset/minilm-uncased-squad2`](https://huggingface.co/deepset/minilm-uncased-squad2). See its model card for attribution and applicable terms.

The project is an educational AI engineering prototype. Do not rely on its answers for real equipment operation, servicing, or safety-critical decisions. Consult current approved technical documentation and qualified personnel.

## License

Project licensing and third-party data redistribution terms must be confirmed before a public release. No additional license grant is asserted by this README.
