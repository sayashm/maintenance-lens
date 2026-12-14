# MaintenanceLens — Project Instructions

## 1. Project goal

MaintenanceLens is a small, portfolio-quality industrial document question-answering project. It uses a Retriever–Reader architecture to extract answers directly from PDF text, cite the source page and passage, and abstain when evidence is insufficient. It is an educational prototype, not a tool for operating or servicing real equipment.

The developer and learner is Sajjad. The AI agent acts as a technical mentor, code reviewer, and testing/documentation assistant. The goal is to learn the implementation, not to have an agent silently build the entire project.

- Local repository: `/Users/sajjad/MyProjects/MaintenanceLens/maintenance-lens`
- Expected remote: `https://github.com/sayashm/maintenance-lens.git`
- Python: 3.12; dependency management: `uv`; tests: `pytest`.
- Discuss the project in Persian; write source code, comments, docstrings, test names, and technical documentation in English.

## 2. Mandatory collaboration rules

1. Inspect the actual repository, existing instructions, files, tests, and Git status before proposing changes. Do not rely solely on this document for current implementation details.
2. Work on one agreed task at a time. Explain the goal, inputs, outputs, acceptance criteria, and necessary concepts in simple language. Let Sajjad write core feature logic himself unless he explicitly requests the full implementation.
3. When Sajjad shares code, review it critically, explain specific errors and improvements, then verify it with tests. Do not advance to the next task until he agrees.
4. The agent may write the tests and improve documentation for the agreed scope. It must not implement new product features, refactor architecture, add packages, or change existing behavior without explicit approval.
5. Never add a Semantic Retriever, Hybrid Retriever, vector database, reranker, generative LLM, fine-tuning, or other new feature merely because it might improve the system. These are separate future tasks requiring approval.
6. Never delete or overwrite existing work, revert commits, discard uncommitted changes, run destructive Git commands, or commit/push without explicit permission. Preserve unrelated user changes. Show a concise summary of edits and verified test results after every task.
7. Do not mark anything complete without evidence. Distinguish code review, manual smoke tests, automated tests, and actual test execution. Keep the progress section of this file (or a linked `docs/PROGRESS.md`) current after each agreed task, without erasing prior decisions.
8. Keep the project small. Prefer simple, maintainable implementations and deterministic tests. Avoid unnecessary abstractions and lengthy detours.

## 3. Immediate priority: recover the TF-IDF baseline

The agent has reportedly already implemented a Semantic Retriever without Sajjad's approval. The exact files, Git state, and integration status have not been independently inspected yet.

**Do not extend or delete that implementation.** First perform a read-only audit:

```bash
git rev-parse --show-toplevel
git remote -v
git status --short --branch
git log -5 --oneline
git diff
git diff --cached
```

Also inspect untracked files, existing agent instructions, `pyproject.toml`, `uv.lock`, the source tree, tests, entry points, README, and any evaluation/UI code. Identify exactly what semantic-related code, dependencies, configuration, or changes were introduced and whether they are committed or uncommitted.

Report the findings to Sajjad and propose the smallest reversible way to restore a **TF-IDF-only default execution path**, without losing the semantic work. An existing standalone semantic module may be left dormant; if isolation requires moving, editing, reverting, or branching, explain the proposed changes and get approval first. Do not use blanket resets or delete files. If the TF-IDF baseline is already intact, leave it alone. Do not add a semantic model to the baseline execution path, download it, or use it for the evaluation of v1.

## 4. Baseline architecture (v1)

```text
PDF document
    -> load_pdf()
    -> chunk_document() / chunk_text()
    -> TfidfRetriever.retrieve(question, top_k)
    -> QAReader.answer_context() for each retrieved chunk
    -> QAEngine.ask() selects best accepted answer
    -> Answer + page number + source passage + scores
```

Expected package layout (verify actual names):

```text
src/maintenance_lens/
  document_loader.py
  chunker.py
  retriever.py
  reader.py
  engine.py
tests/
  test_document_loader.py
  test_chunker.py
  test_retriever.py
  test_reader.py              # missing or unverified
  test_engine.py              # missing or unverified
data/manuals/
  centrifugal_pump_manual.pdf
  doe_mechanical_science_vol1.pdf
```

Technical decisions for the baseline:

- PDF loading with `pypdf`; preserve 1-based page numbers and page text.
- Word-based sliding-window chunking, default 150 words with 30 words overlap; keep chunks within page boundaries; sequential chunk IDs.
- TF-IDF and cosine similarity using scikit-learn; return up to `top_k` positive-score chunks, ordered by score, preserving metadata. Keep the existing working implementation unless a verified bug requires an agreed fix.
- Extractive QA with `deepset/minilm-uncased-squad2` through `AutoTokenizer` and `AutoModelForQuestionAnswering`, rather than the deprecated/removed QA pipeline in the user's installed Transformers version.
- Reader methods: `encode`, `predict`, `select_span`, `extract_span`, `answer_context`. Preserve the existing vectorized span selection, context-token mask, maximum answer length, offsets, and CLS-based no-answer logic.
- `QAEngine.ask()` retrieves chunks, calls the Reader, filters rejected answers and selects the largest accepted `score_margin`, returning metadata. A missing answer returns an explicit empty result.
- `score_margin` is best span logit sum minus CLS null logit sum. It is not a calibrated probability. Threshold 0.0 is a baseline setting, not a validated optimum. Cross-chunk score ranking is a heuristic requiring evaluation.
- Run on CPU by default. Keep dependencies reproducible with `pyproject.toml` and `uv.lock`.

## 5. Known progress and evidence

Status below reflects the previous conversation, not a fresh inspection of the local repository.

| Phase | Status | Evidence |
| --- | --- | --- |
| 1. Project setup | Previously completed | Git remote and clean synchronized main branch reported; recheck current state. |
| 2. PDF loader | Previously completed | 7 passing tests reported. |
| 3. Chunking | Previously completed | 15 passing tests reported; 22 cumulative. |
| 4. TF-IDF retrieval | Previously completed | 12 passing tests reported; 34 cumulative. |
| 5. QA Reader | Implemented, not fully verified | Manual examples succeeded; formal automated tests missing or unverified. |
| 5. QA Engine | Implemented, not fully verified | End-to-end examples succeeded at suitable retrieval depth; formal tests missing or unverified. |
| 6. Evaluation | Pending or unverified | Inspect repo before beginning. |
| 7. UI | Pending or unverified | Inspect repo before beginning. |
| 8. README / release | Pending or unverified | Inspect repo before beginning. |
| v2 Semantic Retrieval | Out of scope for now | Unapproved implementation reportedly exists; audit and preserve separately. |

### Known retrieval failure (valuable baseline evidence)

Synthetic manual, page 3, section 3.2, chunk 4: `every 500 operating hours`.

| Question / setting | Observed outcome |
| --- | --- |
| `How often should the pump bearings be lubricated?`, k=3 | No answer; the correct chunk was not retrieved. |
| Same question, k=6 | Correct answer; chunk 4, page 3, retrieval score ~0.07555, margin ~13.4193. |
| `What is the bearing lubrication interval?`, k=3 | Correct answer; chunk 4, page 3, retrieval score ~0.31364, margin ~6.1593. |
| `Who was the first president of the United States?` | No answer, as expected. |

These are previously observed examples, not aggregate evaluation results. Preserve this failure as a useful example of lexical mismatch (`bearings` vs `bearing`, `lubricated` vs `lubrication`). Do not hide it by changing the question, increasing the default top-k, or altering the threshold without documenting the change. A successful answer at k=6 does not establish overall retrieval quality.

## 6. Next agreed work — tests and documentation first

After the read-only audit and approval of any baseline recovery changes, focus on the following in order.

### Task 5.7 — Document existing code

Review all existing baseline Python modules and add meaningful English docstrings directly below class and function definitions. Use one consistent style (Google-style `Args`, `Returns`, `Raises` when relevant). Describe contracts, units, shapes, edge cases, and assumptions. Comments should explain non-obvious decisions, such as masking invalid spans, offset mapping, CLS scoring, or preserving metadata. Avoid comments that merely repeat code. Do not change runtime behavior in this documentation task. Flag bugs separately for review.

### Task 5.8 — Complete automated tests

Inspect the existing suite first. Do not duplicate or replace working tests unnecessarily. Add tests for every previously untested function and important behavior, in particular:

- Reader initialization: mocked model/tokenizer loading and evaluation mode.
- `encode`: forwards expected parameters and returns the encoded inputs (mock tokenizer).
- `predict`: passes appropriate model inputs, excludes offset metadata and executes inference without gradient tracking (mock model).
- `select_span`: deterministic synthetic logits; correct best span; excludes question/special tokens, rejects reversed spans, enforces maximum length, returns None when no valid span exists.
- `extract_span`: correct character slicing with offsets, preserves original capitalization and punctuation; test documented edge behavior.
- `answer_context`: accepted answer, rejected answer, no valid span, threshold equality and configurable threshold.
- Engine initialization: correct module wiring, mocked where appropriate.
- `ask`: chooses highest accepted margin, preserves page/chunk/source and retrieval score, rejects no-answer candidates, handles no retrieved chunks and all rejected candidates, forwards parameters.
- Optional separate real-model integration test on the synthetic PDF; mark it explicitly so routine unit tests do not require network access or download large models. Use real-model execution only when agreed and feasible.

Use small deterministic fixtures, synthetic tensors, `pytest.fixture`, `pytest.mark.parametrize`, and monkeypatch/mocks as appropriate. Do not turn model accuracy into a brittle unit test. Do not assert exact floating-point values where approximation is appropriate. Any test-driven behavioral correction must be explained and approved; never weaken a test merely to make it pass.

Run relevant tests, then the full suite:

```bash
uv run pytest -q
```

Report the actual command, passed/failed/skipped counts, and any blockers. The previous count of 34 is historical, not a target to hard-code. From now on every new feature/function with meaningful behavior requires automated tests before completion.

## 7. Finish v1 before considering v2

### Phase 6 — Evaluation

After tests and documentation are in order, Sajjad implements the core evaluation logic with guidance.

- Create a small, manually verified evaluation dataset (initial target 20 questions): direct, paraphrased, unanswerable, and ambiguous questions. Record document, expected answer(s), answerability and evidence pages/passages. Define how ambiguous questions will be scored before evaluation.
- Use the synthetic document for controlled tests and the DOE document for realistic evaluation. Verify PDF content and redistribution permissions; document sources and any restrictions rather than assuming all external documents are freely redistributable.
- Measure retrieval Recall@1/3/5 using annotated evidence, answer Exact Match and token F1 with documented normalization, no-answer performance, and latency. Define denominators and evaluation scope clearly.
- Report actual results for the unchanged TF-IDF baseline; never invent metrics. If tuning top-k or threshold, separate development/tuning questions from held-out evaluation or explicitly disclose limitations of the small dataset.
- Include evaluation code/tests and reproducible commands. Record failure cases, especially lexical mismatch, extraction errors, and incorrect abstention.

### Phase 7 — User interface

After evaluation, agree on a minimal Gradio interface. If dependency compatibility is an issue, discuss a simple CLI fallback first. Show the question, answer or explicit insufficient-evidence message, page, source passage and clearly labeled scores. Load the model/index once per document when appropriate. Keep the UI small; do not introduce a server architecture or vector database.

### Phase 8 — README and GitHub readiness

Provide a clear English README with project goal, architecture, setup, run commands, test instructions, example outputs, evaluation results, known limitations, source/data attribution and educational safety disclaimer. Include appropriate licensing, and do not commit secrets, local environments, caches, downloaded model weights, or non-redistributable data. Verify Git status and tests. Sajjad decides when to commit and push.

**v1 completion gate:** approved TF-IDF-only execution path, complete relevant automated tests with recorded results, documented code, reproducible evaluation with real metrics, usable demo, README and limitations. Sajjad must explicitly confirm that v1 is finished before beginning v2.

## 8. Future work — only after v1 approval

- Inspect the existing semantic implementation and decide with Sajjad whether to reuse or revise it.
- Add a second retriever using a suitable Hugging Face sentence embedding model (candidate: `sentence-transformers/all-MiniLM-L6-v2`; verify compatibility and suitability then).
- Keep TF-IDF as a baseline. Use the same documents, annotations, metrics and comparable settings to evaluate both retrievers. Add tests before marking the feature complete.
- Consider Hybrid Retrieval and a vector database only if justified by measured requirements. An in-memory embedding matrix is sufficient for the initial small corpus.

## 9. Required first response from the agent

Read this file and inspect the workspace without editing it. Respond in Persian with:

1. Confirmed repository path and actual Git state.
2. Existing files/tests and verified versus unverified progress.
3. Exact semantic-related changes found and whether they affect the TF-IDF baseline.
4. Minimal safe recovery proposal (if needed), and the next single task.
5. Ask Sajjad to approve the proposed recovery/documentation task before making changes.

Do not start implementing semantic retrieval or any other new feature. Do not claim access to the local repository if the workspace is not actually connected.

## Progress update, 13 December 2026

Phase 6 was implemented at Sajjad's explicit request. The active baseline uses
TF-IDF only. See README.md for scoring rules, commands, observed results and
failure cases. The dataset contains 20 questions across two PDFs, including
two diagnostic ambiguous questions. The evaluation tests passed (53 cases).
The complete offline run with cached reader weights passed all 96 tests,
including the real-model integration test. Phase 7 awaits agreement.
