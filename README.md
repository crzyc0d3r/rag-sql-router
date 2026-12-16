# Routing questions between RAG and SQL

Route each question to SQL for structured data or to document retrieval for text. The workflow generates an answer from the tool output and checks it against a trust threshold. A low score triggers a fallback response.

[Run the project](#run-it) · [Code map](#code-map)

The project ships two interchangeable implementations behind the same interfaces:

| Mode | What runs | Needs |
| --- | --- | --- |
| **offline** (default) | Pure-Python core: SQLite + deterministic Text-to-SQL, hashed TF-IDF document retrieval with extractive answers, keyword router, heuristic local validator | Python 3.10+, numpy |
| **real** | [LlamaIndex](https://docs.llamaindex.ai) event-driven `Workflow`, `NLSQLTableQueryEngine`, [Docling](https://github.com/docling-project/docling) document conversion, [Milvus](https://github.com/milvus-io/milvus) vector store, Qwen3 via [OpenRouter](https://openrouter.ai/docs/quick-start), [Cleanlab Codex](https://help.cleanlab.ai/codex/) validation | `requirements-real.txt`, API keys, a Milvus instance |

The real-mode design mirrors the upstream reference implementation at
[patchy631/ai-engineering-hub/rag-sql-router](https://github.com/patchy631/ai-engineering-hub/tree/main/rag-sql-router);
the code here is a modular rewrite with a fully tested offline path.

## Why: the reliability gap in agentic RAG

Agents that pick tools, run queries and synthesize answers fail in ways that look plausible: a
Text-to-SQL step silently returns the wrong rows, retrieval misses the relevant passage and the
model fills the gap with prior knowledge, or a tool error becomes a confident-sounding sentence.
None of that is visible in the final chat bubble.

This project treats validation as a first-class workflow step. Every answer carries a
**trust score in [0, 1]**, a set of named **evaluation checks with reasoning**, and a
**guardrail decision**. When the validator says the answer is not trustworthy the user gets the
safe fallback (`"I'm sorry, I couldn't find an answer — can I help with something else?"`) and the
UI shows why. In production the validator is Cleanlab Codex, which can additionally escalate
questions to subject-matter experts and serve their answers back (`expert_answer`).

## The five-step workflow

1. **Tool selection** - the LLM (real mode) or the keyword router (offline) picks `sql_tool` or
   `document_tool` for the question.
2. **Query translation** - natural language becomes SQL (`NLSQLTableQueryEngine` / the local
   template engine) or a retrieval query (embedding / hashed TF-IDF vector).
3. **Tool execution** - the SQL runs against the read-only `city_stats` SQLite table, or the
   top-k chunks are retrieved from the vector store. The output is the *enriched context*.
4. **Answer generation** - the LLM (real) or the template/extractive answerer (offline) drafts
   an answer grounded in that context.
5. **Validation** - the validator scores the draft (trust score, per-check scores, reasoning),
   decides `should_guardrail`, and the workflow returns either the draft, the expert answer, or
   the fallback. The Streamlit UI and the CLI show the Trust Score plus the evaluation details.

In real mode steps 1-4 run inside a LlamaIndex `Workflow` whose `@step` methods
(`prepare_chat -> chat -> dispatch_calls -> call_tool -> gather`) loop until the LLM answers
without requesting another tool call (`achat_with_tools`). The document tool validates with
Codex inside the tool call, exactly like the reference; the final answer is validated again for
the SQL path.

## Code map

| File | Responsibility |
| --- | --- |
| [`app.py`](app.py) | Streamlit chat UI: mode switch, session-only API keys, document upload, database viewer (table + bar chart + read-only SQL box), per-message Trust Score badge and "Evaluation details" panel |
| [`conftest.py`](conftest.py) | Makes the package importable without installation; shared pytest fixtures (temp database, document store, offline workflow) |
| [`pyproject.toml`](pyproject.toml) | Package metadata, `rag-sql-router` console script, pytest configuration |
| [`requirements.txt`](requirements.txt) / `requirements-real.txt` | Core dependencies (numpy, pytest) / optional real-mode stack (LlamaIndex, OpenRouter, HuggingFace embeddings, Docling, Milvus, Cleanlab Codex, SQLAlchemy, Streamlit, torch) |
| [`.env.example`](.env.example) | Placeholder environment variables (`OPENROUTER_API_KEY`, `CODEX_API_KEY`, `MILVUS_URI`, ...) |
| [`.gitignore`](.gitignore) | Ignores secrets, the generated SQLite file, caches and Milvus docker artifacts |
| [`.streamlit/config.toml`](.streamlit/config.toml) | Disables Streamlit usage statistics |
| [`rag_sql_router/__init__.py`](rag_sql_router/__init__.py) | Package exports and version |
| [`rag_sql_router/__main__.py`](rag_sql_router/__main__.py) | `python -m rag_sql_router` entry point |
| [`rag_sql_router/cli.py`](rag_sql_router/cli.py) | `ask` and `init-db` commands, mode resolution, text/JSON rendering of a `WorkflowResult` |
| [`rag_sql_router/config.py`](rag_sql_router/config.py) | `Settings` (paths, threshold, top_k, model, keys), minimal `.env` loader, `auto`/`offline`/`real` mode resolution |
| [`rag_sql_router/factory.py`](rag_sql_router/factory.py) | Assembles the offline workflow or the real LlamaIndex workflow behind one `build_workflow(settings)` call |
| [`rag_sql_router/core/__init__.py`](rag_sql_router/core/__init__.py) | Re-exports the framework-free core API |
| [`rag_sql_router/core/db.py`](rag_sql_router/core/db.py) | Creates and seeds the `city_stats` SQLite table (script + function); read-only connections; SELECT-only SQL guard |
| [`rag_sql_router/core/text2sql.py`](rag_sql_router/core/text2sql.py) | Deterministic, schema-aware natural-language -> SQL templates with case-insensitive entity matching against table values; returns SQL, parameters and a natural-language answer, or an honest "could not translate" |
| [`rag_sql_router/core/retrieval.py`](rag_sql_router/core/retrieval.py) | Loads `.md`/`.txt` files, heading-aware chunking, hashed TF-IDF embeddings over numpy with cosine retrieval, extractive answerer that refuses when overlap is too low |
| [`rag_sql_router/core/tools.py`](rag_sql_router/core/tools.py) | `Tool` interface (`translate` / `execute` / `generate_answer`) plus the offline `SQLTool` and `DocumentTool` |
| [`rag_sql_router/core/router.py`](rag_sql_router/core/router.py) | `Router` interface, keyword `KeywordRouter`, the five-step `HybridWorkflow`, `WorkflowResult` and the step trace |
| [`rag_sql_router/core/validation.py`](rag_sql_router/core/validation.py) | `Validator` interface, `TrustReport` / `EvalCheck`, guardrail application, heuristic `LocalValidator` |
| [`rag_sql_router/core/textutils.py`](rag_sql_router/core/textutils.py) | Tokenizer, stemmer, stopwords and markdown-aware sentence splitter shared by retrieval, routing and validation |
| [`rag_sql_router/backends/__init__.py`](rag_sql_router/backends/__init__.py) | Lazy-import helpers and `MissingDependencyError` with actionable install messages |
| [`rag_sql_router/backends/openrouter_llm.py`](rag_sql_router/backends/openrouter_llm.py) | LlamaIndex `OpenRouter` LLM factory (Qwen3, tool calling) and the `BAAI/bge-small-en-v1.5` embedding model |
| [`rag_sql_router/backends/llamaindex_tools.py`](rag_sql_router/backends/llamaindex_tools.py) | `sql_tool` (`QueryEngineTool` over `NLSQLTableQueryEngine` + SQLAlchemy) and `document_tool` (Docling + `MarkdownNodeParser` + `MilvusVectorStore`, dim 384) that validates with the configured `Validator` |
| [`rag_sql_router/backends/llamaindex_workflow.py`](rag_sql_router/backends/llamaindex_workflow.py) | Event-driven `RouterOutputAgentWorkflow` (LlamaIndex `Workflow`/`step`/`Context`) and the `LlamaIndexHybridWorkflow` adapter that returns a `WorkflowResult` |
| [`rag_sql_router/backends/codex_validator.py`](rag_sql_router/backends/codex_validator.py) | Cleanlab Codex implementation of `Validator` (`Client().create_project`, `Project.from_access_key`, `project.validate(...)`) mapped onto `TrustReport` |
| [`sample_docs/travel_policy.md`](sample_docs/travel_policy.md) | Fictional travel and expense policy used by the offline document tool |
| [`sample_docs/product_faq.md`](sample_docs/product_faq.md) | Fictional smart-thermostat FAQ |
| [`sample_docs/remote_work_handbook.md`](sample_docs/remote_work_handbook.md) | Fictional remote-work handbook |
| [`tests/test_db.py`](tests/test_db.py) | Seeding, distinct values, SELECT-only guard, SQLite-level read-only connections |
| [`tests/test_text2sql.py`](tests/test_text2sql.py) | Sixteen question templates, case-insensitive entities, number parsing, refusal of unknown questions |
| [`tests/test_retrieval.py`](tests/test_retrieval.py) | Chunking, right-document retrieval, extractive grounding sentence, refusal on low overlap, text helpers |
| [`tests/test_router.py`](tests/test_router.py) | Population/state questions -> `sql_tool`, policy questions -> `document_tool`, single-tool and empty cases |
| [`tests/test_validation.py`](tests/test_validation.py) | Trust report fields, high trust for grounded answers, guardrail for refusals/failures, configurable threshold, serialization |
| [`tests/test_workflow.py`](tests/test_workflow.py) | End-to-end offline workflow: SQL, document, guardrailed unanswerable questions, trace, JSON output |
| [`tests/test_cli.py`](tests/test_cli.py) | `init-db` and `ask` smoke tests through `python -m rag_sql_router` |
| [`tests/test_backends.py`](tests/test_backends.py) | Clean `ImportError`s without llama-index / cleanlab-codex; Codex response mapping with a fake project; mode resolution |
| [`tests/test_app.py`](tests/test_app.py) | Headless Streamlit UI test with `AppTest` (skipped when streamlit is not installed) |

## How the pieces fit together

![Routing questions between RAG and SQL · Architecture and data flow](docs/architecture.svg)

Both layers produce the same `WorkflowResult` (answer, tool used, SQL or retrieved chunks,
`TrustReport`, step trace), so the CLI and the UI do not care which mode produced it.

## Run it

### Install and test (offline, no keys)

```bash
cd rag-sql-router
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
```

The suite runs in a couple of seconds without network access. `tests/test_app.py` is skipped
unless Streamlit is installed.

### Create the database

```bash
python -m rag_sql_router init-db            # writes ./city_database.sqlite
```

Output:

```
Created .../city_database.sqlite with 6 rows in table city_stats
```

`ask` creates the database automatically if it is missing, so this step is optional.

### Ask questions from the CLI

A SQL question:

```bash
python -m rag_sql_router ask "What is the population of Chicago?"
```

```
Question    : What is the population of Chicago?
Mode        : offline
Tool used   : sql_tool (question mentions database entities 'chicago' and SQL keywords 'population')
SQL         : SELECT city_name, population FROM city_stats WHERE lower(city_name) = lower('Chicago')
Rows (1)    : ('Chicago', 2665000)

Answer      : The population of Chicago is 2,665,000.

Trust score : 1.00  [PASS]  (validator: local, threshold: 0.50)
Reasoning   : Passed: trust score 1.00 meets the threshold 0.50.
Evaluation details:
  tool_execution         1.00  The sql_tool ran successfully.
  context_support        1.00  The SQL query returned 1 row(s).
  grounding              1.00  3/3 answer terms appear in the retrieved context.
  relevance              1.00  2/2 question terms are covered by the answer or context.
  answer_completeness    1.00  The answer is a substantive statement.
Elapsed     : 11 ms
```

A document question (the folder defaults to `sample_docs/`; pass your own `.md`/`.txt` folder):

```bash
python -m rag_sql_router ask "How much is the daily meal allowance for domestic travel?" --docs sample_docs/
```

```
Question    : How much is the daily meal allowance for domestic travel?
Mode        : offline
Tool used   : document_tool (question mentions document keywords 'travel', 'meal', 'allowance')
Query       : daily meal allowance domestic travel
Retrieved chunks (3):
  - [travel_policy.md | score 0.50] Meals are reimbursed up to a daily allowance of 75 USD for domestic travel and 100 USD ...
  - [travel_policy.md | score 0.06] This policy applies to all Northwind Robotics employees and contractors who travel ...
  - [travel_policy.md | score 0.04] All flights and hotels must be booked through the Concur travel portal at least 14 days ...

Answer      : Meals are reimbursed up to a daily allowance of 75 USD for domestic travel and 100 USD for international travel.

Trust score : 1.00  [PASS]  (validator: local, threshold: 0.50)
...
```

An unanswerable question is guard-railed:

```bash
python -m rag_sql_router ask "What is the capital of France?"
```

```
Tool used   : document_tool (no city-statistics signals found; defaulting to the document tool)
Retrieved chunks (0):

Answer      : I'm sorry, I couldn't find an answer — can I help with something else?
Draft       : The provided context does not contain enough information to answer this question.

Trust score : 0.10  [GUARDRAILED]  (validator: local, threshold: 0.50)
Reasoning   : Guardrailed: hard check(s) failed (answer_completeness); trust score 0.10.
Evaluation details:
  tool_execution         1.00  The document_tool ran successfully.
  context_support        0.00  No document chunks were retrieved for the question.
  grounding              0.00  0/6 answer terms appear in the retrieved context.
  relevance              0.00  0/2 question terms are covered by the answer or context.
  answer_completeness    0.00  The answer is a refusal or a could-not-translate message.
```

Questions the Text-to-SQL engine cannot express over `city_stats` (for example
`"Who is the mayor of Chicago?"`) fail the `tool_execution` check and are guard-railed the same
way rather than answered with a guessed query.

Useful flags: `--json` (full result including the trace), `--verbose` (print the trace),
`--threshold 0.7` (stricter guardrail), `--top-k 5`, `--no-docs` (SQL tool only),
`--offline` / `--real` (force a mode; `auto` uses real mode only when `OPENROUTER_API_KEY` is set
and the real-mode packages are installed).

### Streamlit UI

```bash
pip install streamlit          # or: pip install -r requirements-real.txt
streamlit run app.py
```

The sidebar selects offline or real mode, takes the OpenRouter and Codex keys for the current
session only (never persisted), lets you point at a document folder or upload files, and sets the
guardrail threshold. The **Database** tab shows the `city_stats` table, a population bar chart and
a read-only SQL box. Each assistant message in the **Chat** tab carries a Trust Score badge and an
expandable **Evaluation details** panel with the per-check scores and reasoning, the SQL and rows
or the retrieved chunks, and the five-step trace.

### Real mode: LlamaIndex + OpenRouter + Milvus + Cleanlab Codex

1. Start Milvus standalone in Docker:

   ```bash
   curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.sh -o standalone_embed.sh && bash standalone_embed.sh start
   ```

2. Install the real-mode stack (downloads torch and the embedding model on first use):

   ```bash
   pip install -r requirements-real.txt
   ```

3. Configure keys (copy `.env.example` to `.env` or export the variables):

   ```bash
   OPENROUTER_API_KEY=...        # https://openrouter.ai/docs/quick-start
   OPENROUTER_MODEL=qwen/qwen3-coder   # any OpenRouter model with tool calling
   CODEX_API_KEY=...             # https://help.cleanlab.ai/codex/
   MILVUS_URI=http://localhost:19530
   ```

4. Run with `--real` (or leave `auto` on now that the key is present):

   ```bash
   python -m rag_sql_router ask "Which cities have a population above 2 million?" --real
   python -m rag_sql_router ask "What does the handbook say about VPN use?" --real --docs sample_docs/
   streamlit run app.py     # pick "real" in the sidebar
   ```

In real mode the document tool accepts PDF, DOCX, PPTX, TXT and MD files (converted to markdown
by Docling and split with `MarkdownNodeParser`), embeddings come from `BAAI/bge-small-en-v1.5`
(dim 384) stored in a fresh Milvus collection, the LLM is Qwen3 served by OpenRouter, and Cleanlab
Codex produces the trust score, the guardrail decision and expert answers. If `CODEX_API_KEY` is
not set, real mode falls back to the local heuristic validator so answers are still scored.

## About the validators

The **local validator is a heuristic stand-in** meant to make the workflow runnable and testable
without any service: it combines tool success, evidence availability, answer-to-context grounding,
question relevance and refusal detection into a score. It cannot detect a fluent answer that is
grounded in the wrong passage (a lexical mismatch such as answering a phone-compatibility
question with a sentence about phone support hours will pass it). **Cleanlab Codex is the
production validator**: it evaluates trustworthiness with a model, applies configurable
guardrails, logs every response for review, and lets subject-matter experts supply answers that
are served automatically the next time the question appears.

## Links

- Upstream reference: https://github.com/patchy631/ai-engineering-hub/tree/main/rag-sql-router
- LlamaIndex: https://docs.llamaindex.ai
- Milvus: https://github.com/milvus-io/milvus
- Docling: https://github.com/docling-project/docling
- Cleanlab Codex: https://help.cleanlab.ai/codex/
- OpenRouter: https://openrouter.ai/docs/quick-start
- Streamlit: https://streamlit.io
