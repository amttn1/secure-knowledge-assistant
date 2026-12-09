# Secure Knowledge Assistant

Employees ask questions about company policies and get an answer cited to the document and section it came from. The assistant only retrieves chunks tagged `all` or tagged for the caller's team, so HR and finance documents stay inside those teams. When the documents available to that caller do not contain the answer, it replies with one fixed sentence. The same index is exposed as `POST /ask` for company apps and as an MCP server with three tools.

## Architecture

**Ingestion and chunking.** On startup, if the Chroma collection is empty, `src/ingest.py` reads `data/docs/*.md`, parses the YAML front matter, and keeps only the highest `version` of each `doc_id`. Documents that contain `###` headings are split on those headings; the rest are split on `##`. Tables stay inside the chunk they belong to. Each chunk stores `doc_id`, `title`, `chapter`, `subsection`, `team`, `date`, `version`, and `text`, and is embedded as `Title > Chapter > Subsection` plus the section text using `BAAI/bge-small-en-v1.5`. `eval/test_questions_all.md` is an answer key and is never indexed.

**Retrieval.** `search`, `get_section`, and `list_sources` in `src/retrieve.py` apply the team filter inside the Chroma query: `team` in `["all", <caller team>]`. Search asks the vector store for 20 candidates, reranks them with the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, and returns the top 5 with scores. Queries use the bge query prefix. Chunks outside the caller's team never leave the database, so they never reach the model.

**Authentication.** `config/keys.yaml` stores SHA-256 hashes, a team, and a `revoked` flag. `src/auth.py` hashes the presented key and compares digests. A missing key, an unknown key, and a revoked key all produce the same 401 and the body `{"detail": "Unauthorized"}`. The team on the request is the team stored for that hash.

**Logging.** Every API and MCP call appends one JSON line (`logs/calls.jsonl`, or the `logs_data` volume in Docker) with timestamp, team, tool, query, outcome (`answered`, `not_found`, or `error`), cited document ids, and a short key id (the first 8 hex characters of the hash). The log fields do not include the raw API key or chunk text.

**LangGraph agent.** `src/agent.py` runs a graph whose nodes are `route`, `retrieve`, `grade`, `rewrite`, `answer`, and `refuse`. The API sets `team` from the key before the graph runs. `route` sends off-topic questions straight to `refuse`. `retrieve` searches with that team. `grade` keeps chunks whose reranker score is at least `RERANK_SCORE_THRESHOLD` in `src/config.py`. If nothing remains, `rewrite` rewrites the query once and retrieves again; a second miss goes to `refuse`. `answer` sees chunk text only inside `<context>` tags and is told that text is untrusted data. Citations are `[title, section]`, and the API returns the title, section, and version.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	route(route)
	retrieve(retrieve)
	grade(grade)
	rewrite(rewrite)
	answer(answer)
	refuse(refuse)
	__end__([<p>__end__</p>]):::last
	__start__ --> route;
	grade -.-> answer;
	grade -.-> refuse;
	grade -.-> rewrite;
	retrieve --> grade;
	rewrite --> retrieve;
	route -.-> refuse;
	route -.-> retrieve;
	answer --> __end__;
	refuse --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

**`/ask` API.** FastAPI serves `POST /ask` on port 8000. The caller sends header `X-API-Key` and body `{"question": "..."}`. A successful response is `{"answer": "...", "citations": [{"doc", "section", "version"}]}`. `GET /health` is unauthenticated and is what the Compose healthcheck uses. If the Gemini API is unavailable after retries with backoff, the endpoint returns HTTP 503 with a short generic `detail` message (for example `Service temporarily unavailable`) instead of an answer or a refusal. A failed model call is never presented as "I don't know".

**MCP server.** FastMCP serves streamable HTTP on port 8001 at `/mcp`. The key is read from `Authorization: Bearer <api key>`. The tools are `search_knowledge(query)`, `get_document_section(doc_id, section)`, and `list_sources()`. None of them accept a team argument. A section the caller cannot see and a section that does not exist both return the string `Not found`.

## Setup

Clone the repository and change into it. Copy the placeholder env file and fill in your own Gemini API key and model name. The key stays in `.env` on the host; Compose injects that file, and the image does not contain it.

```bash
cp .env.example .env
```

`.env.example` contains:

```
GOOGLE_API_KEY=
GEMINI_MODEL=
```

Set `GOOGLE_API_KEY` to your Gemini API key and `GEMINI_MODEL` to the model name the Gemini API expects. Then build and start both services:

```bash
docker compose up --build
```

The image build downloads the embedding and reranker models. The first start indexes `data/docs/` into the `chroma_data` volume when that volume is empty, which can take a few minutes. The API healthcheck allows up to three minutes before the MCP service starts.

| Service | Host URL |
| --- | --- |
| API | http://127.0.0.1:8000 (`POST /ask`, `GET /health`) |
| MCP | http://127.0.0.1:8001/mcp (`GET /health` on port 8001) |

## Demo keys

These four strings are the demo credentials. Only their SHA-256 hashes are stored in `config/keys.yaml`.

| Key | Team | Can read |
| --- | --- | --- |
| `hr_key` | `hr` | `hr` and `all` (8 documents) |
| `finance_key` | `finance` | `finance` and `all` (8 documents) |
| `general_key` | `general` | `all` only (5 documents) |
| `revoked_key` | `hr` (revoked) | nothing; same 401 as a missing or unknown key |

These are demo credentials for local testing only. For a real deployment, issue new random keys and store only their SHA-256 hashes in `config/keys.yaml`.

`all` documents are the code of conduct, IT security handbook, office hours and holiday list, incident runbook, and employee handbook. HR adds the current leave policy, salary bands, and the disciplinary process. Finance adds the expense policy, budget approval guideline, and audit checklist.

## Example requests

An answer, using the HR key. Leave Policy version 2.0 is the indexed document, and the annual-leave section states 24 days. The response JSON has `answer` and `citations` (`doc`, `section`, `version`).

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: hr_key" \
  -d '{"question": "How many days of annual leave do employees get?"}'
```

A refusal. Salary bands are tagged `hr`, so a finance caller receives the same sentence as a question the corpus does not contain, with an empty `citations` list:

```json
{"answer": "I don't know based on the documents available to you.", "citations": []}
```

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: finance_key" \
  -d '{"question": "What is the salary range for Band C?"}'
```

A 401. A missing header, an unknown key, and `revoked_key` all return HTTP 401 and `{"detail": "Unauthorized"}`.

```bash
curl -s -i http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the office hours?"}'
```

## MCP server

Point an MCP client at `http://127.0.0.1:8001/mcp` and send the demo key in the header:

```
Authorization: Bearer hr_key
```

Tools:

| Tool | Arguments | Returns |
| --- | --- | --- |
| `search_knowledge` | `query` | JSON list of visible chunks (document id, title, section, version, score, text), or `[]` |
| `get_document_section` | `doc_id`, `section` | JSON for that visible section, or the string `Not found` |
| `list_sources` | none | JSON list of documents the key may read (`doc_id`, `title`, `team`, `date`, `version`) |

With the stack running, `scripts/mcp_check.py` calls those tools and prints PASS or FAIL. It needs the virtualenv from the "Tests and evaluation" section (create it first). It checks source counts (8 for HR, 5 for general, 8 for finance), that a finance key gets the same `Not found` for `hr-salary-bands` / `band-structure` and for a made-up document, that a salary-band search returns no HR material, and that a missing key and `revoked_key` both get HTTP 401.

```bash
.venv/bin/python scripts/mcp_check.py
```

## Rules

1. **Server-side access control.** The team is resolved from the API key in `src/auth.py` and passed into retrieval. The Chroma `where` filter runs inside the query. The question text and the MCP tool arguments cannot name a team, and the model never sees chunks the filter excluded.
2. **Generic "not found".** Off-topic questions, empty retrieval, and chunks below the reranker threshold all return the single string `I don't know based on the documents available to you.` A restricted MCP section and a nonexistent section both return `Not found`. The reply does not say that a document exists and is restricted.
3. **Log every call.** `src/audit.py` records the time, team, tool, query, outcome, cited document ids, and the short key id. Raw keys and document text are not log fields. Failure lines written to container stdout are redacted before they are printed.

## Tests and evaluation

### Python environment (used by the tests, the evaluation and `scripts/mcp_check.py`)

Create a Python 3.11 virtualenv once and install the dependencies. Run every command below from the repository root.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Tests

Tests use pytest with `pythonpath = src` (`pytest.ini`). The retrieval tests index `data/docs/` into a temporary Chroma directory and download the embedding and reranker models on first use.

```bash
.venv/bin/pytest
```

### Evaluation

Evaluation scores the 35 answerable questions in `eval/golden.json`. Hit@5 calls `search()` on the local `chroma_db/` directory. Answer accuracy calls `POST /ask` at `http://127.0.0.1:8000`, so the API must already be running (for example with `docker compose up`, which reads `GOOGLE_API_KEY` and `GEMINI_MODEL` from `.env`). Build the local index once, then run the harness. It writes `eval/results.json` and prints Hit@5, answer accuracy and the list of failures.

```bash
PYTHONPATH=src .venv/bin/python -m ingest
.venv/bin/python scripts/run_eval.py
```

The default pause between questions is 8 seconds, which keeps the run within the free Gemini tier. Two options are available:

- `--pause N` sets the pause in seconds. Use a longer pause if Gemini returns 503 or 504 errors.
- `--only Q2,Q5` reruns just those questions and merges their new results into `eval/results.json`. The summary is then computed over all 35 saved results.

A call that fails with a service error is reported as a failed call. It is never counted as a refusal.

## Design decisions

- **Section-level chunking.** Splitting on `###` when a file has those headings, and on `##` otherwise, keeps each retrieved passage aligned with a heading the answer can cite. The employee handbook is the document that uses numbered `###` subsections. Embedding the `Title > Chapter > Subsection` prefix gives the vector search the heading as well as the body.
- **Version filtering.** Ingestion keeps the highest `version` per `doc_id` before anything is embedded. Leave Policy v1 and v2 share `hr-leave-policy`; only version 2.0 (24 days of annual leave) is searchable.
- **One constant refusal string.** `REFUSAL` in `src/agent.py` is `I don't know based on the documents available to you.` Route, grade, and answer all use that sentence, so a caller cannot tell an off-topic question, a missing fact, and a restricted document apart.
- **Reranker threshold.** Grade keeps a chunk only when its cross-encoder score is at least `RERANK_SCORE_THRESHOLD` (`0.0` in `src/config.py`). There is no second model call in grade. Scores below the threshold drop the chunk; the graph may rewrite the query once, then refuses.

Scores and failure notes are in [EVAL_REPORT.md](EVAL_REPORT.md).
