# yt2blog

yt2blog turns a YouTube video into an SEO-ready blog post. It reads the video's transcript, checks the claims against web research, plans the article for a reader who would search for the topic, and writes it in Markdown with a title, meta description, slug and keywords.

This is a personal, non-commercial project. Videos and transcripts belong to their creators, every post credits the original video, and no copyright infringement is intended; see [Content and copyright](#content-and-copyright).

## Live demo

The backend and frontend are deployed as separate services on free hosting. Each one goes to sleep after 15 minutes without traffic and takes about a minute to start again, so wake them in this order:

1. **Start the backend:** open [yt2blog-ziub.onrender.com/health](https://yt2blog-ziub.onrender.com/health) and wait until it shows `{"status":"ok"}`.
2. **Then open the web app:** [yt2blog-frontend.onrender.com](https://yt2blog-frontend.onrender.com).

If the web app is opened while the backend is still asleep, it shows "Can't reach the blog service". Wait for step 1 to finish, then reload the web app. Free LLM quotas are also small, so a post may take several minutes or fail at busy times.

## Contents

- [Live demo](#live-demo)
- [Features](#features)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Running locally](#running-locally)
- [Configuration](#configuration)
- [API](#api)
- [Testing and code quality](#testing-and-code-quality)
- [Deployment](#deployment)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Content and copyright](#content-and-copyright)
- [License](#license)

## Features

- **Video to article:** paste a YouTube URL (watch, short, embed or `youtu.be` link) or an 11-character video ID.
- **Web research:** before planning, the model runs web searches to fill gaps in the video and to check its claims. Where the research shows a claim is wrong or disputed, the post is instructed to use the corrected information.
- **Reader-focused structure:** the post follows a plan built around what a reader searching for the topic needs, not the order of the video, and leaves out video-only material such as greetings, sponsor segments and calls to subscribe.
- **SEO metadata:** title, meta description, URL slug and keywords, kept separate from the article.
- **Source credit:** every post ends with a link to the original video and its channel.
- **Any caption language:** English captions are preferred; otherwise YouTube's English translation, then the original language. Posts are always written in English.
- **Background jobs:** the API returns a job ID immediately and the web page shows live progress (fetching, researching, planning, writing). A job link can be reopened later.
- **Three interfaces:** a web page, a REST API and a command-line tool.

## How it works

Each post is produced by a [LangGraph](https://langchain-ai.github.io/langgraph/) pipeline with three LLM calls:

```
START → ingest_video → research → tools → plan_post → write_post → assemble → END
```

| Step | What it does | LLM call |
|---|---|---|
| `ingest_video` | Validates the URL, fetches the title and channel (YouTube oEmbed) and the transcript | No |
| `research` | Reads the transcript and requests up to 8 web searches in one response | Yes |
| `tools` | Runs the searches through Tavily | No |
| `plan_post` | Produces a structured plan: audience, angle, title, sections, key points and SEO fields | Yes |
| `write_post` | Writes the full article in Markdown from the plan, transcript and research | Yes |
| `assemble` | Adds the source credit line and attaches the SEO metadata | No |

The plan and the article are requested as structured output validated against Pydantic schemas, so a malformed response is caught instead of being passed on.

## Architecture

```
Browser ──► Frontend (Streamlit) ──HTTP──► Backend (FastAPI)
                                             │
                                             ├── Job runner (thread pool) ──► LangGraph pipeline
                                             │                                   ├── YouTube / Supadata (transcripts)
                                             │                                   ├── Tavily (web search)
                                             │                                   └── Gemini / OpenRouter (LLMs)
                                             └── Job store ──► PostgreSQL (Neon) or in-memory
```

- **Frontend:** a Streamlit page that submits a video, polls the job every few seconds and shows the result in three tabs (preview, Markdown, SEO), with a download button. The job ID is kept in the page URL (`?job=...`), so a finished post can be reopened.
- **Backend:** a FastAPI service. `POST /api/v1/jobs` stores a queued job and hands it to a bounded thread pool; `GET /api/v1/jobs/{job_id}` returns the job's status, current step and, once finished, the post or a user-safe error message.
- **Job store:** PostgreSQL when `DATABASE_URL` is set, so jobs survive restarts; otherwise an in-memory store for local development.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.13 |
| Orchestration | LangGraph, LangChain (`init_chat_model`, structured output, tool calling) |
| LLMs | Google Gemini (primary), OpenRouter (fallback); any provider supported by `init_chat_model` can be added |
| Web search | Tavily |
| Transcripts | `youtube-transcript-api`, with the Supadata API as a fallback |
| Backend | FastAPI, Uvicorn, Pydantic, pydantic-settings |
| Database | PostgreSQL (Neon), psycopg 3 with a connection pool |
| Frontend | Streamlit, httpx |
| Reliability | tenacity (retries), per-call deadlines, model fallbacks |
| Observability | loguru (plain or JSON logs), LangSmith tracing (optional) |
| Tooling | uv, Ruff, mypy, pytest |
| Deployment | Docker (multi-stage builds), Docker Compose, Render |

## Repository layout

```
.
├── backend/
│   ├── src/yt2blog/
│   │   ├── api/          FastAPI app, job runner, job stores, request and response models
│   │   ├── pipeline/     LangGraph graph, nodes, prompts, state
│   │   ├── schemas/      Pydantic models for video data and blog output
│   │   ├── services/     YouTube, Supadata, LLM and search clients
│   │   ├── cli.py        Command-line entry point
│   │   ├── config.py     Settings loaded from environment variables
│   │   └── errors.py     Application errors with user-safe messages
│   ├── tests/
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/yt2blog_ui/   Streamlit page, API client, settings
│   ├── tests/
│   ├── Dockerfile
│   └── .env.example
├── compose.yaml          Runs both services locally
├── LICENSE
├── NOTICE
└── README.md
```

The backend and frontend are separate Python projects with their own dependencies and images, and talk to each other only over HTTP.

## Running locally

### Prerequisites

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- API keys:
  - [Tavily](https://tavily.com) (required, for web research)
  - At least one LLM provider: [Google AI Studio](https://aistudio.google.com) (Gemini) or [OpenRouter](https://openrouter.ai)
  - Optional: [Supadata](https://supadata.ai) (transcripts on cloud hosts), [LangSmith](https://smith.langchain.com) (tracing), a PostgreSQL database
- Docker, only for the container setup

### Backend

```bash
cd backend
cp .env.example .env        # then fill in your keys
uv sync
uv run uvicorn yt2blog.api.app:app --reload --reload-dir src
```

The API is available at `http://127.0.0.1:8000`, with interactive docs at `http://127.0.0.1:8000/docs`.

### Frontend

In a second terminal:

```bash
cd frontend
uv sync
uv run streamlit run src/yt2blog_ui/app.py
```

Open `http://localhost:8501`. The frontend expects the backend at `http://127.0.0.1:8000` unless `BACKEND_URL` is set.

### Command line

The pipeline can also run without the API:

```bash
cd backend
uv run yt2blog https://www.youtube.com/watch?v=abcDEF12345 --output post.md
```

The post is written to the file (or to stdout without `--output`); logs and errors go to stderr.

### Docker Compose

From the repository root, with `backend/.env` filled in:

```bash
docker compose up --build
```

This builds and starts both services: the frontend at `http://localhost:8501` and the API at `http://localhost:8000`.

## Configuration

The backend reads its settings from environment variables, or from `backend/.env` when present. Settings are validated at startup, so a missing key or an invalid value stops the app with a clear message instead of failing in the middle of a job. See [`backend/.env.example`](backend/.env.example) for a complete template.

| Variable | Required | Default | Description |
|---|---|---|---|
| `LLM_PROVIDER` | Yes | | `google_genai` or `openrouter` |
| `LLM_MODEL` | Yes | | Model name for the provider |
| `LLM_FALLBACK_PROVIDER` | No | | Provider tried when the primary model fails |
| `LLM_FALLBACK_MODEL` | No | | Model for the fallback provider; set both or neither |
| `GEMINI_API_KEY` | If Gemini is used | | Google AI Studio key |
| `OPENROUTER_API_KEY` | If OpenRouter is used | | OpenRouter key |
| `TAVILY_API_KEY` | Yes | | Tavily key for web research |
| `SUPADATA_API_KEY` | No | | Fetches transcripts when YouTube blocks the server |
| `DATABASE_URL` | No | | PostgreSQL connection string; without it, jobs are kept in memory |
| `LLM_TIMEOUT_SECONDS` | No | `600` | Hard limit for one LLM call before the fallback is tried |
| `LLM_MAX_RETRIES` | No | `2` | Retries for a rate-limited call, after the wait the provider asks for |
| `HTTP_TIMEOUT_SECONDS` | No | `10` | Timeout for each request to YouTube |
| `MAX_CONCURRENT_JOBS` | No | `1` | Jobs run at the same time; more wait in the queue |
| `APP_ENV` | No | `development` | `development` or `production` |
| `LOG_LEVEL` | No | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `LOG_JSON` | No | `false` | One JSON object per log line |
| `LANGSMITH_TRACING` | No | `false` | Send traces of every LLM call to LangSmith |
| `LANGSMITH_API_KEY` | If tracing is on | | LangSmith key |
| `LANGSMITH_PROJECT` | No | `yt2blog` | Project name for the traces |
| `LANGSMITH_ENDPOINT` | No | US endpoint | Use the EU endpoint for EU accounts |

The frontend has a single setting, `BACKEND_URL`, the base URL of the API.

Model names live only in configuration, never in code, so switching models or providers is a configuration change.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/jobs` | Start a job. Returns `202 Accepted` with a `job_id` |
| `GET` | `/api/v1/jobs/{job_id}` | Job status, current step, and the post or error |
| `GET` | `/health` | Health check |

Start a job:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"video_url": "https://www.youtube.com/watch?v=abcDEF12345"}'
```

```json
{"job_id": "5f0c3b9e1a2d4c6e8f7a9b0c1d2e3f4a"}
```

Poll it until `status` is `succeeded` or `failed`:

```bash
curl http://127.0.0.1:8000/api/v1/jobs/5f0c3b9e1a2d4c6e8f7a9b0c1d2e3f4a
```

```json
{
  "job_id": "5f0c3b9e1a2d4c6e8f7a9b0c1d2e3f4a",
  "status": "succeeded",
  "step": null,
  "error": null,
  "result": {
    "markdown": "# Post title\n\n...",
    "seo": {
      "title": "Post title",
      "meta_description": "...",
      "slug": "post-title",
      "keywords": ["..."]
    }
  }
}
```

`status` is one of `queued`, `running`, `succeeded` or `failed`. While a job runs, `step` is one of `fetching_video`, `researching`, `planning` or `writing`. An invalid URL is rejected with `422` before a job is created.

## Testing and code quality

Both projects use Ruff for linting and formatting, mypy for type checking (with the Pydantic plugin), and pytest:

```bash
cd backend      # or: cd frontend
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```

The tests never call a real LLM, YouTube or a paid API: models, the graph, HTTP services and the transcript library are replaced with fakes. They cover URL parsing, error mapping and retries, transcript selection and the Supadata fallback, LLM fallbacks, deadlines and rate-limit handling, the pipeline end to end, the job API, and settings validation.

The PostgreSQL job store tests run against a real database and are skipped unless `TEST_DATABASE_URL` is set. They drop and recreate the `jobs` table, so point them at a disposable database, for example a local container:

```bash
docker run -d --name yt2blog-test-db -e POSTGRES_PASSWORD=test -p 55432:5432 postgres:17
TEST_DATABASE_URL=postgresql://postgres:test@localhost:55432/postgres uv run pytest tests/test_postgres_store.py
docker rm -f yt2blog-test-db
```

## Deployment

The live demo runs on free tiers:

- **Backend and frontend:** two Docker web services on [Render](https://render.com), built from `backend/` and `frontend/`. Secrets are set in Render's environment settings, never in the repository. The frontend's `BACKEND_URL` points to the backend's public URL.
- **Database:** [Neon](https://neon.tech) serverless PostgreSQL in the same region as the services.

Notes for similar setups:

- **Use the direct database connection string,** not the pooled one. The backend keeps its own small connection pool and holds no connections while idle, which lets Neon scale to zero between requests.
- **Run a single backend process.** The job runner executes jobs inside the API process. On startup, jobs left queued or running by a previous process are marked as failed with a clear message instead of staying "running" forever.
- **Set `SUPADATA_API_KEY` on cloud hosts.** YouTube blocks transcript requests from most cloud IP ranges. The backend always tries YouTube directly first and calls Supadata only when blocked, asking for existing captions only (one credit per video).

## Design decisions

- **Asynchronous jobs instead of a long request.** A post takes minutes, longer than typical HTTP and proxy timeouts. Returning a job ID and polling keeps every request short and lets the user leave and come back.
- **Fallbacks at each external dependency.** A second LLM provider takes over when the primary fails or times out; Supadata takes over when YouTube blocks the transcript request. Each is optional and configured through the environment.
- **Hard deadlines on LLM calls.** Some provider clients apply timeouts per network phase, so a streaming response can run far past its limit. Each call runs under its own deadline, after which the fallback model is tried.
- **Rate limits are handled, not just retried.** When Gemini returns a short retry delay, the call waits that long and retries the same model. A long delay, such as a daily quota, goes straight to the fallback instead of blocking the job.
- **Structured output for the plan and the article,** validated against Pydantic schemas, with field descriptions written as instructions to the model.
- **User-safe errors.** Every expected failure becomes an application error with a message that can be shown to users; internal details go to the logs only.
- **Swappable job storage.** The job store is a small protocol with in-memory and PostgreSQL implementations, so storage can change without touching the API or the pipeline.

## Limitations

- **Free quotas.** Free LLM tiers allow only a few posts per day, and limits differ between models and accounts. When the primary model is rate-limited, the fallback model writes the post, and quality varies with the model.
- **Captions are required.** Videos without captions cannot be processed. On cloud hosts, transcripts depend on the Supadata fallback, whose free tier allows 100 requests per month.
- **Single instance.** Jobs run inside the API process, so the backend cannot be scaled horizontally without a separate job queue, and a job running during a restart is lost (it is marked as failed).
- **Cold starts.** Free Render services sleep after 15 minutes without traffic.
- **AI-generated text can be wrong.** Research reduces errors but does not remove them. Review every post before publishing it.

## Content and copyright

yt2blog is a personal, non-commercial project, and no copyright infringement is intended.

- **Ownership:** videos, transcripts, titles and channel names belong to their creators. yt2blog reads publicly available captions and metadata to produce a new article. It does not download, store or redistribute videos.
- **Attribution:** every generated post ends with a link to the original video and its channel.
- **Your responsibility:** a generated post is based on someone else's work. Before publishing one, make sure you have the right to do so, keep the credit to the original creator, and follow YouTube's Terms of Service and the copyright law that applies to you.
- **No affiliation:** yt2blog is not affiliated with, endorsed by or sponsored by YouTube, Google, or any creator whose video it processes. YouTube is a trademark of Google LLC.
- **Concerns:** if you are a creator and have a concern about how this project handles your content, open an issue in this repository.

The software is provided "as is", without warranty of any kind, as stated in the license.

## License

Copyright 2026 Tarun Behera.

Licensed under the [Apache License, Version 2.0](LICENSE). You may use, modify and distribute this software under its terms. Any redistribution of this software, or of a work derived from it, must keep the copyright notice and the attribution in the [NOTICE](NOTICE) file, and modified files must state that they were changed.

If you use this project or build on it, please credit it by linking to this repository: [github.com/Tarun304/yt2blog](https://github.com/Tarun304/yt2blog).
