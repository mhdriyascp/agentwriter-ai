# AgentWriter AI

AgentWriter turns a topic into a downloadable Markdown article. Its FastAPI workspace shows the research decision, sources, article outline and completed sections as a LangGraph workflow runs. The final preview includes technical illustrations when the image planner requests them.

## Run locally

Use the repository root as the working directory so the workflow and web server resolve the same image directory. The project pins Python 3.12.12 and uses uv.

```sh
uv sync --locked
cp -n sample.env .env
```

Start Ollama, run `ollama pull qwen3:1.7b`, and configure `.env` before starting the app.

| Setting | Used by |
| --- | --- |
| `OLLAMA_MODEL`, `OLLAMA_BASE_URL` | The web workflow and all four notebooks use `qwen3:1.7b` by default. The default Ollama server is `http://localhost:11434`. |
| `GOOGLE_API_KEY` | Used for requested illustrations with `gemini-2.5-flash-image`. |
| `TAVILY_API_KEY` | Search on the hybrid and open-book routes. |
| `DATABASE_URL` | PostgreSQL checkpoint storage. The backend opens a connection and sets up its tables during import. Supply the SSL mode required by your database explicitly. The helper appends `sslmode=disable` when omitted. |
| `POSTGRES_PASSWORD`, `PGADMIN_PASSWORD`, `PGWEB_DATABASE_URL` | Local Compose services. Replace the sample passwords and match the database password in both connection URLs. The host app connects to `127.0.0.1`, while pgweb connects to the Compose service `postgres`. |

For a new local database, create the external volume expected by Compose and start PostgreSQL. If you reuse an initialized volume, use its existing database name and credentials. An existing PostgreSQL service can also be used by setting `DATABASE_URL` directly and skipping the Docker commands.

```sh
docker volume create crm_postgres_data
docker compose up -d --wait postgres
uv run uvicorn app:app --reload
```

Open [the writing workspace](http://127.0.0.1:8000), enter a topic, and start the run. The activity panel shows the selected route, and the task list updates as each section finishes. Use the result tabs to inspect the rendered article or copy and download its Markdown. The preview loads Marked and DOMPurify from jsDelivr.

To use the optional database browsers, run `docker compose up -d pgadmin pgweb`. Their default localhost ports are 5050 and 8081 respectively.

## How an article is written

```mermaid
flowchart TD
    Topic[Topic] --> Router
    Router -->|closed_book| Planner
    Router -->|hybrid or open_book| Research[Tavily search and evidence extraction]
    Research --> Planner
    Planner --> Dispatch[Send one task per section]
    Dispatch --> Workers[Parallel section writers]
    Workers --> Merge[Sort by task ID and merge]
    Merge --> Visuals[Plan image placeholders]
    Visuals -->|Images requested| Images[Generate or reuse images]
    Visuals -->|No images requested| Save[Save Markdown]
    Images --> Save
    Save --> Download[Run-specific download]
```

The router considers whether the topic needs recent facts. For a research run, each query retrieves up to six search results. The research node extracts evidence and deduplicates it by URL. The planner receives up to 16 evidence items and produces a title, audience, tone and section assignments. Each worker receives the shared plan and uses its task’s goals, bullets, word target and citation requirements to draft one section.

LangGraph concatenates worker updates in the shared `sections` field. The reducer sorts them by task ID before merging. Its image planner is prompted to request up to three useful visuals. Existing image filenames are reused. If generating an individual image fails, the reducer embeds the caption, prompt and error in the article and continues.

## API and files

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Render the Jinja workspace. |
| `GET /api/health` | Report that the app loaded the workflow. This endpoint performs no live provider checks. |
| `POST /api/run` | Accept a JSON topic of 3–1000 characters, with at least three after trimming. Stream JSON payloads as server-sent events. |
| `GET /api/runs/{run_id}/download` | Return the completed Markdown attachment. A missing file returns 404. |

```sh
curl -N http://127.0.0.1:8000/api/run \
  -H 'Content-Type: application/json' \
  -d '{"topic":"How a database index speeds up a lookup"}'
```

Read the `type` field in each SSE data frame. A run starts with `run_started`. Progress includes `stage`, `routing`, optional `research_complete`, `plan`, `section_complete`, `substage` and `images_planned`. Success emits `final` with the article and download URL, followed by `done`. Execution failures emit `error` within the stream.

The run ID also identifies the PostgreSQL checkpoint thread. The backend writes `<article title>.md` in the working directory and images under `images/`. The web app saves a second copy at `outputs/<run_id>/blog.md`. Title-based files can be overwritten by later runs with the same title. To view a downloaded article with images offline, place its referenced images in an adjacent `images/` folder.

## Code map

| Path | What to look for |
| --- | --- |
| [backend.py](backend.py) | Pydantic schemas, shared graph state, prompts, node functions, reducer subgraph and PostgreSQL checkpoint setup. |
| [app.py](app.py) | Topic validation, HTTP routes, graph update normalization, SSE framing, per-task progress and download storage. |
| [llm.py](llm.py) | Model catalogue and client factory for Gemini, Groq, OpenRouter and Ollama. The web graph and notebooks use its shared Ollama text client. |
| [templates/index.html](templates/index.html) | Topic form, activity timeline, plan and result controls. |
| [static/js/app.js](static/js/app.js) | Streaming POST client, partial-frame buffering, task progress, Markdown rendering, copy/download controls and browser-side abort. |
| [static/css/style.css](static/css/style.css) | Theme tokens, workspace layout, progress states, rendered article styles and responsive breakpoints. |
| [workflow.excalidraw](workflow.excalidraw) | Editable workflow illustration. |
| [docker-compose.yml](docker-compose.yml) | Local PostgreSQL 16, pgAdmin and pgweb services, ports and volumes. |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [requirements.txt](requirements.txt) | Project dependencies, uv’s resolved environment and a separate requirements list. |
| [template.py](template.py) | Standalone utility for scaffolding a new Python project. Run `python3 template.py --help` for its options. |
| [tests/test_main.py](tests/test_main.py) | Legacy scaffold test. It imports `main` from `app.py`, which now exposes a FastAPI application and has no `main` function. The current test suite does not exercise the web workflow. |

## Notebook walkthroughs

Run the cells in order in a Jupyter client with a project Python kernel. The notebooks load the shared model factory and use PostgreSQL checkpoints. Select a fresh `thread_id` in the configuration cell for each independent experiment. Generated files are relative to the kernel’s working directory.

1. [Basic blog agent](notebooks/1_basic_blog_agent.ipynb) introduces the plan, parallel section writers and Markdown reducer.
2. [Updated prompts](notebooks/2_blog_agent_with_updated_prompt.ipynb) adds audience, tone, writing goals and more detailed section assignments.
3. [Research agent](notebooks/3.blog_agent_with_research.ipynb) adds conditional web research, evidence extraction and task-ID ordering.
4. [Image generation](notebooks/4_blog_agent_with_image_gen.ipynb) adds the reducer subgraph that plans and places visuals in the finished article.

## Version control

Local environment files, caches, generated images and per-run downloads are ignored. Since generated article filenames come directly from titles, Git also ignores new Markdown files immediately under the root and `notebooks/`, with exceptions for the README and standard project documents listed in `.gitignore`. Put additional hand-written guides under `docs/` or add a filename exception. Ignore rules apply only to untracked files.

Released under the [MIT License](LICENSE).
