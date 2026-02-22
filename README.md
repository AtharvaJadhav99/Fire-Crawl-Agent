# Advanced Agent

CLI research agent for finding and comparing developer tools.  
It uses Firecrawl for web search/scraping and a Groq-hosted model (via LangChain/LangGraph) to:

- extract relevant alternatives from articles
- research each tool's official site
- analyze developer-facing details (pricing, API support, language support, integrations)
- generate a short recommendation

## What It Does

Given a query like `best alternatives to firebase`, the agent:

1. Searches comparison-style content on the web.
2. Extracts concrete tool names (not generic terms).
3. Finds likely official websites for each tool.
4. Scrapes and analyzes each tool page.
5. Prints structured results + a concise recommendation.

## Tech Stack

- Python `>=3.13`
- [Firecrawl](https://www.firecrawl.dev/) (`firecrawl-py`)
- [LangChain](https://python.langchain.com/)
- [LangGraph](https://www.langchain.com/langgraph)
- [Groq](https://groq.com/) via `langchain-groq`
- `pydantic`, `python-dotenv`

## Project Structure

```text
advanced-agent/
├── main.py               # CLI entrypoint
├── src/
│   ├── workflow.py       # LangGraph workflow (extract -> research -> analyze)
│   ├── firecrawl.py      # Firecrawl search/scrape wrapper
│   ├── prompts.py        # Prompt templates
│   └── models.py         # Pydantic models/state
├── pyproject.toml
└── README.md
```

## Prerequisites

1. Python 3.13+
2. A Firecrawl API key
3. A Groq API key

## Setup

### 1. Install dependencies

Using `uv` (recommended):

```bash
uv sync
```

Or with `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
FIRECRAWL_API_KEY=your_firecrawl_key
GROQ_API_KEY=your_groq_key
```

Notes:
- `FIRECRAWL_API_KEY` is required by `src/firecrawl.py`.
- `GROQ_API_KEY` is required by `ChatGroq` in `src/workflow.py`.
- `.env` is gitignored and should never be committed.

## Run

```bash
uv run python main.py
```

You can then enter queries interactively, for example:

- `best alternatives to firebase`
- `top 5 open source backend as a service tools`
- `best ai code assistant alternatives`

Type `exit` or `quit` to stop.

## Output Fields

For each discovered tool, the CLI prints:

- name
- website
- pricing model
- open-source status
- tech stack hints
- language support
- API availability
- integration capabilities
- short description

Then it prints a short recommendation across analyzed tools.

## How the Workflow Is Built

`src/workflow.py` builds a 3-step LangGraph pipeline:

1. `extract_tools`
2. `research`
3. `analyze`

State is tracked with `ResearchState` (`src/models.py`).

## Troubleshooting

- `Missing FIRECRAWL_API_KEY environment variable`  
  Add `FIRECRAWL_API_KEY` to `.env`.

- Groq auth/model errors  
  Verify `GROQ_API_KEY` and that your account can access `openai/gpt-oss-120b`.

- Empty/low-confidence results  
  Try a more specific query (for example: include domain/category and desired count).

## Security Notes

- Keep API keys only in `.env`.
- Rotate keys immediately if they are exposed.
- Do not paste secrets into commits, issues, or logs.

## Roadmap Ideas

- Add automated tests for workflow steps and parsing logic.
- Add non-interactive CLI mode (`--query`).
- Add result export (`json`/`csv`).
- Add retry/backoff and richer source citation in output.
