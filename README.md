# LocalRAG

Personal local knowledge base with hybrid search and RAG Q&A.

Import documents (Markdown, TXT, PDF, HTML, code files, URLs), search by meaning or keywords, and ask questions answered by AI using your own knowledge base.

## Features

- **Multi-format import** — Markdown, TXT, PDF, HTML, code files, and web pages
- **Hybrid search** — Semantic (vector) + keyword matching with score boosting
- **RAG Q&A** — AI-generated answers grounded in your documents, with streaming output
- **Pluggable models** — OpenAI, Ollama (local), or any OpenAI-compatible API (DeepSeek, Qwen, GLM, vLLM, LM Studio, etc.)
- **CLI + REST API** — Command-line interface and FastAPI web server
- **Lightweight storage** — SQLite for metadata, ChromaDB for vectors, single directory backup

## Quick Start

```bash
# Clone and install
git clone https://github.com/ruiliapt/localrag.git
cd localrag
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Configure (edit config.yaml or use env vars / CLI)
export LOCALRAG_LLM_API_KEY="your-api-key"
export LOCALRAG_EMBEDDING_API_KEY="your-api-key"

# Or use Ollama for fully local/offline usage
localrag config set llm.provider ollama
localrag config set llm.model llama3
localrag config set embedding.provider ollama
localrag config set embedding.model nomic-embed-text
```

## Usage

### Add documents

```bash
localrag add ./my-notes/              # Add a directory
localrag add paper.pdf -t research    # Add a file with tags
localrag add --url "https://..."      # Add a web page
```

### Search

```bash
localrag search "distributed systems"
localrag search "Python async" -k 10  # Top 10 results
```

### Ask questions (RAG)

```bash
localrag ask "How does the authentication flow work?"
localrag ask "Summarize the key points about caching" -k 3
```

### Manage documents

```bash
localrag list                   # List all documents
localrag list -t research       # Filter by tag
localrag tag 1 "important,ml"   # Add tags to document #1
localrag delete 3               # Delete document #3
```

### Configuration

```bash
localrag config                           # View current config
localrag config set llm.model gpt-4o      # Change LLM model
localrag config set chunking.chunk_size 1000
```

### Web API

```bash
localrag serve                  # Start on http://0.0.0.0:8000
localrag serve --port 3000      # Custom port
```

API endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/documents` | List documents |
| POST | `/api/documents` | Upload file or URL |
| DELETE | `/api/documents/{id}` | Delete document |
| POST | `/api/search` | Search `{ "query": "...", "top_k": 5 }` |
| POST | `/api/ask` | RAG Q&A with streaming `{ "question": "..." }` |
| GET | `/api/config` | View config |
| PUT | `/api/config` | Update config `{ "key": "...", "value": "..." }` |

## Model Providers

| Provider | Config value | Notes |
|----------|-------------|-------|
| OpenAI | `openai` | Default. Requires `api_key` |
| Ollama | `ollama` | Local models. No API key needed |
| OpenAI-compatible | `openai_compat` | DeepSeek, Qwen, GLM, vLLM, LM Studio — set `base_url` and `api_key` |

Example using DeepSeek:

```bash
localrag config set llm.provider openai_compat
localrag config set llm.model deepseek-chat
localrag config set llm.base_url "https://api.deepseek.com/v1"
localrag config set llm.api_key "your-key"
```

## Configuration

Settings can be set via:

1. `config.yaml` (project root)
2. Environment variables: `LOCALRAG_<SECTION>_<KEY>` (e.g. `LOCALRAG_LLM_API_KEY`)
3. CLI: `localrag config set <key> <value>`

```yaml
storage:
  data_dir: "./data"

embedding:
  provider: "openai"
  model: "text-embedding-3-small"

llm:
  provider: "openai"
  model: "gpt-4o-mini"

chunking:
  chunk_size: 500   # tokens per chunk
  overlap: 50       # overlap between chunks

search:
  top_k: 5          # default number of results
```

## Development

```bash
# Run tests
pytest tests/ -v

# Run a single test
pytest tests/test_config.py -v
```

## License

MIT
