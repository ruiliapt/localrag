# LocalRAG - 个人本地知识库系统设计

## 概述

一个本地优先的个人知识库系统，支持多种文件格式导入，提供关键词+语义混合搜索和 RAG 问答。先提供 CLI 交互，后续扩展 Web 界面。

## 技术栈

- **语言**：Python
- **CLI**：Typer
- **Web API**：FastAPI + Uvicorn
- **元数据存储**：SQLite（通过 SQLAlchemy）
- **向量存储**：ChromaDB
- **模型适配**：Provider 模式，支持 OpenAI、Ollama、通义千问、智谱、DeepSeek 等

## 架构

```
CLI / Web UI → FastAPI → 核心服务层 → SQLite + ChromaDB
```

核心模块：文件解析器、文档管理、Embedding 服务、搜索引擎、RAG 问答。

模型层通过 `EmbeddingProvider` 和 `LLMProvider` 抽象基类统一接口，内置 OpenAI、Ollama、OpenAI 兼容格式三种适配器。

## 数据模型

### documents 表
- id, title, file_path, file_type, tags(JSON), content, chunk_count, created_at, updated_at

### chunks 表
- id, document_id(FK), chunk_index, content, chromadb_id

## 文档处理流程

1. 导入：单文件、目录、URL
2. 解析：Markdown/TXT 直接读取，PDF 用 PyMuPDF，HTML 用 BeautifulSoup，代码按函数/类分块
3. 分块：500 tokens，overlap 50 tokens
4. 入库：元数据 → SQLite，向量 → ChromaDB

## CLI 命令

```
localrag add <file_or_dir>       # 添加文档/目录
localrag add --url <url>         # 抓取网页
localrag list [--tag <tag>]      # 列出文档
localrag delete <doc_id>         # 删除
localrag tag <doc_id> <tags>     # 标签
localrag search <query>          # 混合搜索
localrag ask <question>          # RAG 问答
localrag config [set <k> <v>]    # 配置
localrag serve                   # 启动 Web 服务
```

## REST API

```
POST   /api/documents          # 添加文档
GET    /api/documents          # 列表
DELETE /api/documents/{id}     # 删除
POST   /api/search             # 搜索
POST   /api/ask                # RAG 问答（SSE 流式）
GET    /api/config             # 获取配置
PUT    /api/config             # 更新配置
```

## 项目结构

```
localrag/
├── localrag/
│   ├── cli.py, api.py, config.py, models.py
│   ├── core/ (document, parser, chunker, search, rag)
│   ├── providers/ (base, openai, ollama, openai_compat)
│   └── storage/ (database, vectorstore)
├── config.yaml
├── pyproject.toml
├── tests/
└── data/
```

## 核心依赖

typer, fastapi, uvicorn, chromadb, sqlalchemy, pymupdf, beautifulsoup4, httpx, openai, tiktoken, pyyaml
