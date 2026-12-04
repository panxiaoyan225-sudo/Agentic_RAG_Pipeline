# Agentic RAG

*From organizational knowledge to evidence-grounded answers.*

A local, end-to-end agentic RAG pipeline. It plans its retrieval, ranks its knowledge sources, answers with a local model, and checks whether the evidence supports the answer.

> How can an AI agent use organizational knowledge while staying within defined evidence and access boundaries?

<img src="docs/RAG_diagram.png" alt="Agentic RAG architecture and governance diagram" style="max-width:100%;height:auto;">

**The agent decides how to retrieve. It does not decide which sources it may use.**

[**Governed Knowledge Architecture**](https://xiaoyanpan.com/#enterprise-ai-deployment) · [**Why external search requires approval**](https://xiaoyanpan.com/Web_Search_Only_With_Approval.html)

<!-- Add one real example here: a question, the answer, and its support status (a screenshot or a few lines). -->

## Three kinds of knowledge, ranked by trust

```mermaid
flowchart LR
    Q["User question"] --> I["1. Internal organizational context"]
    I --> E["2. Live external knowledge<br/>(only with approval)"]
    I --> P["Context-enriched prompt"]
    E --> P
    P --> L["Local LLM (Ollama)<br/>3. Own knowledge: last resort"]
    L --> V["Evidence-grounding check"]
    V --> A["Answer and support status"]
```

1. **Internal organizational context** comes first. The embeddings live in ChromaDB.
2. **Live external knowledge** comes second, and only with approval.
3. **The model's own knowledge** comes last. It can support general reasoning, but it is not a verified source for current organizational facts.

## What it does

- **Plans retrieval.** It works through sub-queries instead of relying on one retrieval pass.
- **Ranks sources.** Internal context first, external knowledge with approval, model knowledge as a fallback.
- **Runs locally.** ChromaDB for retrieval, a local Ollama endpoint for generation.
- **Checks the evidence.** It compares the retrieved passages with the answer, flags weak support, and notes when the query may need refining.
- **Traces sources.** Every passage keeps its source file and chunk metadata, so you can inspect where an answer came from.

## What the support check does, and doesn't

`SimpleRAGAgent.self_correct()` compares the lexical overlap between the generated answer and the retrieved passages. It records flags such as `supported` and `needs_rephrase`.

It is a **heuristic text-overlap check**. It is not a calibrated probability, not a factuality guarantee, and not proof that a statement is correct. Low overlap can mean the retrieved context doesn't support the answer, or that the query needs refining.

## The demonstration

`RAG_pipeline_demo.py` runs the whole local workflow:

1. **Ingest** supported documents from the configured reports directory.
2. **Chunk** them into overlapping text windows.
3. **Embed and store** the chunks in a persistent ChromaDB collection.
4. **Retrieve** relevant passages for a question.
5. **Generate and evaluate** an answer with a local Ollama model and the text-overlap support check.

Default inference model: `llama3.1:latest`

## Known limitations

- This repository is a demonstration implementation. The real deployed pipeline separates the indexing and retrieval stages and uses incremental ingestion.
- Chunk IDs come from the filename and chunk index, and `collection.add` does not replace an existing vector. If a file is edited but produces the same chunk IDs, stale chunks remain until the collection is explicitly re-indexed or refreshed.
- The support check is lexical overlap only (see above).
- Fine-tuning is a complementary option and is not implemented here. This repository implements RAG.

<details>
<summary><b>Implementation details</b></summary>

| Area | Current implementation |
|---|---|
| Document formats | HTML, PDF, DOCX, TXT, Markdown (CSV is not in the ingestion allowlist) |
| Embeddings | Sentence Transformers, default `all-MiniLM-L6-v2` |
| Vector store | Persistent ChromaDB |
| Local inference | Ollama, default `llama3.1:latest` |
| Retrieval | Similarity search with configurable top-k |
| Configuration | `.env` settings for paths and runtime parameters |

</details>

<details>
<summary><b>Configuration</b></summary>

Create a local `.env` file beside the pipeline script. The file is excluded from version control.

| Variable | Purpose |
|---|---|
| `RAG_REPORTS_DIR` | Root directory containing source documents |
| `RAG_INDEX_DIR` | Persistent ChromaDB directory |
| `RAG_CHUNKS_DIR` | Chunk-output directory |
| `RAG_EMBEDDING_MODEL` | Embedding model; defaults to `all-MiniLM-L6-v2` |
| `RAG_COLLECTION_NAME` | ChromaDB collection name |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | Chunking configuration |
| `RAG_TOP_K` | Number of retrieved passages |
| `OLLAMA_MODEL` | Primary local inference model |
| `OLLAMA_FALLBACK_MODEL` | Fallback local model |
| `OLLAMA_URL` | Ollama endpoint; defaults to `http://localhost:11434` |

</details>

<details>
<summary><b>Retrieval strategy and model adaptation</b></summary>

| Approach | What changes | Appropriate use |
|---|---|---|
| Retrieval-augmented generation | Evidence supplied in the prompt | Bringing document-specific and changing information into a response |
| Fine-tuning | Model weights and learned behaviour | Adapting style, terminology, or task behaviour |

</details>

## Part of a larger body of work

This repository is about **how an AI system retrieves and evaluates knowledge**. The same principles run through the rest of the work:

- [Agentic Data-to-Intelligence Engine](https://github.com/panxiaoyan225-sudo/AI-DataSuite): an agent-driven workflow that turns source data into decision-ready reports, with drift checks and human review.
- [Reliable Human–AI Operating System](https://xiaoyanpan.com/Reliable_Human_AI_Operating_System_Arch.html): how responsibilities, knowledge boundaries, testing and human authority govern AI execution.

**Technology enables retrieval.**  
**Organizational context establishes relevance.**  
**Evidence constrains the answer.**  
**Humans remain responsible for how knowledge is used.**