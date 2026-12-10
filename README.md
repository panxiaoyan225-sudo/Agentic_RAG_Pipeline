# Agentic RAG

*From organizational knowledge to evidence-grounded agent execution.*

A local, end-to-end agentic RAG pipeline. It plans retrieval, prioritizes knowledge sources, generates answers with a local model, and checks whether the available evidence supports its response.

> How can autonomous agents use organizational knowledge while staying within defined evidence and access boundaries?



**The agent decides how to retrieve. It does not decide which sources it may use.**

[**Governed Knowledge Architecture**](https://xiaoyanpan.com/#enterprise-ai-deployment) · [**Why external search requires approval**](https://xiaoyanpan.com/Web_Search_Only_With_Approval.html)

## Knowledge priority: trusted context first

The agent follows a knowledge priority cascade:

<img src="docs/RAG.svg" alt="Agentic RAG architecture and governance diagram" style="max-width:100%;height:auto;">

1. **Internal organizational context** — the organization's own documents and knowledge, indexed in ChromaDB.
2. **Live external knowledge** — current information retrieved from external sources, only with approval.
3. **Pretrained model knowledge** — general knowledge used as a fallback, not as a verified source for current organizational facts.

When available evidence cannot support a conclusion, the agent should stop and ask rather than invent an answer.

## What the agent does

- **Plans retrieval.** Breaks a question into sub-queries rather than relying on a single retrieval pass.
- **Prioritizes knowledge.** Uses internal context first, approved external sources second, and pretrained knowledge last.
- **Works locally.** Uses ChromaDB for vector retrieval and Ollama for local language-model inference.
- **Checks evidence.** Performs a lightweight support check and flags answers that may need refinement.
- **Traces sources.** Retains source-file and chunk metadata so retrieved information can be inspected.

## Grounding autonomous agents in dynamic knowledge

RAG does not have to stop at answering questions. It can provide autonomous agents with relevant, evolving knowledge at execution time — allowing them to work with context beyond their original training.

The broader architecture extends the current retrieval foundation toward two complementary capabilities:

- **Retrieve context:** bring relevant, current organizational knowledge into the agent's task.
- **Retain experience:** selectively preserve validated, reusable knowledge from previous work.

### Dynamic Knowledge Flow

```mermaid
flowchart LR
    A["User Task"] --> B["LLM Core"]

    subgraph K["Knowledge Layer"]
        C["Retrieve Context<br/>Relevant, current knowledge"]
        D["Retain Experience<br/>Validated, reusable memory"]
    end

    subgraph S["Knowledge & Memory Stores"]
        E["Vector Search"]
        F["Metadata & Sources"]
    end

    B <--> C
    B --> D
    C <--> E
    D --> E
    E <--> F
    C --> G["Grounded Agent Response"]
    B --> G
```

**The objective is not simply to give agents more information. It is to give them relevant knowledge, at the right time, with evidence they can use.**

<details>
<summary><b>The local demonstration</b></summary>

`RAG_pipeline_demo.py` runs the end-to-end workflow:

1. **Ingest** supported documents from the configured reports directory.
2. **Chunk** documents into overlapping text segments.
3. **Embed and store** the segments in a persistent ChromaDB collection.
4. **Plan and retrieve** relevant passages for a question.
5. **Assemble context** and generate a response with a local Ollama model.
6. **Evaluate support** and flag responses that may need refinement.

Default inference model: `llama3.1:latest`.
The pipeline separates indexing from retrieval and uses incremental ingestion.
</details>

  
<details>
<summary><b>Current scope and limitations</b></summary>
- The support check is a lightweight lexical-overlap heuristic, not a calibrated confidence score or a guarantee of factual correctness.
- Existing chunk IDs are based on filename and chunk index. Editing a document without changing those IDs can leave stale vectors until the collection is explicitly refreshed or re-indexed.
- CSV files are not currently included in the ingestion allowlist.
- Fine-tuning is not implemented. This repository focuses on retrieval-augmented generation.
</details>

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

> Technology enables retrieval.  
> Organization provides context.  
> Human determines how that knowledge should be used. 
