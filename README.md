# Governed Knowledge Architecture — Beyond RAG
> *How do responsibilities, defined boundaries, and human authority turn knowledge into trusted action?*

**Know what the organization knows, and remember what has been learned.**

I built this agent system around two stores that sit behind every agent:
- **Verified knowledge** (ChromaDB): the organization's documents, refreshed daily through incremental ingestion.
- **Experience** (Hindsight/pgvector): what each agent has learned from earlier work, kept in its own bank.

Whenever an agent starts a task, it searches both stores at the same time.

It started as a RAG pipeline that answers questions. It now equips agents with knowledge for their tasks.

## Verified knowledge comes first

Facts come from verified sources, in a fixed priority:

<img src="docs/RAG.svg" alt="Knowledge priority cascade" style="max-width:100%;height:auto;">

1. **Internal organizational context** — the organization's own documents and knowledge, indexed in ChromaDB.
2. **Live external knowledge** — current information retrieved from external sources, only with approval.
3. **Pretrained model knowledge** — general knowledge used as a fallback, not as a verified source for current organizational facts.

The agent plans its retrieval as sub-queries, checks whether the evidence supports its work, and keeps source-file and chunk metadata so every result can be inspected. *[Execution flowchart →](docs/RAG_diagram_detailed.png)*

***When available evidence cannot support a conclusion, the agent should stop and ask rather than invent an answer.***

## From Static Retrieval to Continuous Knowledge & Experience

Agents don't just recall. They carry validated experience forward.

Each agent keeps its own experience bank (Hindsight/pgvector). At the start of every task it searches that bank and the verified store in parallel. When the task ends, it retains what it learned, so the next run builds on the last. Experience guides how the agent works. It doesn't override verified facts.

- **Parallel retrieval:** queries verified organizational docs and the agent's experience simultaneously at the start of every task.
- **Retain & reflect:** persists validated learnings back into the agent's memory bank so future runs build on prior work.
<p align="center">
 <img src="docs/Dynamic_Knowledge_Flow.svg" alt="Dynamic Knowledge Flow diagram" style="max-width:100%;height:auto;"><br>
  <sub><b>Cross-store retrieval</b>: <code>hybrid_search</code> runs Hindsight recall and ChromaDB similarity search in parallel.</sub>
</p>

***The objective is not simply to give agents more information. It is to equip them with relevant, evolving knowledge that improves how they reason, decide, and act.***


## Part of a larger body of work

- [Agentic Data-to-Intelligence Engine](https://github.com/panxiaoyan225-sudo/AI-DataSuite): an agent-driven workflow that turns source data into decision-ready reports, with drift checks and human review.
- [Reliable Human–AI Operating System](https://xiaoyanpan.com/Reliable_Human_AI_Operating_System_Arch.html): how responsibilities, knowledge boundaries, testing and human authority govern AI execution.


>***Technology retrieves knowledge. Humans govern what to trust.***


<details>
<summary><b>The local demonstration: the Q&A foundation</b></summary>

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
