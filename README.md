# Beyond RAG: The Dual-Store Agentic System

**From task execution to knowledge- and experience-informed agents.**

## Where this started

RAG helps a language model answer more accurately by giving it verified knowledge.

I asked myself: **What if an agent had that knowledge before starting a task?** So I gave my agents a store of verified knowledge.

Then I asked: **What if an agent could also learn from its previous runs?** So each agent got its own experience bank.

**Two questions. Two stores.**
- **Verified knowledge** (ChromaDB): the organization's documents and knowledge.
- **Experience** (Hindsight/pgvector): what each agent has learned from earlier work, kept in its own bank.

Whenever an agent starts a task, it searches both stores at the same time.


## Verified knowledge comes first

Facts come from verified sources, in a fixed priority:  **Organizational knowledge**  →  **Live knowledge** → **Pretrained knowledge**

<img src="docs/RAG.svg" alt="Knowledge priority cascade" style="max-width:100%;height:auto;"><br>
The agent plans its retrieval as sub-queries, checks whether the evidence supports its work, and keeps source-file and chunk metadata so every result can be inspected. *[Execution flowchart →](docs/RAG_diagram_detailed.png)*  
My assistant, built on my verified store, answering strictly from architecture knowledge: *[Assistant in action →](docs/chatbot.png)*

**It started as a RAG pipeline that answers questions. It now equips agents with knowledge for their tasks.**
## From Static Retrieval to Continuous Knowledge & Experience

Agents don't just recall. They carry what they've learned forward. Each agent keeps its own experience bank (Hindsight/pgvector).

- **Parallel retrieval:** searches the verified knowledge store and its experience bank simultaneously at the start of every task.<br>
- **Retain & reflect:** persists validated learnings back into the agent's experience bank so the next run builds on the last. Experience guides how the agent works.

<p align="center">
 <img src="docs/Dynamic_Knowledge_Flow.svg" alt="Dynamic Knowledge Flow diagram" style="max-width:100%;height:auto;"><br>
  <sub><b>Cross-store retrieval</b>: <code> <b>hybrid_search</b></code> runs Hindsight recall and ChromaDB similarity search in parallel.</sub>
</p>

**The objective is not simply to give agents more information. It is to equip them with relevant, evolving knowledge & experience that improves how they reason, decide, and act.** &nbsp;&nbsp;&nbsp;&nbsp; _*[**Architecture guide →**](https://xiaoyanpan.com/Dual_Store_Agentic_System_Comprehensive_Guide.html)*_





## A difference I've seen

**Before:** The agent had no access to relevant experience from previous runs, risking repeated mistakes and lost context.<br>**After:** The agent retrieves verified knowledge and relevant experience from previous runs, allowing both to inform its next execution.

## From my local environment to an enterprise one

Everything above runs locally, on open tools, with my own agents. What it takes to move from a local setup to an enterprise environment:
- **Permissions at retrieval.** Each agent sees only the documents that the person it works for is allowed to see.
- **Connected systems.** Ticketing, CRM, and transactional databases through function calling, under the same permissions.
- **Reviewed memory.** A check on what agents retain, so experience doesn't turn into unchecked memory.
- **Approval on high-risk actions.** A person signs off before an agent changes records.
- **Audit and drift monitoring.** Logs of tool calls and memory writes, watched for drift the way my `Data-to-Intelligence Engine` monitors its pipeline.


## Part of a larger body of work

- [Agentic Data-to-Intelligence Engine](https://github.com/panxiaoyan225-sudo/AI-DataSuite): agent-driven workflow that turns source data into decision-ready intelligence, with drift checks and human review.
- [Reliable Human–AI Operating System](https://xiaoyanpan.com/Reliable_Human_AI_Operating_System_Arch.html): how responsibilities, knowledge boundaries, testing and human authority govern AI execution.

> *Knowledge provides the foundation. Experience guides how the agent works. Humans govern what to trust.*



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
The experience store (Hindsight) and hybrid_search run in my agent system. They are not part of the demonstration script.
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
