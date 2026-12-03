# Eldoria Story & Lore RAG API

An offline-capable **Retrieval-Augmented Generation (RAG)** microservice and interactive chat assistant built for game lore and worldbuilding. It combines **DPR dense retrieval**, **FAISS cosine similarity**, **Cross-Encoder reranking**, and **few-shot grounded generation** on top of a compact local LLM (`SmolLM2-1.7B-Instruct`) to answer in-character lore questions with **zero hallucinations**.

## Architecture & 3-Stage Hallucination Guardrails

Small local language models frequently hallucinate plausible-sounding names or facts when given partial context. This pipeline enforces three deterministic and neural checks before returning an answer:

1. **Heading-Aware Chunking & Normalized FAISS (`src/indexer.py`)**
   - Pairs numbered lore headings with their body paragraphs so no orphan headers enter the index.
   - Encodes passages with `facebook/dpr-ctx_encoder-single-nq-base` and applies L2 normalization (`faiss.normalize_L2`) to `IndexFlatIP` so search scores map cleanly to `[0.0, 1.0]` Cosine Similarity (cutoff: `>= 0.60`).
2. **Cross-Encoder Reranking (`src/engine.py`)**
   - Scores `(question, passage)` pairs jointly using `cross-encoder/ms-marco-MiniLM-L-6-v2` (cutoff: `>= -3.0`) to reject keyword traps (e.g., *"What is the currency on Mars?"*).
3. **Few-Shot Grounded Generation (`SmolLM2-1.7B-Instruct`)**
   - Uses negative few-shot examples in the system prompt to enforce strict adherence to retrieved text, returning a customizable in-character fallback phrase whenever a query is unsupported.

## Evaluation Benchmarks

Tested against 8 queries, partial-context traps, and off-topic prompts (`python -m pytest -v`):

| Query | Expected | Cosine Score | Reranker Score | Result |
| :--- | :---: | :---: | :---: | :---: |
| *"What are the races?"* | Grounded | `0.6684` | `-2.5105` | **PASS** |
| *"What are the currencies in the realm?"* | Grounded | `0.7163` | `+4.0021` | **PASS** |
| *"What is the Law of Resonance?"* | Grounded | `0.6310` | `+7.6995` | **PASS** |
| *"What does the Iron Vanguard do?"* | Grounded | `0.6470` | `+8.1342` | **PASS** |
| *"What is the biggest foe of the Ironhide Orcs?"* | Grounded | `0.6528` | `+1.2243` | **PASS** |
| *"What is the currency in the Eldoria?"* | Grounded | `0.6246` | `-2.7632` | **PASS** |
| *"What is the currency on Mars?"* | Blocked | `0.5689` | `-5.4714` | **PASS** |
| *"How do I bake a chocolate cake?"* | Blocked | `0.5007` | `-11.2499` | **PASS** |

## Project Structure

```text
eldoria-lore-rag/
├── data/
│   └── fantasygame.txt         # 45-section structured game lore bible
├── src/
│   ├── __init__.py             # Package marker
│   ├── config.py               # Immutable dataclass configuration & thresholds
│   ├── indexer.py              # Document chunker & FAISS IndexFlatIP builder
│   └── engine.py               # 3-stage guardrail RAG inference engine
├── tests/
│   └── test_guardrails.py      # Automated pytest guardrail suite (8/8 passing)
├── api.py                      # FastAPI REST endpoints (/ask, /health)
├── ui.py                       # Multi-persona Gradio interactive chat UI
├── pytest.ini                  # Pytest root path configuration
├── requirements.txt            # Reproducible Python dependencies
├── .gitignore                  # Excludes local model weights, cache, and venv
└── README.md                   # Project documentation & benchmarks
```

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Server
```bash
uvicorn api:app --reload
```
Open **`http://127.0.0`** for interactive Swagger documentation, or query via `curl`:
```bash
curl -X POST "http://127.0.0" \
     -H "Content-Type: application/json" \
     -d '{"question": "What are the races?"}'
```

### 3. Launch the Interactive Gradio UI (Optional)
Chat with multiple lore personas (*Eldoria Recordkeeper*, *Grumpy Dwarven Blacksmith*, *Arcane Conclave Scholar*) in your browser:
```bash
python ui.py
```

### 4. Run Automated Guardrail Tests
```bash
python -m pytest -v
```

