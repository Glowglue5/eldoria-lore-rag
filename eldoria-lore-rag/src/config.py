from dataclasses import dataclass

@dataclass(frozen=True)
class LoreGuardrailConfig:
    dpr_context_id: str = "facebook/dpr-ctx_encoder-single-nq-base"
    dpr_question_id: str = "facebook/dpr-question_encoder-single-nq-base"
    reranker_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_id: str = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    lore_file_path: str = "data/fantasygame.txt"
    cosine_threshold: float = 0.60      # Stage 1: Normalized Cosine Similarity cutoff
    reranker_threshold: float = -3.0    # Stage 2: Cross-Encoder relevance cutoff
    retrieval_k: int = 5                # Candidates retrieved by FAISS
    top_k_final: int = 2                # Max verified chunks sent to LLM
    max_new_tokens: int = 85            # Max tokens for concise in-character reply
    persona: str = "a meticulous recordkeeper who speaks with scholarly precision and conciseness"
    fallback_phrase: str = "My ledgers and records contain no entry on that matter."

CONFIG = LoreGuardrailConfig()
