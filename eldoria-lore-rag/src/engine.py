import faiss
import torch
from sentence_transformers import CrossEncoder
from transformers import (
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizer,
    AutoTokenizer,
    AutoModelForCausalLM,
)
from src.config import CONFIG
from src.indexer import load_and_chunk_lore, build_faiss_index

class LoreRAGEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.paragraphs = load_and_chunk_lore(CONFIG.lore_file_path)
        self.index = build_faiss_index(self.paragraphs, self.device)

        self.q_tokenizer, self.q_encoder = self._load_question_encoder()
        self.reranker = self._load_reranker()
        self.llm_tokenizer, self.llm = self._load_llm()

    def _load_question_encoder(self):
        try:
            tok = DPRQuestionEncoderTokenizer.from_pretrained(CONFIG.dpr_question_id, local_files_only=True)
            enc = DPRQuestionEncoder.from_pretrained(CONFIG.dpr_question_id, local_files_only=True).to(self.device)
        except OSError:
            tok = DPRQuestionEncoderTokenizer.from_pretrained(CONFIG.dpr_question_id)
            enc = DPRQuestionEncoder.from_pretrained(CONFIG.dpr_question_id).to(self.device)
        enc.eval()
        return tok, enc

    def _load_reranker(self):
        try:
            return CrossEncoder(CONFIG.reranker_id, device=self.device, local_files_only=True)
        except OSError:
            return CrossEncoder(CONFIG.reranker_id, device=self.device)

    def _load_llm(self):
        try:
            tok = AutoTokenizer.from_pretrained(CONFIG.llm_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                CONFIG.llm_id, local_files_only=True, torch_dtype=self.dtype
            ).to(self.device)
        except OSError:
            tok = AutoTokenizer.from_pretrained(CONFIG.llm_id)
            model = AutoModelForCausalLM.from_pretrained(
                CONFIG.llm_id, torch_dtype=self.dtype
            ).to(self.device)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model.generation_config.pad_token_id = tok.pad_token_id
        model.eval()
        return tok, model

    def ask(
        self,
        question: str,
        persona: str = CONFIG.persona,
        fallback_phrase: str = CONFIG.fallback_phrase,
    ) -> dict:
        # Stage 1: Normalized Cosine Similarity Cutoff
        q_inputs = self.q_tokenizer(question, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            q_vec = self.q_encoder(**q_inputs).pooler_output.cpu().numpy().astype("float32")
        faiss.normalize_L2(q_vec)

        scores, indices = self.index.search(q_vec, k=CONFIG.retrieval_k)
        candidates = [
            self.paragraphs[idx]
            for score, idx in zip(scores[0], indices[0])
            if idx != -1 and score >= CONFIG.cosine_threshold
        ]
        if not candidates:
            return {"answer": fallback_phrase, "grounded": False, "blocked_by": "stage1_cosine"}

        # Stage 2: Cross-Encoder Reranking
        rerank_scores = self.reranker.predict([(question, ctx) for ctx in candidates])
        ranked = sorted(zip(rerank_scores, candidates), key=lambda x: x[0], reverse=True)
        verified_chunks = [ctx for score, ctx in ranked if score >= CONFIG.reranker_threshold][:CONFIG.top_k_final]

        if not verified_chunks:
            return {"answer": fallback_phrase, "grounded": False, "blocked_by": "stage2_reranker"}

        # Stage 3: Few-Shot Grounded Generation
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are {persona}. Stay strictly in character and never mention being an AI. "
                    "Answer ONLY using facts written word-for-word in the Context. "
                    "If the Context does not contain the answer to the Question, reply with ONLY: UNSUPPORTED\n\n"
                    "Example 1:\n"
                    "Context: 1. Inhabitants: The world of Eldoria is populated by Humans and High Elves.\n"
                    "Question: What is the currency in Eldoria?\n"
                    "Assistant: UNSUPPORTED\n\n"
                    "Example 2:\n"
                    "Context: 4. Currency: Trade relies on Bronze Bits, Silver Crowns, and Gold Sovereigns.\n"
                    "Question: What is the currency in Eldoria?\n"
                    "Assistant: Trade across Eldoria relies on Bronze Bits, Silver Crowns, and Gold Sovereigns."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{' '.join(verified_chunks)}\n\nQuestion: {question}",
            },
        ]

        prompt = self.llm_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.llm_tokenizer(prompt, return_tensors="pt", max_length=2048, truncation=True).to(self.device)
        prompt_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            outputs = self.llm.generate(
                **inputs,
                max_new_tokens=CONFIG.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=self.llm_tokenizer.pad_token_id,
            )

        reply = self.llm_tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
        if not reply or reply.upper().startswith("UNSUPPORTED"):
            return {"answer": fallback_phrase, "grounded": False, "blocked_by": "stage3_llm_grounding"}

        return {"answer": reply, "grounded": True, "blocked_by": None}
