import re
import faiss
import torch
from transformers import DPRContextEncoder, DPRContextEncoderTokenizer
from src.config import CONFIG

def load_and_chunk_lore(filepath: str = CONFIG.lore_file_path) -> list[str]:
    with open(filepath, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file.read().split("\n") if line.strip()]

    chunks = []
    current_heading = ""
    for line in lines:
        if re.match(r"^\d+\.\s+", line) and len(line) < 80:
            current_heading = line
        else:
            combined = f"{current_heading}: {line}" if current_heading else line
            chunks.append(combined)
    return chunks

def build_faiss_index(paragraphs: list[str], device: str) -> faiss.IndexFlatIP:
    try:
        tokenizer = DPRContextEncoderTokenizer.from_pretrained(CONFIG.dpr_context_id, local_files_only=True)
        encoder = DPRContextEncoder.from_pretrained(CONFIG.dpr_context_id, local_files_only=True).to(device)
    except OSError:
        tokenizer = DPRContextEncoderTokenizer.from_pretrained(CONFIG.dpr_context_id)
        encoder = DPRContextEncoder.from_pretrained(CONFIG.dpr_context_id).to(device)

    encoder.eval()
    embeddings = []
    with torch.inference_mode():
        for text in paragraphs:
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            outputs = encoder(**inputs)
            embeddings.append(outputs.pooler_output.cpu())

    matrix = torch.cat(embeddings).numpy().astype("float32")
    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index