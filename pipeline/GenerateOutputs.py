import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
import torch
import time
from gptModel import GPTModel
from constants import EOT, EOS_ID,tokenizer
from config import GPT_CONFIG_100M, GPT_CONFIG_OLD 
from textGeneration.textGeneration import gen_text_simple_cached, gen_text_beam, generate_text_nucleus_cached
from pipeline.RAG.hybrid_rerank_expand import RerankExpandPipeline

gpt_path = ["training/attemptGPT27/gpt_checkpoint_best.pt", GPT_CONFIG_OLD, "GPT 27M"]
gpt100m_path = ["training/attemptGPT100M/gpt_checkpoint_best.pt", GPT_CONFIG_100M,  "GPT 100M"]
model_paths = [gpt_path, gpt100m_path] 
MAX_NEW_TOKENS = 100


def build_rag_context(query: str, index_dir: str = "pipeline/RAG/index", candidate_k: int = 50, rerank_top_k: int = 3, neighbor_window: int = 0, max_chars: int = 800) -> str:
    pipe = RerankExpandPipeline(index_dir)
    hits = pipe.hybrid_candidates(query, top_k=candidate_k, bm25_k=candidate_k, dense_k=candidate_k, rrf_k=60)
    reranked = pipe.rerank(query, hits, top_k=rerank_top_k)
    expanded = pipe.expand_neighbors(reranked, window=neighbor_window)
    seen, ordered = set(), []
    for h in expanded:
        if h.chunk_id not in seen:
            ordered.append(h)
            seen.add(h.chunk_id)
    text = "\n\n".join(h.text for h in ordered)
    return text[:max_chars]


def generate_rag_text_multipass(model, tokenizer, start_context, chunks, ctx_len, max_new_tokens=20):
    partial_answers = []
    question_suffix = f"\nQ: {start_context} A:"
    question_tokens = tokenizer.encode(question_suffix, allowed_special={EOT})

    for chunk_text in chunks:
        max_chunk_tokens = ctx_len - max_new_tokens - len(question_tokens)
        chunk_encoded = tokenizer.encode(chunk_text, allowed_special={EOT})

        if len(chunk_encoded) > max_chunk_tokens:
            chunk_encoded = chunk_encoded[:max_chunk_tokens]  # keep the START, not the end

        encoded = chunk_encoded + question_tokens
        encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

        ids = gen_text_simple_cached(model=model, idx=encoded_tensor,
            max_new_tokens=max_new_tokens, temperature=0.3, top_k=1, eos_id=EOS_ID)

        decoded = tokenizer.decode(ids.squeeze(0).tolist())
        answer_only = decoded.split("A:")[-1].strip()
        partial_answers.append(answer_only)

    combined = " ".join(partial_answers)
    final_max_new = 60
    final_prompt_budget = ctx_len - final_max_new - len(question_tokens)
    combined_encoded = tokenizer.encode(combined, allowed_special={EOT})[:final_prompt_budget]
    final_encoded = combined_encoded + question_tokens
    final_tensor = torch.tensor(final_encoded, dtype=torch.long).unsqueeze(0)

    final_ids = gen_text_simple_cached(model=model, idx=final_tensor,
        max_new_tokens=final_max_new, temperature=0.3, top_k=1, eos_id=EOS_ID)

    return tokenizer.decode(final_ids.squeeze(0).tolist())

def build_rag_context_chunks(query, index_dir="pipeline/RAG/index", candidate_k=50, rerank_top_k=3, neighbor_window=0):
    pipe = RerankExpandPipeline(index_dir)
    hits = pipe.hybrid_candidates(query, top_k=candidate_k, bm25_k=candidate_k, dense_k=candidate_k, rrf_k=60)
    reranked = pipe.rerank(query, hits, top_k=rerank_top_k)
    expanded = pipe.expand_neighbors(reranked, window=neighbor_window)
    seen, ordered = set(), []
    for h in expanded:
        if h.chunk_id not in seen:
            ordered.append(h.text)
            seen.add(h.chunk_id)
    return ordered 

def generate_text():
    checkpoint_path = gpt_path[0]
    model = GPTModel(gpt_path[1])
        
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    start_context = "the korean war started when"
    encoded = tokenizer.encode(start_context, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

    simple_text_token_ids = gen_text_simple_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_k=4, eos_id= EOS_ID)

    token_ids_beam = gen_text_beam(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, beam_size=8, context_size=None, eos_id=EOS_ID)
        
    token_ids_nucleus = generate_text_nucleus_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_p=0.9, eos_id=EOS_ID)
    print(f"\n{50*'='}\n{22*' '}Base Text\n{50*'='}")
    print(f"simple: {tokenizer.decode(simple_text_token_ids.squeeze(0).tolist())}")
    print(f"beam: {tokenizer.decode(token_ids_beam.squeeze(0).tolist())}")
    print(f"nucleus: {tokenizer.decode(token_ids_nucleus.squeeze(0).tolist())}")
    print(f"\n{122*'='}")

def generate_rag_text():
    checkpoint_path = gpt_path[0]
    model = GPTModel(gpt_path[1])
        
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    start_context = "the korean war started when"
    encoded = tokenizer.encode(start_context, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

    context = build_rag_context(start_context)
    prompt = f"Context:\n{context}\n\nQuestion: {start_context}\nAnswer:"
    encoded = tokenizer.encode(prompt, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

    simple_ids = gen_text_simple_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_k=4, eos_id=EOS_ID)
    beam_ids = gen_text_beam(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, beam_size=8, context_size=None, eos_id=EOS_ID)
    nucleus_ids = generate_text_nucleus_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_p=0.9, eos_id=EOS_ID)

    print(f"\n{50*'='}\n{22*' '}RAG Text\n{50*'='}")
    print(f"simple: {tokenizer.decode(simple_ids.squeeze(0).tolist())}")
    print(f"beam: {tokenizer.decode(beam_ids.squeeze(0).tolist())}")
    print(f"nucleus: {tokenizer.decode(nucleus_ids.squeeze(0).tolist())}")
    print(f"\n{122*'='}")


def chunk_and_summarize_text():
    checkpoint_path = gpt_path[0]
    model = GPTModel(gpt_path[1])
        
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    start_context = "the korean war started when"
    encoded = tokenizer.encode(start_context, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

    chunks = build_rag_context_chunks(start_context)
    context = generate_rag_text_multipass(model, tokenizer, start_context, chunks, model.pos_emb.num_embeddings, 20)
    prompt = f"Context:\n{context}\n\nQuestion: {start_context}\nAnswer:"
    encoded = tokenizer.encode(prompt, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

    simple_ids = gen_text_simple_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_k=4, eos_id=EOS_ID)
    beam_ids = gen_text_beam(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, beam_size=8, context_size=None, eos_id=EOS_ID)
    nucleus_ids = generate_text_nucleus_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_p=0.9, eos_id=EOS_ID)

    print(f"\n{50*'='}\n{22*' '}Chunk and Summarize RAG Text\n{72*'='}")
    print(f"simple: {tokenizer.decode(simple_ids.squeeze(0).tolist())}")
    print(f"beam: {tokenizer.decode(beam_ids.squeeze(0).tolist())}")
    print(f"nucleus: {tokenizer.decode(nucleus_ids.squeeze(0).tolist())}")
    print(f"\n{172*'='}")

if __name__ == "__main__":
    generate_text()
    generate_rag_text()
    chunk_and_summarize_text()