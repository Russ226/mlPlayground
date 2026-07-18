import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch




def gen_text_simple_cached(model, idx, max_new_tokens, context_size=None, use_cache=True, temperature=0.8, top_k=40, eos_id=None):
    def sample_next_token(logits, temperature=0.8, top_k=40):
        logits = logits / temperature

        if top_k is not None:
            top_vals, _ = torch.topk(logits, top_k)
            min_top_val = top_vals[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_top_val, torch.full_like(logits, -torch.inf), logits)

        probs = torch.softmax(logits, dim=-1)
        next_idx = torch.multinomial(probs, num_samples=1)
        return next_idx
    
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    max_new_tokens = min(max_new_tokens, ctx_len - 1)
    max_prompt_len = ctx_len - max_new_tokens

    if idx.shape[1] > max_prompt_len:
        print(f"[gen_text_simple_cached] Truncating prompt from {idx.shape[1]} to {max_prompt_len} tokens "f"to fit ctx_len={ctx_len} with max_new_tokens={max_new_tokens}")
        idx = idx[:, -max_prompt_len:]

    with torch.inference_mode():
        if use_cache:
            model.reset_kv_cache()
            idx_cond = idx[:, -ctx_len:]
            logits = model(idx_cond, use_cache=True)

        for _ in range(max_new_tokens):
            if not use_cache:
                idx_cond = idx[:, -ctx_len:]
                logits = model(idx_cond, use_cache=False)

            step_logits = logits[:, -1, :]   
            next_idx = sample_next_token(
                step_logits,
                temperature=temperature,
                top_k=top_k,
            )

            idx = torch.cat([idx, next_idx], dim=1)

            if eos_id is not None and torch.all(next_idx == eos_id):
                break

            if use_cache:
                logits = model(next_idx, use_cache=True)

    return idx

def gen_text_beam(model, idx, max_new_tokens=80, beam_size=8, context_size=None, eos_id=None, alpha=0.7):
    def get_top_tokens(logits, beam_top_k):
        log_probs = torch.log_softmax(logits, dim=-1)
        top_log_probs, top_ids = torch.topk(log_probs, beam_top_k, dim=-1)
        return top_ids, top_log_probs
    
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    max_new_tokens = min(max_new_tokens, ctx_len - 1)
    max_prompt_len = ctx_len - max_new_tokens

    if idx.shape[1] > max_prompt_len:
        print(f"[gen_text_simple_cached] Truncating prompt from {idx.shape[1]} to {max_prompt_len} tokens "f"to fit ctx_len={ctx_len} with max_new_tokens={max_new_tokens}")
        idx = idx[:, -max_prompt_len:]

    beams = [{
        "tokens": idx.clone(),
        "score": 0.0,
        "finished": False,
    }]
    def normalized_score(total_log_prob, length):
        return total_log_prob / (length ** alpha) 
    
    def apply_repetition_penalty(step_logits, tokens, penalty=1.2):
        for tok_id in tokens[0].tolist():
            step_logits[0, tok_id] /= penalty
        return step_logits

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            all_candidates = []

            for beam in beams:
                if beam["finished"]:
                    all_candidates.append(beam)
                    continue

                idx_cond = beam["tokens"][:, -ctx_len:]
                logits = model(idx_cond, use_cache=False)    
                step_logits = logits[:, -1, :]               
                step_logits = apply_repetition_penalty(step_logits, beam["tokens"], penalty=5)
                top_ids, top_log_probs = get_top_tokens(step_logits, beam_size)

                for j in range(beam_size):
                    next_id = top_ids[:, j].unsqueeze(-1)
                    new_tokens = torch.cat([beam["tokens"], next_id], dim=1)
                    new_score = beam["score"] + top_log_probs[0, j].item()
                    finished = eos_id is not None and next_id.item() == eos_id

                    all_candidates.append({
                        "tokens": new_tokens,
                        "score": new_score,
                        "finished": finished,
                    })

            all_candidates.sort(key=lambda x: normalized_score(x["score"], (x["tokens"].shape[1])), reverse=True)
            beams = all_candidates[:beam_size]

            if all(b["finished"] for b in beams):
                break

    best_beam = max(beams, key=lambda x: normalized_score(x["score"], (x["tokens"].shape[1])))
    return best_beam["tokens"]

def generate_text_nucleus_cached(model, idx, max_new_tokens, context_size=None, use_cache=True, temperature=0.8, top_p=0.9, eos_id=None):   
    def sample_next_token_nucleus(logits, temperature=0.8, top_p=0.9):
        logits = logits / temperature
        probs = torch.softmax(logits, dim=-1)

        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        nucleus_mask = cumulative_probs > top_p
        nucleus_mask[:, 1:] = nucleus_mask[:, :-1].clone()
        nucleus_mask[:, 0] = False
        
        sorted_probs = sorted_probs.masked_fill(nucleus_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        sampled_idx_in_sorted = torch.multinomial(sorted_probs, num_samples=1)
        
        return sorted_indices.gather(-1, sampled_idx_in_sorted)
    
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    max_new_tokens = min(max_new_tokens, ctx_len - 1)
    max_prompt_len = ctx_len - max_new_tokens

    if idx.shape[1] > max_prompt_len:
        print(f"[gen_text_simple_cached] Truncating prompt from {idx.shape[1]} to {max_prompt_len} tokens "f"to fit ctx_len={ctx_len} with max_new_tokens={max_new_tokens}")
        idx = idx[:, -max_prompt_len:]
    
    with torch.inference_mode():
        if use_cache:
            model.reset_kv_cache()
            idx_cond = idx[:, -ctx_len:]
            logits = model(idx_cond, use_cache=True)
            
        for _ in range(max_new_tokens):
            if not use_cache:
                idx_cond = idx[:, -ctx_len:]
                logits = model(idx_cond, use_cache=False)
                
            step_logits = logits[:, -1, :]
            next_idx = sample_next_token_nucleus(
                step_logits,
                temperature=temperature,
                top_p=top_p
            )
            idx = torch.cat([idx, next_idx], dim=1)

            if eos_id is not None and torch.all(next_idx == eos_id):
                break

            if use_cache:
                logits = model(next_idx, use_cache=True)

    return idx