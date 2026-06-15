import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import tiktoken
from pipeline.gptmodel import GPTModel
import torch.nn.functional as F
EOT = "<|endoftext|>"

emb_dim = 256
context_length = 128
START_OFFSET = 10
MAX_NEW_TOKENS = 80

tokenizer = tiktoken.get_encoding("gpt2")
eos_id = tokenizer.encode(EOT, allowed_special={EOT})[0]
GPT_CONFIG = {
        "vocab_size": tokenizer.n_vocab,
        "context_length": 128,
        "emb_dim": 256,
        "n_heads": 4,
        "n_layers": 6,
        "drop_rate": 0.1,
        "qkv_bias": False,
        "latent_dim": 128,
        "batch_size": 128,
        "stride": 128
    }
        
def load_checkpoint(model, optimizer, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]
    return model, optimizer, start_epoch, global_step    

def sample_next_token(logits, temperature=0.8, top_k=40):
    logits = logits / temperature

    if top_k is not None:
        top_vals, _ = torch.topk(logits, top_k)
        min_top_val = top_vals[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_top_val, torch.full_like(logits, -torch.inf), logits)

    probs = torch.softmax(logits, dim=-1)
    next_idx = torch.multinomial(probs, num_samples=1)
    return next_idx

def generate_text_simple_cached(model, idx, max_new_tokens, context_size=None, use_cache=True, temperature=0.8, top_k=40, eos_id=None):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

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

def get_top_tokens(logits, beam_top_k):
    log_probs = torch.log_softmax(logits, dim=-1)
    top_log_probs, top_ids = torch.topk(log_probs, beam_top_k, dim=-1)
    return top_ids, top_log_probs

def gen_text_beam(model, idx, max_new_tokens=80, beam_size=8, context_size=None, eos_id=None, alpha=0.7):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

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

def generate_text_nucleus_cached(model, idx, max_new_tokens, context_size=None, use_cache=True, temperature=0.8, top_p=0.9, eos_id=None):   
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings
    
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

def contrastive_search_step(model, idx, top_k=40, alpha=0.6, context_size=None):
    assert idx.size(0) == 1, "This first implementation assumes batch size 1."

    ctx_len = context_size or model.pos_emb.num_embeddings
    idx_cond = idx[:, -ctx_len:]

    logits, _ = model(idx_cond, use_cache=False, return_hidden=True)
    next_probs = torch.softmax(logits[:, -1, :], dim=-1)          # [1, vocab]
    top_probs, top_ids = torch.topk(next_probs, top_k, dim=-1)    # [1, k], [1, k]

    best_score = None
    best_token = None

    for j in range(top_k):
        cand_id = top_ids[:, j:j+1]                               # [1, 1]
        cand_seq = torch.cat([idx_cond, cand_id], dim=1)         # [1, T+1]

        _, cand_hidden = model(cand_seq, use_cache=False, return_hidden=True)
        cand_vec = F.normalize(cand_hidden[:, -1, :], dim=-1)    # [1, D]
        prev_vecs = F.normalize(cand_hidden[:, :-1, :], dim=-1)  # [1, T, D]

        sims = torch.matmul(prev_vecs, cand_vec.unsqueeze(-1)).squeeze(-1)  # [1, T]
        degeneration_penalty = sims.max(dim=-1).values            # [1]

        score = (1.0 - alpha) * top_probs[:, j] - alpha * degeneration_penalty

        if best_score is None or score.item() > best_score:
            best_score = score.item()
            best_token = cand_id

    return best_token


def generate_text_contrastive(model, idx, max_new_tokens, context_size=None, top_k=6, alpha=0.6, eos_id=None):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            next_idx = contrastive_search_step(
                model=model,
                idx=idx,
                top_k=top_k,
                alpha=alpha,
                context_size=ctx_len,
            )

            idx = torch.cat([idx, next_idx], dim=1)

            if eos_id is not None and torch.all(next_idx == eos_id):
                break
    
    return idx

def main():
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt" 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPTModel(GPT_CONFIG)
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    model = model.to(device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])    
    model.eval()
        
    start_context = "is it gay to"
    encoded = tokenizer.encode(start_context, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", start_context)
    print("Encoded input text:", encoded)
    # print("encoded_tensor.shape:", encoded_tensor.shape)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    for i in range(0,1):
        token_ids = generate_text_simple_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_k=4, eos_id= eos_id)
        
        token_ids_beam = gen_text_beam(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, beam_size=8, context_size=None, eos_id=eos_id)
        
        token_ids_nucleus = generate_text_nucleus_cached(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, temperature=0.8, top_p=0.9, eos_id=eos_id)
        
        token_ids_cs = generate_text_contrastive(model=model, idx=encoded_tensor, max_new_tokens=MAX_NEW_TOKENS, top_k=4, alpha=0.7, eos_id=eos_id)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())
        decoded_text_beam = tokenizer.decode(token_ids_beam.squeeze(0).tolist())
        decoded_text_nucleus = tokenizer.decode(token_ids_nucleus.squeeze(0).tolist())
        decoded_text_cs = tokenizer.decode(token_ids_cs.squeeze(0).tolist())

        print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
        print(f"\n\n{50*'='}\n{22*' '}Temperature-scaled Top-k Sampling\n{50*'='}")
        print("Output length:", len(token_ids[0]))
        print("Output text:", decoded_text)
        
        print(f"\n\n{50*'='}\n{22*' '}Beam Search\n{50*'='}")
        print("Output length:", len(token_ids_beam[0]))
        print("Output text:", decoded_text_beam)
        
        print(f"\n\n{50*'='}\n{22*' '}Nucleus Sampling\n{50*'='}")
        print("Output length:", len(token_ids_nucleus[0]))
        print("Output text:", decoded_text_nucleus)
        
        print(f"\n\n{50*'='}\n{22*' '}Contrastive Search\n{50*'='}")
        print("Output length:", len(decoded_text_cs[0]))
        print("Output text:", decoded_text_cs)

            
if __name__ == "__main__":
    main()