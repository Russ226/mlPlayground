import models
import json
import torch
import tiktoken
import time
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


EOT = "<|endoftext|>"
config_path = "C:/Users/russ2/Desktop/config.json"
emb_dim = 256
context_length = 128
config = {}


with open(config_path) as f:
        config = json.load(f)

tokenizer = tiktoken.get_encoding("gpt2")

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

def encodeStreamTiktoken(s):
    return tokenizer.encode(s, allowed_special={EOT})      
        
class GptDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    def __len__(self): #C
        return len(self.input_ids)
    def __getitem__(self, idx): #D
        return self.input_ids[idx], self.target_ids[idx]
    
class MultiHeadLatentAttention(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads,
                 qkv_bias=False, latent_dim=None):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.latent_dim = latent_dim if latent_dim is not None else max(16, d_out // 8)

        # Projections
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)              # per-head Q
        self.W_DKV = nn.Linear(d_in, self.latent_dim, bias=qkv_bias)    # down to latent C
        self.W_UK = nn.Linear(self.latent_dim, d_out, bias=qkv_bias)   # latent -> per-head K
        self.W_UV = nn.Linear(self.latent_dim, d_out, bias=qkv_bias)   # latent -> per-head V

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        ####################################################
        # Latent-KV cache
        self.register_buffer("cache_c_kv", None, persistent=False)
        self.ptr_current_pos = 0
        ####################################################

    def reset_cache(self):
        self.cache_c_kv = None
        self.ptr_current_pos = 0

    @staticmethod
    def _reshape_to_heads(x, num_heads, head_dim):
        # (b, T, d_out) -> (b, num_heads, T, head_dim)
        bsz, num_tokens, _ = x.shape
        return x.view(bsz, num_tokens, num_heads, head_dim).transpose(1, 2).contiguous()

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        num_heads = self.num_heads
        head_dim = self.head_dim

        # 1) Project to queries (per-token, per-head) and new latent chunk
        queries_all = self.W_query(x)  # (b, T, d_out)
        latent_new = self.W_DKV(x)  # (b, T, latent_dim)

        # 2) Update latent cache and choose latent sequence to up-project
        if use_cache:
            if self.cache_c_kv is None:
                latent_total = latent_new
            else:
                latent_total = torch.cat([self.cache_c_kv, latent_new], dim=1)
            self.cache_c_kv = latent_total
        else:
            latent_total = latent_new

        # 3) Up-project latent to per-head keys/values (then split into heads)
        keys_all = self.W_UK(latent_total)   # (b, T_k_total, d_out)
        values_all = self.W_UV(latent_total)   # (b, T_k_total, d_out)

        # 4) Reshape to heads
        queries = self._reshape_to_heads(queries_all, num_heads, head_dim)
        keys = self._reshape_to_heads(keys_all, num_heads, head_dim)
        values = self._reshape_to_heads(values_all, num_heads, head_dim)

        # 5) Scaled dot-product attention with causal mask
        attn_scores = torch.matmul(queries, keys.transpose(-2, -1))

        num_tokens_Q = queries.shape[-2]
        num_tokens_K = keys.shape[-2]
        device = queries.device
        if use_cache:
            q_positions = torch.arange(
                self.ptr_current_pos,
                self.ptr_current_pos + num_tokens_Q,
                device=device,
                dtype=torch.long,
            )
            self.ptr_current_pos += num_tokens_Q
        else:
            q_positions = torch.arange(num_tokens_Q, device=device, dtype=torch.long)
            self.ptr_current_pos = 0
        k_positions = torch.arange(num_tokens_K, device=device, dtype=torch.long)
        mask_bool = q_positions.unsqueeze(-1) < k_positions.unsqueeze(0)

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec
    
def create_dataloader_v1(input_ids, batch_size = 4, max_length = 256, stride = 128, shuffle = True, drop_last = True):
    dataset = GptDatasetV1(input_ids, max_length, stride)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, drop_last = drop_last)
    return dataloader

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
    
class GELU(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
        torch.sqrt(torch.tensor(2.0 / torch.pi)) *
        (x + 0.044715 * torch.pow(x, 3))
        ))
        
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
        nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
        GELU(),
        nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )
    def forward(self, x):
        return self.layers(x)

class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadLatentAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
            latent_dim=cfg["latent_dim"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, use_cache=False):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, use_cache=use_cache)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.current_pos = 0

    def forward(self, in_idx, use_cache=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)

        if use_cache:
            pos_ids = torch.arange(self.current_pos, self.current_pos + seq_len, device=in_idx.device)
            self.current_pos += seq_len
        else:
            pos_ids = torch.arange(0, seq_len, device=in_idx.device)

        pos_embeds = self.pos_emb(pos_ids).unsqueeze(0)
        x = self.drop_emb(tok_embeds + pos_embeds)

        for blk in self.trf_blocks:
            x = blk(x, use_cache=use_cache)

        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
    def reset_kv_cache(self):
        for blk in self.trf_blocks:
            blk.att.reset_cache()
        self.current_pos = 0

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    # if torch.cuda.is_available():
    #     print("before forward:", torch.cuda.memory_allocated() / 1024**3)
    logits = model(input_batch)  # (B, T, vocab_size)
    # if torch.cuda.is_available():
    #     print("after forward:", torch.cuda.memory_allocated() / 1024**3)
    B, T, V = logits.shape

    loss = nn.functional.cross_entropy(
        logits.view(B * T, V),
        target_batch.view(B * T)
    )
    return loss

def evaluate_model(model, val_loader, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for input_batch, target_batch in val_loader:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()

    model.train()
    return total_loss / len(val_loader)


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, checkpoint_path, start_epoch=0, global_step=0, best_val_loss=float("inf")):
    model.train()

    for epoch in range(start_epoch, start_epoch + num_epochs):
        total_loss = 0.0

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            global_step += 1

            if global_step % 50 == 0:
                avg_so_far = total_loss / max(1, global_step % len(train_loader))
                print(
                    f"epoch={epoch+1} step={global_step} "
                    f"loss={loss.item():.4f} grad_norm={float(grad_norm):.4f}"
                )
                if torch.cuda.is_available() and global_step % 50 == 0:
                    current_gb = torch.cuda.memory_allocated() / 1024**3
                    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
                    print(f"cuda current={current_gb:.2f} GB peak={peak_gb:.2f} GB")

        avg_train_loss = total_loss / len(train_loader)
        val_loss = evaluate_model(model, val_loader, device)

        print(
            f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f} "
            f"val_loss={val_loss:.4f}"
        )
       

        checkpoint = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }

        torch.save(checkpoint, checkpoint_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = checkpoint_path.replace(".pt", "_best.pt") if "_best.pt" not in checkpoint_path else checkpoint_path
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved new best checkpoint to {checkpoint_path}")
        
    
def load_checkpoint(model, optimizer, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]
    return model, optimizer, start_epoch, global_step    

def sample_next_token(logits, temperature=0.8, top_k=40):
    logits = logits[:, -1, :] / temperature

    if top_k is not None:
        top_vals, _ = torch.topk(logits, top_k)
        min_top_val = top_vals[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_top_val, torch.full_like(logits, -torch.inf), logits)

    probs = torch.softmax(logits, dim=-1)
    next_idx = torch.multinomial(probs, num_samples=1)
    return next_idx

def generate_text_simple_cached(model, idx, max_new_tokens,
                                context_size=None, use_cache=True, temperature=0.8, top_k=40):
    model.eval()
    ctx_len = context_size or model.pos_emb.num_embeddings

    with torch.no_grad():
        if use_cache:
            # Init cache with full prompt
            model.reset_kv_cache()
            logits = model(idx[:, -ctx_len:], use_cache=True)

            for _ in range(max_new_tokens):
                # a) pick the token with the highest log-probability (greedy sampling)
                next_idx = sample_next_token(logits, temperature=temperature, top_k=top_k)
                # b) append it to the running sequence
                idx = torch.cat([idx, next_idx], dim=1)
                # c) feed model only the new token
                logits = model(next_idx, use_cache=True)
        else:
            for _ in range(max_new_tokens):
                logits = model(idx[:, -ctx_len:], use_cache=False)
                next_idx = sample_next_token(logits, temperature=temperature, top_k=top_k)
                idx = torch.cat([idx, next_idx], dim=1)

    return idx

def createSetForLoader(token_ids):
    split_idx = int(0.9 * len(token_ids))
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]
    
    return split_idx, train_ids, val_ids

def createSetForLoaderWiki(content):
    docs = content.split(EOT)
    docs = [d.strip() for d in docs if d.strip()]

    import random
    random.shuffle(docs)

    split_idx = int(0.9 * len(docs))
    train_text = f"{EOT}\n".join(docs[:split_idx]) + f"\n{EOT}"
    val_text   = f"{EOT}\n".join(docs[split_idx:]) + f"\n{EOT}"

    train_ids = tokenizer.encode(train_text, allowed_special={EOT})
    val_ids   = tokenizer.encode(val_text, allowed_special={EOT})
    
    return train_ids, val_ids

def main():
    print("ENTERED MAIN", flush=True)
    trainingPath = "D:/LLMTraining/corpus_3.txt"
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt"
   
    content= ""
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
       
    
    token_ids = tokenizer.encode(content, allowed_special={EOT})
    split_idx, train_ids, val_ids = createSetForLoader(token_ids)
    # train_ids, val_ids = createSetForLoaderWiki(content)

    train_loader = create_dataloader_v1(
        input_ids=train_ids,
        batch_size=GPT_CONFIG["batch_size"],
        max_length=GPT_CONFIG["context_length"],
        stride=GPT_CONFIG["stride"],
        shuffle=True,
        drop_last=True,
    )

    val_loader = create_dataloader_v1(
        input_ids=val_ids,
        batch_size=GPT_CONFIG["batch_size"],
        max_length=GPT_CONFIG["context_length"],
        stride=GPT_CONFIG["stride"],
        shuffle=False,
        drop_last=False,
    )
    
    print("LOADED data", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPTModel(GPT_CONFIG)
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
    start_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]
    best_val_loss = checkpoint["val_loss"]
    model = model.to(device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    
    print(f"start_epoch={start_epoch}")
    print(f"global_step={global_step}")
    print(f"best_val_loss={best_val_loss}")
    print(f"train batches={len(train_loader)}")
    print(f"val batches={len(val_loader)}")

    assert len(train_loader) > 0, "train_loader is empty"
    assert len(val_loader) > 0, "val_loader is empty"

    print("before train_model_simple")
    
    train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader = val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=5,
        checkpoint_path=checkpoint_path,
        start_epoch=start_epoch,
        global_step=global_step,
        best_val_loss=best_val_loss
    )
    
    model.eval()
    start_context = "is it gay to"
    
    encoded = tokenizer.encode(start_context, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", start_context)
    print("Encoded input text:", encoded)
    print("encoded_tensor.shape:", encoded_tensor.shape)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()

    token_ids = generate_text_simple_cached(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=40,
        temperature=0.8,
        top_k=40,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start

    decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", token_ids)
    print("Output length:", len(token_ids[0]))
    print("Output text:", decoded_text)
    print(f"\nTime: {total_time:.2f} sec")

    if total_time > 0:
        print(f"{int(len(token_ids[0]) / total_time)} tokens/sec")

    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
        print(f"Max memory allocated: {max_mem_gb:.2f} GB")
        
def main2():
    trainingPath = "D:/LLMTraining/corpus_3.txt"
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt"
    
    content= ""
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
       
    
    token_ids = tokenizer.encode(content, allowed_special={EOT})
    split_idx, train_ids, val_ids = createSetForLoader(token_ids)
    # train_ids, val_ids = createSetForLoaderWiki(content)

   
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPTModel(GPT_CONFIG)
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    
  
    model = model.to(device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    model, optimizer, start_epoch, global_step = load_checkpoint(
        model=model,
        optimizer=optimizer,
        checkpoint_path="C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt",
        device=device
    )
    
    model.eval()
    start_context = "when we fuck"
    
    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", start_context)
    print("Encoded input text:", encoded)
    print("encoded_tensor.shape:", encoded_tensor.shape)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()

    token_ids = generate_text_simple_cached(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=40,
        temperature=0.8,
        top_k=40,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start

    decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", token_ids)
    print("Output length:", len(token_ids[0]))
    print("Output text:", decoded_text)
    print(f"\nTime: {total_time:.2f} sec")

    if total_time > 0:
        print(f"{int(len(token_ids[0]) / total_time)} tokens/sec")

    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
        print(f"Max memory allocated: {max_mem_gb:.2f} GB")


def createNewModel():
    trainingPaths = ["D:/LLMTraining/corpus_1.txt", "D:/LLMTraining/corpus_3.txt", "D:/LLMTraining/corpus_3.txt"]
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt"

    for trainingPath in trainingPaths:
        content= ""
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
        
        token_ids = tokenizer.encode(content, allowed_special={EOT})
        split_idx, train_ids, val_ids = createSetForLoader(token_ids)
        # train_ids, val_ids = createSetForLoaderWiki(content)

        train_loader = create_dataloader_v1(
            input_ids=train_ids,
            batch_size=GPT_CONFIG["batch_size"],
            max_length=GPT_CONFIG["context_length"],
            stride=GPT_CONFIG["stride"],
            shuffle=True,
            drop_last=True,
        )

        val_loader = create_dataloader_v1(
            input_ids=val_ids,
            batch_size=GPT_CONFIG["batch_size"],
            max_length=GPT_CONFIG["context_length"],
            stride=GPT_CONFIG["stride"],
            shuffle=False,
            drop_last=False,
        )
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = GPTModel(GPT_CONFIG).to(device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        train_model_simple(
            model=model,
            train_loader=train_loader,
            val_loader = val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=5,
            checkpoint_path=checkpoint_path
        )
        
        model.eval()
        start_context = "is it gay to"
        
        encoded = tokenizer.encode(start_context, allowed_special={EOT})
        encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

        print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
        print("\nInput text:", start_context)
        print("Encoded input text:", encoded)
        print("encoded_tensor.shape:", encoded_tensor.shape)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()

        token_ids = generate_text_simple_cached(
            model=model,
            idx=encoded_tensor,
            max_new_tokens=40,
            temperature=0.8,
            top_k=40,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time = time.time() - start

        decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

        print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
        print("\nOutput:", token_ids)
        print("Output length:", len(token_ids[0]))
        print("Output text:", decoded_text)
        print(f"\nTime: {total_time:.2f} sec")

        if total_time > 0:
            print(f"{int(len(token_ids[0]) / total_time)} tokens/sec")

        if torch.cuda.is_available():
            max_mem_bytes = torch.cuda.max_memory_allocated()
            max_mem_gb = max_mem_bytes / (1024 ** 3)
            print(f"Max memory allocated: {max_mem_gb:.2f} GB")
    
if __name__ == "__main__":
    main2()
    
        
    