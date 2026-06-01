from pathlib import Path
from datetime import datetime
import json
import torch
import tiktoken
import time
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from gptmodel import GPTModel
BASE_PATH = "D:/LLMTraining/fullEnglish"

EOT = "<|endoftext|>"
config_path = "C:/Users/russ2/Desktop/config.json"
emb_dim = 256
context_length = 128
config = {}
START_OFFSET = 10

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

GPT_CONFIG_100M = {
    "vocab_size": tokenizer.n_vocab,
    "context_length": 256,
    "emb_dim": 640,
    "n_heads": 8,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "latent_dim": 1024,
    "batch_size": 32,
    "stride": 128,
}

GPT_CONFIG_150M = {
    "vocab_size": tokenizer.n_vocab,
    "context_length": 256,
    "emb_dim": 640,
    "n_heads": 8,
    "n_layers": 16,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "latent_dim": 2048,
    "batch_size": 128,
    "stride": 128,
}

def encodeStreamTiktoken(s):
    return tokenizer.encode(s, allowed_special={EOT})      
        
class GptDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length
        self.stride = stride
        self.n_samples = max(0, (len(self.token_ids) - max_length) // stride)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        i = idx * self.stride
        input_chunk = self.token_ids[i:i + self.max_length]
        target_chunk = self.token_ids[i + 1:i + self.max_length + 1]
        return input_chunk, target_chunk
    
    
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device, non_blocking=True)
    target_batch = target_batch.to(device, non_blocking=True)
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
    use_amp = (device.type == "cuda")

    with torch.no_grad():
        for input_batch, target_batch in val_loader:
            input_batch = input_batch.to(device, non_blocking=True)
            target_batch = target_batch.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_batch)
                B, T, V = logits.shape
                loss = nn.functional.cross_entropy(
                    logits.reshape(B * T, V),
                    target_batch.reshape(B * T)
                )

            total_loss += loss.item()

    model.train()
    return total_loss / len(val_loader)


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs, checkpoint_path, start_epoch=0, global_step=0, best_val_loss=float("inf")):
    model.train()
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(start_epoch, start_epoch + num_epochs):
        total_loss = 0.0

        for batch_idx, (input_batch, target_batch) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)

            input_batch = input_batch.to(device, non_blocking=True)
            target_batch = target_batch.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_batch)
                B, T, V = logits.shape
                loss = nn.functional.cross_entropy(
                    logits.reshape(B * T, V),
                    target_batch.reshape(B * T)
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            global_step += 1

            if global_step % 50 == 0:
                avg_so_far = total_loss / batch_idx
                print(
                    f"epoch={epoch+1} step={global_step} "
                    f"loss={loss.item():.4f} avg={avg_so_far:.4f} "
                    f"grad_norm={float(grad_norm):.4f}"
                )
                if torch.cuda.is_available():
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
            best_checkpoint_path = (
                checkpoint_path.replace(".pt", "_best.pt")
                if "_best.pt" not in checkpoint_path
                else checkpoint_path
            )
            torch.save(checkpoint, best_checkpoint_path)
            print(f"Saved new best checkpoint to {best_checkpoint_path}")
        
    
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
    
def create_dataloader_v1(input_ids, batch_size = 4, max_length = 256, stride = 128, shuffle = True, drop_last = True):
    dataset = GptDatasetV1(input_ids, max_length, stride)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, drop_last = drop_last, num_workers=4, pin_memory=True, persistent_workers=True)
    return dataloader

def loadData(content, cfg):
    train_ids, val_ids = createSetForLoaderWiki(content)

    train_loader = create_dataloader_v1(
        input_ids=train_ids,
        batch_size=cfg["batch_size"],
        max_length=cfg["context_length"],
        stride=cfg["stride"],
        shuffle=True,
        drop_last=True,
    )

    val_loader = create_dataloader_v1(
        input_ids=val_ids,
        batch_size=cfg["batch_size"],
        max_length=cfg["context_length"],
        stride=cfg["stride"],
        shuffle=False,
        drop_last=False,
    )

    return train_loader, val_loader

def concatFileContent(dir):
    pd = Path(dir)
    if pd.is_dir():
        content = ''
        for f in pd.iterdir():
            with open(f, "r", encoding="utf-8") as out:
                content = content + out.read() + EOT

        return content
    return ''


def main(): 
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt"   
    subdirectories = [x.name for x in Path(BASE_PATH).iterdir() if x.is_dir()]
    subdirectories = subdirectories[1:]
    
    logfile = f"log_run{datetime.now().strftime('%Y%m%d')}.txt"
    for subdir in subdirectories:
        print(f"starting {subdir}")
        start = time.time()
        content = concatFileContent(f"{BASE_PATH}/{subdir}")
                
        train_loader, val_loader = loadData(content, GPT_CONFIG_100M)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = GPTModel(GPT_CONFIG_100M)
        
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
        
        train_model_simple(
            model=model,
            train_loader=train_loader,
            val_loader = val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=3,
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

        # if total_time > 0:
        #     print(f"{int(len(token_ids[0]) / total_time)} tokens/sec")
        max_mem_gb = None
        print(f"\nTime to finish sub dir: {total_time:.2f} sec")
        if torch.cuda.is_available():
            max_mem_bytes = torch.cuda.max_memory_allocated()
            max_mem_gb = max_mem_bytes / (1024 ** 3)
            print(f"Max memory allocated: {max_mem_gb:.2f} GB")

        with open(logfile, "a") as f:
            f.write(f"\nTime to finish {BASE_PATH}/{subdir} sub dir: {(total_time/60):.2f} mins")
            
            if max_mem_gb is not None:
                f.write(f"Max memory allocated: {max_mem_gb:.2f} GB")
                
            f.write(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
            f.write(f"\nInput text: {start_context}" )
            f.write(f"Encoded input text: {encoded}", )
            f.write(f"encoded_tensor.shape: {encoded_tensor.shape}" )
            f.write(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
            f.write(f"\nOutput: {token_ids}")
            f.write(f"Output length: {len(token_ids[0])}" )
            f.write(f"Output text: {decoded_text}" )
            
            
            
def createNewModel():
    subdirectories = [x.name for x in Path(BASE_PATH).iterdir() if x.is_dir()]
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt100M/gpt_checkpoint_best.pt"
    
    logfile = f"log_run100M{datetime.now().strftime('%Y%m%d')}.txt"
    for subdir in subdirectories:
        print(f"starting {subdir}")
        start = time.time()
        content = concatFileContent(f"{BASE_PATH}/{subdir}")
                
        train_loader, val_loader = loadData(content, GPT_CONFIG_100M)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = GPTModel(GPT_CONFIG_100M).to(device, dtype=torch.float32)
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
            
        with open(logfile, "a") as f:
            f.write(f"\nTime to finish {BASE_PATH}/{subdir} sub dir: {(total_time/60):.2f} mins")
            
            if max_mem_gb is not None:
                f.write(f"Max memory allocated: {max_mem_gb:.2f} GB")
                
            f.write(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
            f.write(f"\nInput text: {start_context}" )
            f.write(f"Encoded input text: {encoded}", )
            f.write(f"encoded_tensor.shape: {encoded_tensor.shape}" )
            f.write(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
            f.write(f"\nOutput: {token_ids}")
            f.write(f"Output length: {len(token_ids[0])}" )
            f.write(f"Output text: {decoded_text}" )
            
if __name__ == "__main__":
    createNewModel()