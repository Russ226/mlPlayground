
import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import torch
import tiktoken
import time
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pipeline.gptmodel import GPTModel
# [message_id, parent_id, user_id, created_date, text, role, lang, review_count, review_result, deleted, rank, synthetic, model_name, detoxify, message_tree_id, tree_state, emojis, labels]
EOT = "<|endoftext|>"
CHAT_LOG_BASE_PATH = "D:/LLMTraining/oasst1/data"
TRAINING_FILENAME = "/train-00000-of-00001-b42a775f407cee45.parquet"
VAL_FILENAME = "/validation-00000-of-00001-134b8fd0c89408b6.parquet"

save_path = "D:/LLMTraining/convos.txt"
emb_dim = 256
context_length = 128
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

class Message:
    def __init__(self, message_id, parent_id, text, role, message_tree_id):
        self.message_id = message_id
        self.parent_id = parent_id
        self.text = text
        self.role = role
        self.message_tree_id = message_tree_id
        self.replies = []
    def __repr__(self):
        return f"message_id: {self.message_id}\n parent_id: {self.parent_id}\n role:{self.role}\n text: {self.text}\n message_tree_id: {self.message_tree_id}\n replies:\n [\n {self.replies} ]\n"
    
    def add_reply(self, m):
        if m is None:
            return
        
        if any(reply.message_id == m.message_id for reply in self.replies): 
            return
        
        self.replies.append(m)
        
    def get_replies(self):
        return self.replies 
    
    @staticmethod
    def from_dict(data):
        msg = Message(
            data["message_id"],
            data["parent_id"],
            data["text"],
            data["role"],
            data["message_tree_id"]
        )
        msg.replies = [Message.from_dict(reply) for reply in data.get("replies", [])]
        return msg   

def create_chat_corpus():
    df = pd.read_parquet(f"{CHAT_LOG_BASE_PATH}/{TRAINING_FILENAME}")

    ## pre filter
    df =  df.loc[
        (df["tree_state"] == "ready_for_export") &
        (df["deleted"] == False) &
        (df["lang"] == "en")
    ]


    root_messages = df.loc[df['parent_id'].isna()]
    parsed_root_messages = []

    for _, rm in root_messages.iterrows():
        new_m = Message(rm['message_id'], None, rm['text'], rm['role'], rm['message_tree_id'])
        parsed_root_messages.append(new_m)
        
    def create_replies(df, message):
        query_rs = df.loc[df['parent_id'] == message.message_id]
        
        for _, r in query_rs.iterrows():
            new_m = Message(r['message_id'], message.message_id, r['text'], r['role'], r['message_tree_id'])
            create_replies(df, new_m)
            message.add_reply(new_m)

    for m in parsed_root_messages:
        create_replies(df, m)

    with open(save_path, 'w', encoding="utf-8") as f:
        json.dump(parsed_root_messages, f, indent=4, ensure_ascii=False, default=lambda o: o.__dict__)
    
    return parsed_root_messages

def load_messages():
    with open(save_path, "r", encoding='utf-8') as file:
        json_data = json.load(file)
        
        return [Message.from_dict(item) for item in json_data]
    

def create_message_threads(messages):
    threads = []

    def dfs(node, path):
        path.append(f"{node.role}: {node.text}")

        replies = node.get_replies()
        if not replies:
            threads.append("\n".join(path) + "\n" + EOT + "\n")
        else:
            for reply in replies:
                dfs(reply, path)

        path.pop()

    for root in messages:
        dfs(root, [])

    return threads
        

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

def createSetForLoader(content):
    split_idx = int(0.9 * len(content))
    train_text = content[:split_idx]
    val_text = content[split_idx:]

    train_ids = tokenizer.encode(train_text, allowed_special={EOT})
    val_ids   = tokenizer.encode(val_text, allowed_special={EOT})
    
    return train_ids, val_ids

def create_dataloader_v1(input_ids, batch_size = 4, max_length = 256, stride = 128, shuffle = True, drop_last = True):
    dataset = GptDatasetV1(input_ids, max_length, stride)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, drop_last = drop_last)
    return dataloader

def loadData(content):
    train_ids, val_ids = createSetForLoader(content)

    print("train token count:", len(train_ids))
    print("val token count:", len(val_ids))

    if len(train_ids) <= GPT_CONFIG["context_length"]:
        raise ValueError("train_ids too short for one training sample")

    if len(val_ids) <= GPT_CONFIG["context_length"]:
        raise ValueError("val_ids too short for one validation sample")
    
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
    
    return train_loader, val_loader



def main(): 
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt"   
    messages = create_message_threads(load_messages())
    
    logfile = f"log_run_convo_training{datetime.now().strftime('%Y%m%d')}.txt"

    print(f"starting parsing new messages")
    start = time.time()
    
    messages = create_message_threads(load_messages())
    full_corpus = "".join(messages)
    train_loader, val_loader = loadData(full_corpus)
    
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
    
    start_context = "Hey what is up my buddy?"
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
        f.write(f"\nTime to finish convo: {(total_time/60):.2f} mins")
        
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

def create_model_outputs():
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt1/gpt_checkpoint_best.pt"   
    
    logfile = f"C:/Users/russ2/Desktop/PdfTokenizer/logs/chatbot/log_run_convo_test{datetime.now().strftime('%Y%m%d')}.txt"

    start = time.time()
    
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
    
    model.eval()
    
    start_context = "user: Hey what is up my buddy?\n assistant:"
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
    print("Output length:", len(token_ids[0]))
    print("Output text:", decoded_text)

    # if total_time > 0:
    #     print(f"{int(len(token_ids[0]) / total_time)} tokens/sec")
    max_mem_gb = None
    print(f"\nTime to finish convo: {total_time:.2f} sec")
    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)
        print(f"Max memory allocated: {max_mem_gb:.2f} GB")

    with open(logfile, "a") as f:
        f.write(f"\nTime to finish convo: {(total_time/60):.2f} mins")
        
        if max_mem_gb is not None:
            f.write(f"Max memory allocated: {max_mem_gb:.2f} GB")
            
        f.write(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
        f.write(f"\nInput text: {start_context}" )
        f.write(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
        f.write(f"Output length: {len(token_ids[0])}" )
        f.write(f"Output text: {decoded_text}" )


if __name__ == "__main__":
    create_model_outputs()