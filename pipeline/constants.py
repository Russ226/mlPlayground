import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from datetime import datetime
import tiktoken
from pathlib import Path
tokenizer = tiktoken.get_encoding("gpt2") 

EOT = "<|endoftext|>"
LOGS_BASE_PATH = "C:/Users/russ2/Desktop/PdfTokenizer/logs"
LOG_CHATBOT = "/chatbot"
LOG_TRAINING = "/training"
TRAINING_BASE_PATH = "D:/LLMTraining"
WIKI_PATH = "/fullEnglish"

EOS_ID = tokenizer.encode(EOT, allowed_special={EOT})[0]
def concatFileContent(dir, delim= ''):
    pd = Path(dir)
    if pd.is_dir():
        content = ''
        for f in pd.iterdir():
            with open(f, "r", encoding="utf-8") as out:
                content = content + delim + out.read() + EOT
        return content
    return ''
def create_log(name):
    return f"log_{name}{datetime.now().strftime('%Y%m%d')}.txt"
    
def create_log_checkpoint_path(name):
    os.makedirs(f"C:/Users/russ2/Desktop/PdfTokenizer/training/attempt{name}", exist_ok=True)
    os.makedirs(f"C:/Users/russ2/Desktop/PdfTokenizer/logs/training/attempt{name}", exist_ok=True)
    return f"C:/Users/russ2/Desktop/PdfTokenizer/training/attempt{name}/gpt_checkpoint_best.pt", f"C:/Users/russ2/Desktop/PdfTokenizer/logs/training/attempt{name}/log_{name}{datetime.now().strftime('%Y%m%d')}.txt"

def load_checkpoint(model, optimizer, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    global_step = checkpoint["global_step"]
    return model, optimizer, start_epoch, global_step   

def save_checkpoint(checkpoint_path, epoch, global_step, train_loss, val_loss, best_val_loss, model_state_dict, optimizer_state_dict):
    checkpoint = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": optimizer_state_dict,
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