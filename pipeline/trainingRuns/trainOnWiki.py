import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from datetime import datetime
import torch
import time
from gptmodel import GPTModel
from constants import EOT, TRAINING_BASE_PATH, WIKI_PATH, tokenizer, create_log_checkpoint_path, concatFileContent, createSetForLoaderWiki
from dataSetLoader import loadData
from config import GPT_CONFIG_100M
from modelTrainer import train_model

def main(): 
    wiki_path = f"{TRAINING_BASE_PATH}{WIKI_PATH}"
    checkpoint_path = "C:/Users/russ2/Desktop/PdfTokenizer/training/attempt100M/gpt_checkpoint_best.pt"   
    subdirectories = [x.name for x in Path(wiki_path).iterdir() if x.is_dir()]
    subdirectories = subdirectories[2:]
    
    save_path, logfile = create_log_checkpoint_path("100M")
    for subdir in subdirectories:
        print(f"starting {subdir}")
        start = time.time()
        content = concatFileContent(f"{wiki_path}/{subdir}")
                
        train_loader, val_loader = loadData(content, GPT_CONFIG_100M, createSetForLoaderWiki)
        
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
        
        train_model(
            model=model,
            train_loader=train_loader,
            val_loader = val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=3,
            checkpoint_path=save_path,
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
            f.write(f"\nTime to finish {wiki_path}/{subdir} sub dir: {(total_time/60):.2f} mins")
            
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
    wiki_path = f"{TRAINING_BASE_PATH}{WIKI_PATH}"
    subdirectories = [x.name for x in Path(wiki_path).iterdir() if x.is_dir()]
    subdirectories = subdirectories[2:]
    
    save_path, logfile = create_log_checkpoint_path("100M")

    for subdir in subdirectories:
        start = time.time()
        print(f"starting {subdir}")
        start = time.time()
        content = concatFileContent(f"{wiki_path}/{subdir}")
                
        train_loader, val_loader = loadData(content, GPT_CONFIG_100M)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = GPTModel(GPT_CONFIG_100M).to(device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        train_model(
            model=model,
            train_loader=train_loader,
            val_loader = val_loader,
            optimizer=optimizer,
            device=device,
            num_epochs=3,
            checkpoint_path=save_path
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
    main()