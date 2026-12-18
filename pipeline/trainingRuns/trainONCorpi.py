import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import json
import random
import time
from pathlib import Path

import torch

from gptModel import GPTModel
from constants import EOT, EOS_ID, tokenizer, create_log_checkpoint_path
from dataSetLoader import loadData
from config import GPT_CONFIG, GPT_CONFIG_100M, GPT_CONFIG_150M, GPT_CONFIG_411M
from modelTrainer import train_model
from textGeneration.textGeneration import gen_text_simple_cached
from logTraining import log_training_run, log_text_gen

MODEL_CONFIGS = {
    "GPT27": GPT_CONFIG,
    "GPT100M": GPT_CONFIG_100M,
    "GPT150M": GPT_CONFIG_150M,
    "GPT_CONFIG_411M": GPT_CONFIG_411M,
}

DEFAULT_PROMPT = "The car is on fire"


def load_jsonl_texts(jsonl_path, text_field="text"):
    """Read the text field from every record of a JSONL corpus."""
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"warning: skipping line {line_num} (invalid JSON): {exc}")
                continue
            text = record.get(text_field)
            if text and text.strip():
                texts.append(text.strip())
    return texts


def createSetForLoaderJsonl(texts, val_fraction=0.1, seed=42):
    """Split JSONL records into train/val token ids.

    Each record is treated as an independent document and separated by EOT so
    the model learns where one chunk ends and the next begins.
    """
    docs = [t for t in texts if t.strip()]
    random.Random(seed).shuffle(docs)

    split_idx = int((1.0 - val_fraction) * len(docs))
    train_docs = docs[:split_idx]
    val_docs = docs[split_idx:]

    train_ids = tokenizer.encode(f"{EOT}\n".join(train_docs) + f"\n{EOT}", allowed_special={EOT})
    val_ids = tokenizer.encode(f"{EOT}\n".join(val_docs) + f"\n{EOT}", allowed_special={EOT})

    return train_ids, val_ids


def main():
    parser = argparse.ArgumentParser(description="Train a GPT model on a JSONL corpus.")
    parser.add_argument("--jsonl", required=True, help="Path to the corpus JSONL file")
    parser.add_argument("--model", default="GPT27", choices=sorted(MODEL_CONFIGS), help="Model config to train")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of records held out for validation")
    parser.add_argument("--text-field", default="text", help="JSONL field holding the text")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt used for the sample generation after training")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the train/val split")
    parser.add_argument("--resume", metavar="CHECKPOINT", help="Continue training from this checkpoint instead of a fresh model")
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl).expanduser()
    if not jsonl_path.is_file():
        parser.error(f"Not a file: {jsonl_path}")

    config = MODEL_CONFIGS[args.model]

    texts = load_jsonl_texts(jsonl_path, args.text_field)
    if not texts:
        parser.error(f"No text found in {jsonl_path} (field '{args.text_field}')")

    train_ids, val_ids = createSetForLoaderJsonl(texts, args.val_fraction, args.seed)

    print(f"corpus: {jsonl_path}")
    print(f"records: {len(texts)}")
    print(f"train token count: {len(train_ids)}")
    print(f"val token count: {len(val_ids)}")

    train_loader, val_loader = loadData((train_ids, val_ids), config, lambda ids: ids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model = GPTModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        global_step = checkpoint["global_step"]
        best_val_loss = checkpoint["val_loss"]
        print(f"resumed from {args.resume}: epoch={start_epoch} step={global_step} val_loss={best_val_loss}")

    model = model.to(device, dtype=torch.float32)

    save_path, logfile = create_log_checkpoint_path(args.model)

    assert len(train_loader) > 0, "train_loader is empty"
    assert len(val_loader) > 0, "val_loader is empty"
    print(f"train batches={len(train_loader)}")
    print(f"val batches={len(val_loader)}")

    start = time.time()

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=args.epochs,
        checkpoint_path=save_path,
        start_epoch=start_epoch,
        global_step=global_step,
        best_val_loss=best_val_loss,
    )

    model.eval()

    encoded = tokenizer.encode(args.prompt, allowed_special={EOT})
    encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text:", args.prompt)
    print("Encoded input text:", encoded)
    print("encoded_tensor.shape:", encoded_tensor.shape)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    token_ids = gen_text_simple_cached(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=120,
        temperature=0.8,
        top_k=4,
        eos_id=EOS_ID,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_time = time.time() - start

    decoded_text = tokenizer.decode(token_ids.squeeze(0).tolist())

    max_mem_gb = None
    if torch.cuda.is_available():
        max_mem_bytes = torch.cuda.max_memory_allocated()
        max_mem_gb = max_mem_bytes / (1024 ** 3)

    log_training_run(logfile, str(jsonl_path), total_time, max_mem_gb)
    log_text_gen(logfile, args.model, args.prompt, ["text_simple_cached"], [decoded_text])


if __name__ == "__main__":
    main()
