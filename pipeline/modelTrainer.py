import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import torch.nn as nn
from constants import save_checkpoint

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


def train_model(model, train_loader, val_loader, optimizer, device, num_epochs, checkpoint_path, start_epoch=0, global_step=0, best_val_loss=float("inf")):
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
            if batch_idx % 8 == 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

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
        save_checkpoint(checkpoint_path, epoch, global_step, avg_train_loss, val_loss, best_val_loss, model.state_dict(), optimizer.state_dict())