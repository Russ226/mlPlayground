#!/usr/bin/env python

import argparse
import gc
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from peft import LoraConfig, get_peft_model

try:
    from bitsandbytes.optim import AdamW8bit
except Exception:
    AdamW8bit = None


def parse_args():
    p = argparse.ArgumentParser(description="Train an SDXL LoRA for style transfer.")

    p.add_argument("--model_id", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--data_dir", type=str, default="./dataset")
    p.add_argument("--cache_dir", type=str, default="./cache_sdxl_lora")
    p.add_argument("--output_dir", type=str, default="./output_sdxl_lora")

    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--max_train_steps", type=int, default=0,
                   help="If > 0, stop after this many optimizer steps.")

    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--lr_warmup_steps", type=int, default=10)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)

    p.add_argument("--save_every_n_epochs", type=int, default=1)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_samples(data_dir: str):
    """
    Supports:
      1) data_dir/images/*.jpg + data_dir/captions/*.txt
      2) data_dir/*.jpg + data_dir/*.txt
    """
    data_dir = Path(data_dir)

    if (data_dir / "images").is_dir():
        image_dir = data_dir / "images"
        caption_dir = data_dir / "captions" if (data_dir / "captions").is_dir() else image_dir
        print(f"Using image_dir={image_dir} caption_dir={caption_dir}")
    else:
        image_dir = data_dir
        caption_dir = data_dir

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    samples = []

    for img_path in sorted(image_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue

        candidates = [
            caption_dir / f"{img_path.stem}.txt",
            img_path.with_suffix(".txt"),
        ]

        caption_path = next((p for p in candidates if p.exists()), None)
        if caption_path is None:
            print(f"Missing caption for {img_path} caption_path={caption_path}")
            continue

        caption = caption_path.read_text(encoding="utf-8").strip()
        if not caption:
            print(f"Empty caption file: {caption_path} img_path={img_path}")
            continue

        samples.append((str(img_path), caption))

    if not samples:
        raise FileNotFoundError(f"No images found in {image_dir}")

    return samples


def get_transform(resolution: int):
    """
    Simple 1024x1024 transform:
    resize shorter side to 1024, then center crop to 1024x1024.
    """
    return transforms.Compose(
        [
            transforms.Resize(resolution, antialias=True),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
        ]
    )


def cache_dataset(args):
    """
    Cache:
      - VAE latents
      - SDXL prompt embeddings
      - pooled prompt embeddings
      - SDXL time_ids

    This keeps the training loop lighter and helps fit on 24GB VRAM.
    """
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    samples = find_samples(args.data_dir)
    print(f"Found {len(samples)} samples.")

    device = "cuda"
    dtype = torch.bfloat16

    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer_2")

    text_encoder = CLIPTextModel.from_pretrained(
        args.model_id,
        subfolder="text_encoder",
        torch_dtype=dtype,
    ).to(device)

    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        args.model_id,
        subfolder="text_encoder_2",
        torch_dtype=dtype,
    ).to(device)

    vae = AutoencoderKL.from_pretrained(
        args.model_id,
        subfolder="vae",
        torch_dtype=dtype,
    ).to(device)

    text_encoder.eval()
    text_encoder_2.eval()
    vae.eval()

    transform = get_transform(args.resolution)

    max_len_1 = min(getattr(tokenizer, "model_max_length", 77), 77)
    max_len_2 = min(getattr(tokenizer_2, "model_max_length", 77), 77)

    for idx, (img_path, caption) in enumerate(samples):
        out_path = cache_dir / f"{idx:06d}.pt"
        if out_path.exists():
            continue

        # Image -> VAE latents
        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device, dtype=dtype)

        with torch.no_grad():
            latents = vae.encode(image).latent_dist.sample() * vae.config.scaling_factor

        # Text -> SDXL embeddings
        enc1 = tokenizer(
            [caption],
            padding="max_length",
            max_length=max_len_1,
            truncation=True,
            return_tensors="pt",
        )
        enc2 = tokenizer_2(
            [caption],
            padding="max_length",
            max_length=max_len_2,
            truncation=True,
            return_tensors="pt",
        )

        ids1 = enc1.input_ids.to(device)
        ids2 = enc2.input_ids.to(device)

        with torch.no_grad():
            prompt_embeds_1 = text_encoder(
                ids1,
                output_hidden_states=False,
            ).last_hidden_state

            out2 = text_encoder_2(ids2, output_hidden_states=True)
            prompt_embeds_2 = out2.hidden_states[-2]
            pooled_prompt_embeds = out2.text_embeds

        prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

        # SDXL conditioning time ids:
        # original_size, crop position, target_size
        time_ids = torch.tensor(
            [
                args.resolution,
                args.resolution,
                0,
                0,
                args.resolution,
                args.resolution,
            ],
            dtype=torch.float32,
        )

        torch.save(
            {
                "latents": latents.squeeze(0).float().cpu(),
                "prompt_embeds": prompt_embeds.squeeze(0).float().cpu(),
                "pooled_prompt_embeds": pooled_prompt_embeds.squeeze(0).float().cpu(),
                "time_ids": time_ids,
            },
            out_path,
        )

        if (idx + 1) % 10 == 0:
            print(f"Cached {idx + 1}/{len(samples)}")

    (cache_dir / "count.txt").write_text(str(len(samples)), encoding="utf-8")

    del text_encoder
    del text_encoder_2
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Cached {len(samples)} samples to {cache_dir}")


class CachedDataset(Dataset):
    def __init__(self, cache_dir: str):
        self.files = sorted(Path(cache_dir).glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No cached samples found in {cache_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return torch.load(self.files[idx], map_location="cpu", weights_only=False)


def collate_fn(batch):
    keys = ["latents", "prompt_embeds", "pooled_prompt_embeds", "time_ids"]
    return {key: torch.stack([item[key] for item in batch]) for key in keys}


def train(args):
    set_seed(args.seed)

    device = "cuda"
    dtype = torch.bfloat16

    dataset = CachedDataset(args.cache_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    print("Loading SDXL UNet...")
    unet = UNet2DConditionModel.from_pretrained(
        args.model_id,
        subfolder="unet",
        torch_dtype=dtype,
    ).to(device)

    # Required: gradient checkpointing enabled
    unet.enable_gradient_checkpointing()

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=[
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "add_q_proj",
            "add_k_proj",
        ],
        lora_dropout=args.lora_dropout,
        bias="none",
    )

    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    trainable_params = [p for p in unet.parameters() if p.requires_grad]

    if AdamW8bit is None:
        raise ImportError(
            "bitsandbytes is required for 8-bit Adam. "
            "Install it with: pip install bitsandbytes"
        )

    # Required: 8-bit Adam
    optimizer = AdamW8bit(
        trainable_params,
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )

    noise_scheduler = DDPMScheduler.from_pretrained(
        args.model_id,
        subfolder="scheduler",
    )

    if args.max_train_steps > 0:
        total_steps = args.max_train_steps
    else:
        total_steps = len(dataloader) * args.epochs

    print(f"Total optimizer steps: {total_steps}")

    global_step = 0

    for epoch in range(args.epochs):
        unet.train()
        epoch_loss = 0.0

        for step, batch in enumerate(dataloader):
            latents = batch["latents"].to(device, dtype=dtype)
            prompt_embeds = batch["prompt_embeds"].to(device, dtype=dtype)
            pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(device, dtype=dtype)
            time_ids = batch["time_ids"].to(device, dtype=dtype)

            noise = torch.randn_like(latents)
            batch_size = latents.shape[0]

            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (batch_size,),
                device=device,
            ).long()

            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            added_cond_kwargs = {
                "text_embeds": pooled_prompt_embeds,
                "time_ids": time_ids,
            }

            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
            ).sample

            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            loss = loss / args.gradient_accumulation_steps

            loss.backward()

            epoch_loss += loss.item()

            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

                global_step += 1

                if args.lr_warmup_steps > 0:
                    lr_scale = min(1.0, global_step / args.lr_warmup_steps)
                else:
                    lr_scale = 1.0

                for pg in optimizer.param_groups:
                    pg["lr"] = args.learning_rate * lr_scale

                if global_step % args.log_steps == 0:
                    print(
                        f"epoch={epoch + 1}/{args.epochs} "
                        f"step={step + 1}/{len(dataloader)} "
                        f"loss={loss.item():.6f} "
                        f"global_step={global_step}/{total_steps} "
                        f"lr={args.learning_rate * lr_scale:.3e}"
                    )

                if args.max_train_steps > 0 and global_step >= args.max_train_steps:
                    break

        avg_loss = epoch_loss / max(1, len(dataloader))
        print(f"Epoch {epoch + 1}/{args.epochs} average loss: {avg_loss:.6f}")

        if args.save_every_n_epochs > 0 and (epoch + 1) % args.save_every_n_epochs == 0:
            save_dir = Path(args.output_dir) / f"epoch-{epoch + 1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            unet.save_pretrained(save_dir, safe_serialization=True)
            print(f"Saved LoRA to {save_dir}")

        if args.max_train_steps > 0 and global_step >= args.max_train_steps:
            break

    final_dir = Path(args.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(final_dir, safe_serialization=True)
    print(f"Saved final LoRA to {final_dir}")


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    if not torch.cuda.is_bf16_supported():
        print("Warning: this GPU does not appear to support bf16 well.")

    cache_dataset(args)
    train(args)


if __name__ == "__main__":
    main()
