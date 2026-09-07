"""Generate detailed image captions with a vision-language model (Qwen2.5-VL).

Takes a directory of images and writes a sibling directory named
`{dir_name}_captions` containing one `{image_stem}_caption.txt` per image.

Memory-hardened version:
- Caps visual tokens via --min-pixels/--max-pixels (Qwen2.5-VL defaults allow
  up to 16384 tokens/image, which spikes VRAM hard on high-res images).
- Refuses to silently load a multi-GB fp32 model on CPU (OOM-killer bait).
- Frees CUDA tensors between images and uses expandable allocator segments.
- Optional --mem-fraction to reserve VRAM for the desktop / VS Code.

Usage:
    python image_captioner_fixed.py /path/to/images
    python image_captioner_fixed.py /path/to/images --load-in-4bit
    python image_captioner_fixed.py /path/to/images --max-pixels $((1024*28*28))
    python image_captioner_fixed.py /path/to/images --device cuda:0 --mem-fraction 0.85
"""

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".gif"}

DEFAULT_PROMPT = (
    "Describe this painting in detail. Cover the subject, composition, color "
    "palette, brushwork and style, and the overall mood. If the work is "
    "abstract, describe the shapes, forms, and techniques you see rather than "
    "inventing objects that are not present."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Caption a directory of images with a vision-language model."
    )
    parser.add_argument("--image-dir", type=Path,
                        help="Directory containing the images to caption.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct",
                        help="VLM model id (default: %(default)s).")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT,
                        help="Prompt sent to the model with each image.")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="Max tokens to generate per caption (default: %(default)s).")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="Load the model in 4-bit (bitsandbytes) to fit in less VRAM.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-caption images that already have a caption file.")
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28,
                        help="Min image pixels after smart-resize (default: 256*28*28).")
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28,
                        help="Max image pixels after smart-resize; caps visual tokens "
                             "and peak VRAM (default: 1280*28*28).")
    parser.add_argument("--device", default=None,
                        help="Torch device, e.g. cuda:0 (default: cuda if available).")
    parser.add_argument("--mem-fraction", type=float, default=None,
                        help="Cap this process to a fraction of GPU memory, leaving "
                             "headroom for the desktop/VS Code (e.g. 0.85).")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Permit CPU inference (needs ~30GB+ RAM for a 7B in fp32).")
    return parser.parse_args()


def load_model(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if device.startswith("cuda"):
        if args.mem_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.mem_fraction, device)
        print(f"Loading {args.model} on {device} "
              f"({torch.cuda.get_device_name(device)}, "
              f"{torch.cuda.get_device_properties(device).total_memory / 2**30:.0f} GiB)...")
        if args.load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForImageTextToText.from_pretrained(
                args.model, quantization_config=bnb_config, device_map="auto",
                attn_implementation="sdpa",
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                args.model, torch_dtype=torch.float16,
                attn_implementation="sdpa",
            ).to(device)
    else:
        if not args.allow_cpu:
            raise SystemExit(
                "CUDA not available. CPU inference of this model in fp32 needs "
                "~30GB+ RAM and will likely trigger the OOM killer (which can take "
                "VS Code down with it). Fix your CUDA setup, use --load-in-4bit, "
                "or pass --allow-cpu if you really mean it."
            )
        print(f"Loading {args.model} on CPU (fp32, slow)...")
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, torch_dtype=torch.float32
        ).to(device)

    model.eval()
    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    return model, processor, device


def caption_image(model, processor, device, image_path, prompt, max_new_tokens) -> str:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(images=img, text=text, return_tensors="pt").to(device)

    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    caption = processor.decode(generated_ids, skip_special_tokens=True).strip()

    del inputs, outputs, generated_ids
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return caption


def main() -> int:
    args = parse_args()

    image_dir = args.image_dir.resolve()
    if not image_dir.is_dir():
        print(f"Error: {image_dir} is not a directory.", file=sys.stderr)
        return 1

    image_files = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_files:
        print(f"No images found in {image_dir}", file=sys.stderr)
        return 1

    out_dir = image_dir.parent / f"{image_dir.name}_captions"
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        p for p in image_files
        if args.overwrite or not (out_dir / f"{p.stem}_caption.txt").exists()
    ]
    skipped = len(image_files) - len(pending)
    if skipped:
        print(f"Skipping {skipped} already-captioned image(s).")
    if not pending:
        print("Nothing to do.")
        return 0

    model, processor, device = load_model(args)

    print(f"Captioning {len(pending)} image(s) -> {out_dir}")
    start = time.time()
    failed = 0
    for i, image_path in enumerate(pending, 1):
        out_file = out_dir / f"{image_path.stem}_caption.txt"
        try:
            caption = caption_image(
                model, processor, device, image_path, args.prompt, args.max_new_tokens
            )
        except torch.cuda.OutOfMemoryError as e:
            failed += 1
            print(f"[{i}/{len(pending)}] {image_path.name}: CUDA OOM ({e}) — "
                  f"try --load-in-4bit or lower --max-pixels")
            torch.cuda.empty_cache()
            continue
        except (UnidentifiedImageError, OSError) as e:
            failed += 1
            print(f"[{i}/{len(pending)}] {image_path.name}: FAILED ({e})")
            continue
        out_file.write_text(caption + "\n")
        print(f"[{i}/{len(pending)}] {image_path.name}: {caption}")

    elapsed = time.time() - start
    print(f"Done. {len(pending) - failed} caption(s) written to {out_dir} "
          f"in {elapsed:.1f}s ({failed} failed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())