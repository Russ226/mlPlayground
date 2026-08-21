import argparse
import difflib
import json
import re
import time
from pathlib import Path
from openai import OpenAI


TRIGGER = "cubiststyle"
MAX_WORDS = 30

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
CAPTION_EXTS = {".txt", ".md", ".json"}


def norm_key(s: str) -> str:
    """
    Normalize filename for matching.
    Removes spaces, punctuation, case differences.
    """
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def build_caption_index(caption_dir: Path) -> dict:
    """
    Build a lookup table:
    normalized caption stem -> caption Path
    """
    index = {}

    for p in caption_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in CAPTION_EXTS:
            index[norm_key(p.stem)] = p

    return index


def find_caption(image_path: Path, index: dict):
    """
    Find caption file for an image using normalized filename matching.
    """
    key = norm_key(f"{image_path.stem}_caption")

    if key in index:
        return index[key]

    # If no exact normalized match, suggest close matches
    matches = difflib.get_close_matches(
        key,
        list(index.keys()),
        n=3,
        cutoff=0.75
    )

    if matches:
        print(f"Possible caption for {image_path.name}:")
        for m in matches:
            print("  ", index[m].name)

    return None


def read_caption_text(path: Path) -> str:
    """
    Read caption from .txt, .md, or simple .json.
    """
    text = path.read_text(encoding="utf-8").strip()

    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)

            if isinstance(data, dict):
                for key in ("caption", "text", "content", "description"):
                    if key in data and isinstance(data[key], str):
                        return data[key].strip()
                return json.dumps(data)

            if isinstance(data, list) and len(data) > 0:
                item = data[0]
                if isinstance(item, dict):
                    for key in ("caption", "text", "content"):
                        if key in item:
                            return str(item[key]).strip()
        except Exception:
            pass

    return text


def basic_clean(text: str) -> str:
    """
    Remove markdown and normalize whitespace.
    """
    text = text.replace("\r", " ")

    # Remove markdown headings like ### Subject:
    text = re.sub(r"(?m)^#{1,6}\s*.*$", " ", text)

    # Remove bold/italic/code markers
    text = re.sub(r"[*_`]+", " ", text)

    # Remove bullet points
    text = re.sub(r"(?m)^\s*[-*+]\s+", " ", text)

    # Remove markdown links
    text = re.sub(r"\[[^\]]+\]\([^)]+\)", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def enforce_format(caption: str) -> str:
    """
    Enforce final caption format.
    """
    caption = re.sub(r"\s+", " ", caption).strip()

    # Remove quotes
    caption = caption.replace('"', "").replace("'", "")

    # Remove markdown remnants
    caption = re.sub(r"[*_`#]+", " ", caption)

    # Remove common non-visual/meta phrases
    meta_patterns = [
        r"titled[^,;]*",
        r"\bby\s+[A-ZÀ-ÖØ-Þ][\w'’\-]*(?:\s+[A-ZÀ-ÖØ-Þ][\w'’\-]*){0,2}\b",
        r"this\s+painting[,;]?",
        r"this\s+image[,;]?",
        r"is\s+an\s+example\s+of[^,;]*",
        r"characterized\s+by[^,;]*",
    ]

    for pattern in meta_patterns:
        caption = re.sub(pattern, " ", caption, flags=re.IGNORECASE | re.UNICODE)

    # Split into comma/semicolon phrases
    parts = [p.strip(" ,;") for p in re.split(r"[;,]", caption)]

    # Remove very long phrases
    parts = [p for p in parts if p and len(p.split()) <= 10]

    # Deduplicate phrases
    seen = set()
    clean_parts = []
    for p in parts:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            clean_parts.append(p)

    caption = ", ".join(clean_parts)

    # Ensure trigger word is first
    if not caption.startswith(TRIGGER):
        caption = f"{TRIGGER}, {caption}"

    # Limit length
    words = caption.split()
    if len(words) > MAX_WORDS:
        caption = " ".join(words[:MAX_WORDS])

    return caption.strip(" ,")


def extract_json_obj(text: str) -> dict:
    """
    Robustly extract JSON from LLM output.
    """
    text = text.strip()

    # Remove code fences if present
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]

    if text.endswith("```"):
        text = text[:-3]

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


CLEAN_PROMPT = """
Rewrite the following art caption into one short caption for training an image diffusion model.

Rules:
- Output valid JSON only.
- JSON must have one field: "caption".
- Caption must be one line.
- Maximum 25 words.
- No markdown.
- No title.
- No artist name.
- No museum or provenance.
- No phrases like "this painting" or "the image shows".
- Use lowercase comma-separated visual phrases.
- Start the caption with: {trigger}
- Keep only visual information: style, medium, palette, brushwork, composition, subject.

Input caption:
{caption}
""".strip()


def llm_rewrite_local(caption: str, client: OpenAI, model: str) -> str:
    prompt = CLEAN_PROMPT.format(trigger=TRIGGER, caption=caption)

    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=150,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    content = response.choices[0].message.content or ""
    data = extract_json_obj(content)
    caption = data["caption"]

    return enforce_format(caption)


def process_pair(image_path: Path, caption_path: Path, out_path: Path, client: OpenAI, model: str, use_llm: bool) -> str:
    raw = read_caption_text(caption_path)
    basic = basic_clean(raw)

    if use_llm:
        try:
            clean = llm_rewrite_local(basic, client, model)
        except Exception as e:
            print(f"LLM failed for {image_path.name}: {e}")
            clean = enforce_format(basic)
    else:
        clean = enforce_format(basic)

    out_path.write_text(clean + "\n", encoding="utf-8")
    return clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://192.168.1.144:8383/v1")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    client = None
    if args.use_llm:
        if OpenAI is None:
            raise RuntimeError("Please install openai: pip install openai")
        client = OpenAI(
            base_url=args.base_url,
            api_key="local"
        )

    index = build_caption_index(args.captions)

    if not index:
        print("No caption files found.")
        print("Caption directory:", args.captions)
        print("Files present:")
        for p in list(args.captions.iterdir())[:20]:
            print(" ", p.name)
        return

    image_paths = sorted(
        p for p in args.images.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )

    processed = 0

    for img_path in image_paths:
        caption_path = find_caption(img_path, index)

        if caption_path is None:
            print(f"Missing caption for {img_path.name}")
            continue

        out_path = args.out / f"{img_path.stem}.txt"

        clean = process_pair(
            image_path=img_path,
            caption_path=caption_path,
            out_path=out_path,
            client=client,
            model="/home/russ/local_llm/models/qwen/Qwen3.8-27B-Q4_K_M.gguf",
            use_llm=args.use_llm
        )

        print(clean)
        processed += 1

        if args.limit and processed >= args.limit:
            break

        time.sleep(0.1)


if __name__ == "__main__":
    main()
