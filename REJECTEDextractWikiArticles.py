import bz2
import html
import json
import re
import sys
import xml.etree.ElementTree as ET

NS = "{http://www.mediawiki.org/xml/export-0.10/}"

REDIRECT_RE = re.compile(r"^\s*#REDIRECT\b", re.IGNORECASE)
DISAMBIG_RE = re.compile(
    r"\{\{\s*(?:disambiguation|disambig|dab)\b.*?\}\}",
    re.IGNORECASE | re.DOTALL,
)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
REF_RE = re.compile(
    r"<ref\b[^>/]*?>.*?</ref\s*>|<ref\b[^>]*/\s*>",
    re.IGNORECASE | re.DOTALL,
)
FILE_LINK_RE = re.compile(r"\[\[(?:File|Image|Category):[^\]]*\]\]", re.IGNORECASE)
EXTERNAL_LINK_RE = re.compile(r"\[(https?://[^\s\]]+)(?:\s+([^\]]+))?\]")
WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
SECTION_RE = re.compile(r"^=+\s*(.*?)\s*=+$")
WHITESPACE_RE = re.compile(r"[ \t]+")
BLANKLINES_RE = re.compile(r"\n{3,}")

# Very simple template stripping: repeated passes remove many flat/nested cases.
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")

DROP_PREFIXES = (
    "{|", "|}", "|-", "||", "!",
)

DROP_LINE_STARTS = (
    "{{",
    "|",
)

LANG = 'en'
MIN_CHARS = 500

def iter_pages_from_bz2(path):
    with bz2.open(path, "rb") as fh:
        context = ET.iterparse(fh, events=("end",))
        for _, elem in context:
            if elem.tag == NS + "page":
                yield elem
                elem.clear()


def first_text(parent, tag_name):
    node = parent.find(NS + tag_name)
    return node.text if node is not None else None


def namespace_of_title(title):
    if ":" in title:
        return title.split(":", 1)[0].strip().lower()
    return ""


def is_main_namespace(title):
    return namespace_of_title(title) == ""


def is_redirect(text):
    return bool(text and REDIRECT_RE.search(text))


def is_disambiguation(text):
    return bool(text and DISAMBIG_RE.search(text))


def strip_templates(text, passes=6):
    cur = text
    for _ in range(passes):
        nxt = TEMPLATE_RE.sub("", cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def replace_external_link(match):
    label = match.group(2)
    return label.strip() if label else ""


def replace_wikilink(match):
    target = (match.group(1) or "").strip()
    label = (match.group(2) or "").strip()
    txt = label or target
    low = txt.lower()
    if low.startswith(("file:", "image:", "category:")):
        return ""
    return txt


def clean_wikitext(text, keep_lists=False, keep_sections=False):
    if not text:
        return ""

    text = html.unescape(text)
    text = COMMENT_RE.sub("", text)
    text = REF_RE.sub("", text)
    text = FILE_LINK_RE.sub("", text)

    text = strip_templates(text)

    text = EXTERNAL_LINK_RE.sub(replace_external_link, text)
    text = WIKILINK_RE.sub(replace_wikilink, text)

    text = text.replace("'''", "")
    text = text.replace("''", "")

    text = re.sub(r"__[^_]+__", "", text)           # __TOC__, etc.
    text = re.sub(r"\[http[^\]]+\]", "", text)      # bare external links
    text = HTML_TAG_RE.sub("", text)

    cleaned_lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            cleaned_lines.append("")
            continue

        if line.startswith(DROP_LINE_STARTS) or line.startswith(DROP_PREFIXES):
            continue

        if not keep_lists and line.startswith(("*", "#", ";", ":")):
            continue

        sec = SECTION_RE.match(line)
        if sec:
            if keep_sections:
                heading = sec.group(1).strip()
                if heading:
                    cleaned_lines.append("")
                    cleaned_lines.append(heading)
                    cleaned_lines.append("")
            continue

        line = re.sub(r"^\:+", "", line).strip()
        line = re.sub(r"\s*\([^)]*listen[^)]*\)", "", line, flags=re.IGNORECASE)
        line = WHITESPACE_RE.sub(" ", line)
        line = re.sub(r"\s+([,.;:!?])", r"\1", line)
        line = re.sub(r"\(\s+", "(", line)
        line = re.sub(r"\s+\)", ")", line)

        if line:
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = BLANKLINES_RE.sub("\n\n", text)
    return text.strip()


def extract_record(page):
    title = first_text(page, "title") or ""
    if not title or not is_main_namespace(title):
        return None

    page_id = first_text(page, "id") or ""
    revision = page.find(NS + "revision")
    if revision is None:
        return None

    revid = first_text(revision, "id") or ""
    text_node = revision.find(NS + "text")
    raw_text = text_node.text if text_node is not None else ""

    if is_redirect(raw_text):
        return None

    if is_disambiguation(raw_text):
        return None

    cleaned = clean_wikitext(
        raw_text or "",
        keep_lists=True,
        keep_sections=True,
    )

    if len(cleaned) < MIN_CHARS:
        return None

    return {
        "id": str(page_id),
        "revid": str(revid),
        "title": title,
        "text": cleaned,
        "source": "wikipedia",
        "lang": LANG,
        "url": f"https://{LANG}.wikipedia.org/wiki/" + title.replace(" ", "_"),
    }
    
def main():
    in_path = "D:\LLMTraining\wikiMultiStream.zip"
    out_path = "D:\LLMTraining\wiki.jsonl"

    processed = 0
    kept = 0
    dropped = 0

    titles_writer = None
    
    with open(out_path, "w", encoding="utf-8") as out:
        for page in iter_pages_from_bz2(in_path):
            processed += 1
            rec = extract_record(page)
            if rec is None:
                dropped += 1
                continue

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

            if titles_writer:
                titles_writer.writerow([rec["id"], rec["title"]])

            if processed % 10000 == 0:
                print(
                    f"processed={processed} kept={kept} dropped={dropped}",
                    file=sys.stderr,
                )
                    
if __name__ == "__main__":
    main()