import pyzim
import re
from bs4 import BeautifulSoup

EOT = "<|endoftext|>"
CHUNK_SIZE = 500 * 1024 * 1024
def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

def is_disambiguation_like(title, raw_html, text):
    t = (title or "").lower()
    h = (raw_html or "").lower()
    x = (text or "").lower()

    if "(disambiguation)" in t:
        return True

    markers = [
        "{{disambiguation",
        "__disambig__",
        "this disambiguation page lists articles associated with the title",
        "this disambiguation page lists pages associated with the title",
        "may refer to:",
        "can refer to:",
        "can mean:",
        "category:disambiguation pages",
    ]
    if any(m in h or m in x for m in markers):
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    short_lines = sum(1 for line in lines if len(line) < 120)
    if len(text) < 1200 and len(lines) >= 5 and short_lines / max(1, len(lines)) > 0.7:
        return True

    return False

def main():
    zimpath = 'D:/LLMTraining/wikipedia_en_all_nopic_2026-03.zim'
    outpath = 'D:/LLMTraining/'
    basename = "wiki_corpus"
    ext = ".txt"

    with pyzim.Zim.open(zimpath) as zim:
        count = 0
        text_buffer = ""
        for entry in zim.iter_entries():
            try:
                entry = entry.resolve()

                url = getattr(entry, "url", None)
                full_url = getattr(entry, "full_url", None)
                title = getattr(entry, "title", None)
                mimetype = getattr(entry, "mimetype", None)
                is_redirect = getattr(entry, "is_redirect", None)
                print(f"title: {title}")
                
                if is_redirect:
                    continue
                if not title or not title.strip():
                    continue
                
                # print("url =", repr(url))
                # print("full_url =", repr(full_url))
                # print("title =", repr(title))
                # print("mimetype =", repr(mimetype))
                # print("is_redirect =", repr(is_redirect))
                # print("-" * 60)

                if mimetype != "text/html":
                    continue

                content = entry.read()
                if isinstance(content, bytes):
                    content = content.decode("utf-8", errors="ignore")

                text = clean_html(content)

                if len(text) < 500:
                    continue
                
                if is_disambiguation_like(title, content, text):
                    continue
                
                text_buffer = text_buffer + title.strip() + "\n" + text + "\n" + EOT + "\n"
                print(f"current buffer size is {len(text_buffer.encode('utf-8'))}")
                if len(text_buffer.encode('utf-8')) >= CHUNK_SIZE:
                    print("writing to file buffer full")
                    count =+ 1
                    with open(f"{outpath}{basename}_{count}{ext}", "w", encoding="utf-8") as out:
                        out.write(text_buffer)
                    print(f"wrote {count} to wiki corpus")
                    text_buffer = ""
                    
            except Exception as e:
                print("skip:", e)
                
    
if __name__ == "__main__":
    main()