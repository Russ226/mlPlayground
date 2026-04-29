import pyzim
import re
from bs4 import BeautifulSoup

EOT = "<|endoftext|>"

def clean_html(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

def main():
    zimpath = 'D:/LLMTraining/wikipedia_en_all_nopic_2026-03.zim'
    outpath = 'D:/LLMTraining/wiki_corpus.txt'

    with pyzim.Zim.open(zimpath) as zim, open(outpath, "w", encoding="utf-8") as out:
        for entry in zim.iter_entries():
            try:
                entry = entry.resolve()

                # if entry.is_redirect:
                #     continue

                url = getattr(entry, "url", None)
                full_url = getattr(entry, "full_url", None)
                title = getattr(entry, "title", None)
                mimetype = getattr(entry, "mimetype", None)
                is_redirect = getattr(entry, "is_redirect", None)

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
                # print(text)
                if len(text) < 200:
                    continue

                out.write(title.strip() + "\n")
                out.write(text + "\n")
                out.write(EOT + "\n")

            except Exception as e:
                print("skip:", e)
                
    
if __name__ == "__main__":
    main()