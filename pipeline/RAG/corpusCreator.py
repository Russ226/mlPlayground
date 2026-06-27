from pathlib import Path
import subprocess
import pymupdf  
import csv



def read_pdf_or_epub(path: str):
    docs = []
    doc = pymupdf.open(path)
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            docs.append({
                "source": path,
                "page": i + 1,
                "text": text,
                "type": Path(path).suffix.lower()
            })
    doc.close()
    return docs

def read_djvu(path: str):
    result = subprocess.run(
        ["djvutxt", path],
        capture_output=True,
        text=True,
        check=True
    )
    text = result.stdout.strip()
    if not text:
        return []
    return [{
        "source": path,
        "page": None,
        "text": text,
        "type": ".djvu"
    }]

def read_document(path: str):
    ext = Path(path).suffix.lower()
    if ext in {".pdf", ".epub"}:
        return read_pdf_or_epub(path)
    elif ext == ".djvu":
        return read_djvu(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def main():

    with open('/media/russ/Shit/bookList.csv', mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        
        # header = next(reader)
        # print(f"Headers: {header}")
        
        for row in reader:
            print(row)



if __name__ == "__main__":
    main()