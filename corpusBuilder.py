import re, pymupdf, json, os
from datetime import datetime
import multiprocessing as mp
from itertools import chain

CORPUS_NAME = "corpus.txt"
EOT = "<|endoftext|>"
CONFIG_PATH = "C:/Users/russ2/Desktop/config.json"
CORPUS_LOC = "D:/LLMTraining"

def extractWords(pathName):
    words = [] 
    with pymupdf.open(pathName) as doc:
        for page in doc:
            for word in page.get_text_words():
                # got this off ai to remove some random junk hopefully it works
                text = re.sub(r'\s+', ' ', word[4])                 # collapse whitespace
                text = re.sub(r'�', '', text)                      # drop replacement char
                text = re.sub(r'(?<=\w)-\s+(?=\w)', '', text)       # fix split hyphenation
                text = re.sub(r'\b\d+\b', ' ', text)                # maybe remove page-number-like tokens
                text = re.sub(r'[•◦▪■·]+', ' ', text)               # remove bullets
                text = re.sub(r'\.{3,}', ' ', text)                 # remove dot leaders
                text = re.sub(r'\s+([.,;:!?])', r'\1', text)        # fix space before punctuation
                text = re.sub(r'\s{2,}', ' ', text).strip()         # final cleanup
                words.append(text)
        words.append(EOT)
     
    return words

def processBooks(bookPaths):
    with mp.Pool(processes=os.cpu_count()) as pool:
        result_lists = pool.map(extractWords, bookPaths)
    corpus = list(chain.from_iterable(result_lists))
    return corpus


def main():
    bookDir = "D:/des_books"
    
    bookPaths = [
        os.path.abspath(os.path.join(bookDir, name))
        for name in os.listdir(bookDir)
        if name.lower().endswith(".pdf")
    ]
    
    corpus = processBooks(bookPaths)
    with open(os.path.join(CORPUS_LOC, CORPUS_NAME), "w", encoding="utf-8") as f:
        f.write(" ".join(corpus))
    
if __name__ == "__main__":
    main()
    
    
    

