import numpy as np
import tiktoken
from sklearn.feature_extraction.text import TfidfVectorizer

tokenizer = tiktoken.get_encoding("gpt2")
trainingPath = "D:/LLMTraining/corpus.txt"
EOT = "<|endoftext|>"

def createCorpus():
    corpus_matrix = []
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
        
        split_content = [doc.strip() for doc in content.split(EOT) if doc.strip()]
        vectorizer = TfidfVectorizer(stop_words='english')

        idfvec = vectorizer.fit_transform(split_content)
        feature_names = vectorizer.get_feature_names_out()

        print("Number of documents:", len(split_content))
        print("TF-IDF Matrix Shape:", idfvec.shape)

        
    return idfvec, feature_names

def getTopN(idfvec, feature_names, top_n):
    top_n = 20
    doc_top_terms = {}
    for doc_idx, row in enumerate(idfvec):
        row_array = row.toarray().flatten()
        top_indices = row_array.argsort()[::-1][:top_n]
        top_terms = [(feature_names[i], row_array[i]) for i in top_indices if row_array[i] > 0]
        
        doc_top_terms[doc_idx] = top_terms
        print(f"\nDocument {doc_idx} top keywords:")
        for term, score in top_terms:
            print(f"  {term}: {score:.4f}")
    
    return doc_top_terms        
        
