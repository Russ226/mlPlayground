import numpy as np
import tiktoken
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

trainingPath = "D:/LLMTraining/corpus.txt"
EOT = "<|endoftext|>"
TOP_N = 20

def createCorpus():
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
        
        split_content = [doc.strip() for doc in content.split(EOT) if doc.strip()]
        vectorizer = TfidfVectorizer(stop_words='english')

        idfvec = vectorizer.fit_transform(split_content)
        feature_names = vectorizer.get_feature_names_out()

        print("Number of documents:", len(split_content))
        print("TF-IDF Matrix Shape:", idfvec.shape)

        return idfvec, feature_names
    return None, None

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
        

def cosine_similairy(idfvec):
    sim_matrix = cosine_similarity(idfvec)

    print("\nCosine Similarity Matrix:")
    print(sim_matrix)

    print("\nMost similar document pairs:")
    n_docs = sim_matrix.shape[0]
    for i in range(n_docs):
        for j in range(i + 1, n_docs):
            print(f"Doc {i} <-> Doc {j}: {sim_matrix[i, j]:.4f}")
    
    return sim_matrix

def main():
    idfvec, feature_names = createCorpus()
    getTopN(idfvec, feature_names, TOP_N)
    cosine_similairy(idfvec)


if __name__ == "__main__":
    main()