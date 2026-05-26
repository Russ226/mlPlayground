#Density-Based Spatial Clustering of Applications with Noise 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


# -1: document is too isolated, unusual, or weakly represented.

# Same positive label: documents are close enough to form a topical neighborhood.

# Small cluster: likely near-duplicates or a narrow subtopic.

# Large cluster: broader recurring theme in the corpus.


EOT = "<|endoftext|>"
#for future me this corpus is unlabeled 
corpusPath = "D:/LLMTraining/corpus.txt"

def split_corpus(corpus: str):
    docs = [d.strip() for d in corpus.split(EOT)]
    docs = [d for d in docs if d]
    return docs


content= ""
with open(corpusPath, 'r', encoding="utf-8") as file:
    content = file.read()

docs = split_corpus(content)

vectorizer = TfidfVectorizer(
    stop_words="english",
    min_df=1,
    max_df=0.9,
    ngram_range=(1, 2)
)
X = vectorizer.fit_transform(docs)

dbscan = DBSCAN(
    eps=0.7,
    min_samples=2,
    metric="cosine"
)

labels = dbscan.fit_predict(X)

X2 = PCA(n_components=2).fit_transform(X.toarray())

plt.figure(figsize=(7,5))
plt.scatter(X2[:,0], X2[:,1], c=labels, cmap="tab10", s=80)
plt.title("DBSCAN on EOT-separated documents")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label="Cluster")
plt.savefig("dbscan1.png", dpi=200)

for doc, label in zip(docs, labels):
    print(label, doc[:80])