import pandas as pd
import numpy as np
import tiktoken

from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


tokenizer = tiktoken.get_encoding("gpt2")
EOT = "<|endoftext|>"

def random_centroids(data, k):
    centroids = []
    for i in range(k):
        centroid = data.apply(lambda col: float(col.sample(n=1).iloc[0]))
        centroids.append(centroid)
    return pd.concat(centroids, axis=1)

def get_labels(data, centroids):
    distances = centroids.apply(lambda x: np.sqrt(((data - x) ** 2).sum(axis=1)))
    return distances.idxmin(axis=1)

def new_centroids(data, labels, k):
    return data.groupby(labels).mean().T

def plot_clusters(data, labels, centroids, iteration):
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    centroids_2d = pca.transform(centroids.T)
    plt.canvas.flush_events()
    plt.title(f'Iteration {iteration}')
    plt.scatter(x=data_2d[:,0], y=data_2d[:,1], c=labels)
    plt.scatter(x=centroids_2d[:,0], y=centroids_2d[:,1])
    plt.show(block=True)

def main():
    trainingPath = "D:/LLMTraining/corpus.txt"
    
    corpus_matrix = []
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
        
        split_content = [doc.strip() for doc in content.split(EOT) if doc.strip()]
        split_content.sort(key=len, reverse=True)
        max_length = len(tokenizer.encode(split_content[0]))

        for doc in split_content:
            token_ids = tokenizer.encode(doc)
            token_ids = token_ids[:max_length]
            padding_size = max_length - len(token_ids)
            token_ids.extend([0] * padding_size)
            corpus_matrix.append(token_ids)
            
        corpus_matrix = np.array(corpus_matrix, dtype=np.int32)
        print(f"courpus shape {corpus_matrix.shape}")
        
        df = pd.DataFrame(corpus_matrix)
        
        max_iterations = 100
        centroid_count = 3

        centroids = random_centroids(df, centroid_count)
        old_centroids = pd.DataFrame()
        iteration = 1

        labels = get_labels(df, centroids)
        while iteration < max_iterations and not centroids.equals(old_centroids):
            old_centroids = centroids
            
            labels = get_labels(df, centroids)
            centroids = df.sample(n=labels).T
            plot_clusters(df, labels, centroids, iteration)
            iteration += 1
            
def main2():
    trainingPath = "D:/LLMTraining/corpus.txt"
    
    corpus_matrix = []
    with open(trainingPath, 'r', encoding="utf-8") as file:
        content = file.read()
        
        split_content = [doc.strip() for doc in content.split(EOT) if doc.strip()]
        split_content.sort(key=len, reverse=True)
        max_length = len(tokenizer.encode(split_content[0]))

        for doc in split_content:
            token_ids = tokenizer.encode(doc)
            token_ids = token_ids[:max_length]
            padding_size = max_length - len(token_ids)
            token_ids.extend([0] * padding_size)
            corpus_matrix.append(token_ids)
            
        corpus_matrix = np.array(corpus_matrix, dtype=np.int32)
        print(f"courpus shape {corpus_matrix.shape}")
        
        kmeans = KMeans(n_clusters=16, random_state=0, n_init="auto").fit(corpus_matrix)
        print(kmeans.labels_)
        plt.scatter(corpus_matrix[:, 0], corpus_matrix[:, 1], s=50, cmap='viridis') # Data points

        centers = kmeans.cluster_centers_
        plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.75, marker='X')
        plt.show(block=True)
        plt.savefig("k_means1.png", dpi=200)
if __name__ == "__main__":
    main2()