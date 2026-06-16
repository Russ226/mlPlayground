import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from constants import tokenizer

GPT_CONFIG = {
        "vocab_size": tokenizer.n_vocab,
        "context_length": 128,
        "emb_dim": 256,
        "n_heads": 4,
        "n_layers": 6,
        "drop_rate": 0.1,
        "qkv_bias": False,
        "latent_dim": 128,
        "batch_size": 128,
        "stride": 128
    }

GPT_CONFIG_100M = {
    "vocab_size": tokenizer.n_vocab,
    "context_length": 256,
    "emb_dim": 640,
    "n_heads": 8,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "latent_dim": 1024,
    "batch_size": 128,
    "stride": 128,
}

GPT_CONFIG_100M_S = {
    "vocab_size": tokenizer.n_vocab,
    "context_length": 256,
    "emb_dim": 640,
    "n_heads": 8,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "latent_dim": 1024,
    "batch_size": 32,
    "stride": 128,
}

GPT_CONFIG_150M = {
    "vocab_size": tokenizer.n_vocab,
    "context_length": 256,
    "emb_dim": 640,
    "n_heads": 8,
    "n_layers": 16,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "latent_dim": 2048,
    "batch_size": 128,
    "stride": 128,
}
