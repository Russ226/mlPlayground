import models
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from textTokenizerDAL import TextTokenizerDAL, CacheDAL

config_path = "C:/Users/russ2/Desktop/config.json"
config = {}
with open(config_path) as f:
        config = json.load(f)

dal = TextTokenizerDAL(config)
cdal = CacheDAL(config)
MAX_ID = 16581375
EOF = 16581376
emb_dim = 256
context_length = 128
bookIds = [1,2,3,4]

#shit
remappedTokensIds = {}
DbTokenIdLookup = {}


class GptDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    def __len__(self): #C
        return len(self.input_ids)
    def __getitem__(self, idx): #D
        return self.input_ids[idx], self.target_ids[idx]

class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, emb_dim, context_length):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)

    def forward(self, input_ids):
        B, T = input_ids.shape
        tok = self.token_emb(input_ids)
        pos = self.pos_emb(torch.arange(T, device=input_ids.device))
        return tok + pos
    
class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))
    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        context_vec = attn_weights @ values
        return context_vec
    
class CausalSelfAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout) # New
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1)) # New

    def forward(self, x):
        b, n_tokens, d_in = x.shape # New batch dimension b
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2) # Changed transpose
        attn_scores.masked_fill_(  # New, _ ops are in-place
            self.mask.bool()[:n_tokens, :n_tokens], -torch.inf) 
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights) # New

        context_vec = attn_weights @ values
        return context_vec


class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [CausalSelfAttention(d_in, d_out, context_length, dropout, qkv_bias) 
             for _ in range(num_heads)]
        )
        self.out_proj = nn.Linear(d_out*num_heads, d_out*num_heads)

    def forward(self, x):
        context_vec = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.out_proj(context_vec)
#store all heads inside one tensor, shuffle dimensions so math lines up, then unshuffle and merge
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x) # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim) 
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head
        
        # Original mask truncated to the number of tokens and converted to boolean
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2) 
        
        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec) # optional projection

        return context_vec
    
    
def create_dataloader_v1(input_ids, batch_size = 4, max_length = 256, stride = 128, shuffle = True, drop_last = True):
    dataset = GptDatasetV1(input_ids, max_length, stride)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, drop_last = drop_last)
    return dataloader


def remapVocabIds():
    all_vocabs = cdal.getAllVocabs()

    if all_vocabs is not None:
        l = len(all_vocabs)
        
        for i in range(0, l):
            remappedTokensIds[i] = all_vocabs[i]
            DbTokenIdLookup[all_vocabs[i].id] = i
 
def decodeStream(s):
    ret_item = []
    
    for id in s:
        v = remappedTokensIds[id]
        
        if v is not None:        
            for w in v:
                ret_item.append(w.word)
    
    return ret_item

#fucked up on the token ids so I'm remap in the clean stage

def getBookToken(bookid):
    book_tokens = dal.getAllVocabBook(bookid)
    if book_tokens is not None:
        remapped_tokens = []
        for b in book_tokens:
            remapped_tokens.append(DbTokenIdLookup[b])
        remapped_tokens.append(DbTokenIdLookup[EOF])
        return remapped_tokens
    return []

def createCorpus():
    corpus = []
    
    for id in bookIds:
        # print(id)
        book = getBookToken(id)
        corpus = corpus + book
    
    return corpus

def genInputTargetPairs(sampleSize, corpus):
    sample = corpus[:sampleSize]
    context_size = 4
    
    x = sample[:context_size]
    y = sample[1:context_size+1]
    
    for i in range(1, context_size+1):
        context = sample[:i]
        desired = [sample[i]]
        
        print(decodeStream(context), "-------->", decodeStream(desired))
        
#embedding plus simple attention exmaple from chapter 3
def atten():
    remapVocabIds()
    corpus = createCorpus()
    #genInputTargetPairs(50, corpus)
    
    dl = create_dataloader_v1(corpus, batch_size= 1, max_length=4, stride=1, shuffle=False)
    data_iter = iter(dl)
    first_batch = next(data_iter)
    print(first_batch)
    embedder = InputEmbedding(len(DbTokenIdLookup) + 1, emb_dim, context_length)
    
    for input_ids, target_ids in dl:
        x = embedder(input_ids)
        print("input_ids shape:", input_ids.shape)   # (B, T)
        print("target_ids shape:", target_ids.shape) # (B, T)
        print("embedded shape:", x.shape)            # (B, T, emb_dim)
        attn_scores = x[0] @ x[0].T
        # print(attn_scores)
        # attn_scores = torch.empty(x[0].shape[0], x[0].shape[0])
        # for i, x_i in enumerate(x[0]):
        #     for j, x_j in enumerate(x[0]):
        #         attn_scores[i, j] = torch.dot(x_i, x_j)
        print(attn_scores)
        d_k = x[0].shape[1]
        attn_weights = torch.softmax(attn_scores / (d_k ** 0.5), dim=1)
        print(attn_weights)
        #print("All row sums:", attn_weights.sum(dim=1))
        all_context_vec = attn_weights @ x[0]
        print(all_context_vec)
        break       
             
def main():
    remapVocabIds()
    corpus = createCorpus()

    dl = create_dataloader_v1(corpus, batch_size= 1, max_length=4, stride=1, shuffle=False)
    embedder = InputEmbedding(len(DbTokenIdLookup) + 1, emb_dim, context_length)
    
    for input_ids, target_ids in dl:
        x = embedder(input_ids)   # (1, T, D)
        x0 = x[0]                 # (T, D)

        d_in = x0.shape[1]
        d_out = 2

        attn = MultiHeadAttention(d_in, d_out, x.shape[1], 0.0, 2)
        out = attn(x)
        print("x shape:", x.shape)
        print("mha output shape:", out.shape)
        break
    
    
if __name__ == "__main__":
    main()