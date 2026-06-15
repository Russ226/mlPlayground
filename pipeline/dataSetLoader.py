import sys
import os

# Append the directory one level up
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torch.utils.data import Dataset, DataLoader

class GptDataset(Dataset):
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
    
    
def create_dataloader(input_ids, batch_size = 4, max_length = 256, stride = 128, shuffle = True, drop_last = True):
    dataset = GptDataset(input_ids, max_length, stride)
    dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, drop_last = drop_last)
    return dataloader

def loadData(content, gpt_config, createSetForLoader):
    train_ids, val_ids = createSetForLoader(content)

    print("train token count:", len(train_ids))
    print("val token count:", len(val_ids))

    if len(train_ids) <= gpt_config["context_length"]:
        raise ValueError("train_ids too short for one training sample")

    if len(val_ids) <= gpt_config["context_length"]:
        raise ValueError("val_ids too short for one validation sample")
    
    train_loader = create_dataloader(
        input_ids=train_ids,
        batch_size=gpt_config["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["stride"],
        shuffle=True,
        drop_last=True,
    )

    val_loader = create_dataloader(
        input_ids=val_ids,
        batch_size=gpt_config["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["stride"],
        shuffle=False,
        drop_last=False,
    )
    
    return train_loader, val_loader