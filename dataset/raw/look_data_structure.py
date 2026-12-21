import torch
from datasets import load_dataset

dataset = load_dataset("parquet", data_files="./dataset/raw/train.parquet")

print(dataset)

for i in range(3):
    print(dataset['train']['translation'][i])