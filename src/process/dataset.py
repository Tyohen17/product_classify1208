import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.config import *
from transformers import AutoTokenizer,DataCollatorWithPadding
from torch.utils.data import DataLoader
from datasets import  load_from_disk

def get_dataset(ds_type = "train"):
    #加载数据集、
    path = str(PROCESSED_DATA_DIR / ds_type)
    dataset = load_from_disk(path)
    return dataset

def get_dataloader(tokenizer,ds_type = "train"):
    dataset = get_dataset(ds_type)
    
    #设置Tensor格式
    dataset.set_format(type = 'torch')
    
    #定义数据整理器
    collator = DataCollatorWithPadding(
        tokenizer = tokenizer,
        padding = True
    )
    #定义数据集
    dataloder = DataLoader(
        dataset = dataset,
        batch_size = BATCH_SIZE,
        shuffle = True,
        collate_fn = collator
    )
    return dataloder

if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataloader = get_dataloader(tokenizer)
    for batch in dataloader:
        for k,v in batch.items():
            print(k,'-》',v.shape)
            print(k,'-》',v)
        break