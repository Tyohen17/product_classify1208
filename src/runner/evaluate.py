import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.config import *
from transformers import AutoTokenizer,AutoModelForSequenceClassification, DataCollatorWithPadding
from process.dataset import * 
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from runner.train import Trainer

def evaluate():
    #1.定义设备
    print("start")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    #3.加载模型
    #处理标签
   
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR/'best')
    model.to(device)
    #4.定义训练器
    #获取数据集
    test_dataset = get_dataset(ds_type = "test")

    #定义数据整理器
    collator = DataCollatorWithPadding(
        tokenizer = tokenizer,
        padding = True
    )
    #定义计算指标函数
    def computer_metrics(predictions,labels) -> dict:
        accuracy = accuracy_score(labels,predictions)
        precistion = precision_score(labels,predictions,average='weighted')
        recall = recall_score(labels,predictions,average='weighted')
        f1 = f1_score(labels,predictions,average='weighted')
        return{'acc':accuracy,'precistion':precistion,'recall':recall,'f1':f1}


    trianer = Trainer(
        model = model,
        train_dataset= None,
        valid_dataset= test_dataset,
        collator= collator,
        computer_metrics= computer_metrics,
        device = device,
       
    )

    #开始训练
    metrics = trianer.evaluate()
    print(f"评估结果{metrics}")

if __name__ == "__main__":
    evaluate()