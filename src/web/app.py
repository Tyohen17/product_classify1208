import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.config import *
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from process.dataset import * 
from fastapi import FastAPI
from web.schema import Item
from web.schema import Result
import uvicorn
from runner.predict import Predictor

app = FastAPI()

#1.定义设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#2.加载分词器
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

#3.加载模型
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR/'best')

#定义预测器
predictor = Predictor(model,tokenizer,device)


@app.post('/predict')
def predict(item: Item):
    category = predictor.predict(item.name)
    return Result(category=category)


def run_app():
    uvicorn.run(app,host='0.0.0.0',port=8000)

if __name__ == '__main__':
    run_app()