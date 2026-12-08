import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.config import *
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from process.dataset import * 



class Predictor:
    def __init__(self,model,tokenizer,device):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device

    def predict(self,text:str | list[str]):
        is_str = isinstance(text,str)
        if is_str:
            text = [text]
        #1.编码得到模型输入
        input = self.tokenizer(text,return_tensors = 'pt',padding = True)

        #2.前向传播 
        inputs = {k:v.to(self.device) for k, v in input.items()}
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)

        #得到预测标签
        pred_ids = torch.argmax(outputs.logits,dim=-1).tolist()

        #4, 转换为label
        pred_labels = [self.model.config.id2label[id] for id in pred_ids]

        #5.判断是不是单条数据
        if is_str:
            return pred_labels[0]
        return pred_labels

def predict():
    #1.定义设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #2.加载分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    #3.加载模型
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR/'best')

    #4 创建预测器
    predictor = Predictor(model,tokenizer,device)

    text = '240ML*15养元2430六个核桃'

    print(predictor.predict(text))


if __name__ == '__main__':
    predict()
