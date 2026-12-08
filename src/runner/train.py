import sys
from pathlib import Path
from datetime import datetime
import torch

from tqdm import tqdm
sys.path.append(str(Path(__file__).resolve().parent.parent))
from torch.optim import AdamW
from torch.utils.data import DataLoader
from config.config import *
from transformers import AutoTokenizer,AutoModelForSequenceClassification, DataCollatorWithPadding
from process.dataset import * 
from dataclasses import dataclass
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

#定义训练配置类
@dataclass
class TrainConfig:
    epochs : int = EPOCHS
    batch_size : int = BATCH_SIZE
    learning_rate : float = LEARNING_RATE
    save_steps : int = SAVE_STEPS

    out_dir : str = MODEL_DIR
    log_dir : str = LOGS_DIR

    early_stop_patience : int = EARLY_STOP_PATIENCE
    early_stop_metric : str = 'loss'

    use_amp : bool = False
    
#定义训练工具类
class Trainer:
    #初始化
    def __init__(self,model,train_dataset,valid_dataset,collator,computer_metrics,device,config = TrainConfig()): 
      self.model = model.to(device)
      self.train_dataset = train_dataset
      self.computer_metrics = computer_metrics
      self.valid_dataset = valid_dataset
      self.device = device
      self.config = config
      self.collator = collator
      
      #定义优化器
      self.optimizer = AdamW(model.parameters(),lr =config.learning_rate)

      #定义写入TensorBoard的日志
      self.writer = SummaryWriter(str(Path(config.log_dir) / datetime.now().strftime('%Y%m%d-%H%M%S')))

      #定义全局变量
      self.step = 0
      self.early_stop_best_score = -float('inf')
      self.early_stop_counter = 0

      #定义amp梯度缩放器
      self.scaler = torch.amp.GradScaler(device=device,enabled=config.use_amp)

      #定义检查点路径
      self.checkpoint_path = Path(self.config.out_dir)/"last"/"checkpoint.pt"
      

    #定义内部方法，获得数据加载器
    def _get_dataloader(self,dataset):
        #设置Tensor格式
        dataset.set_format(type = 'torch')
        
        #定义数据集
        dataloader = DataLoader(
            dataset,
            batch_size = self.config.batch_size,
            shuffle = True,
            collate_fn = self.collator
        )
        return dataloader

    def _train_one_step(self,inputs):
        self.model.train()
        inputs = {k : v.to(self.device) for k,v in inputs.items()}
        #前向传播
        with torch.autocast(device_type=self.device.type,
                            dtype=torch.float16,
                            enabled=self.config.use_amp
                            ):
            outputs = self.model(**inputs)
        #反向传播
        self.scaler.scale(outputs.loss).backward()
        #更新参数
        self.scaler.step(self.optimizer)  

        #梯度清零
        self.scaler.update()
        self.optimizer.zero_grad()


        return outputs.loss.item()

    def _should_early_stop(self,metrics):
        #取出判定早停的指标
        metric = metrics[self.config.early_stop_metric]
        #转化为评分
        scoer = -metric if self.config.early_stop_metric == 'loss' else metric
        #要是评分超过历史最高，保存模型
        if scoer > self.early_stop_best_score:
            self.early_stop_best_score = scoer
            self.early_stop_counter = 0

            tqdm.write("保存最佳模型")
            self.model.save_pretrained(Path(self.config.out_dir)/"best")
            return False
        else:
            self.early_stop_counter +=1
            if self.early_stop_counter >= self.config.early_stop_patience:
                return True
            else:
                return False

    #保存检查点
    def _save_checkpoint(self):
        checkpoint = {
            'model' : self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scaler': self.scaler.state_dict(),
            'step': self.step,
            'early_stop_best_score': self.early_stop_best_score,
            'early_stop_counter': self.early_stop_counter,
        }
        tqdm.write('保存检查点')
        torch.save(checkpoint,self.checkpoint_path)

            #加载检查点
    def _load_checkpoint(self):
        if self.checkpoint_path.exists():
            print("检查点存在")
            checkpoint = torch.load(self.checkpoint_path)

            self.model.load_state_dict(checkpoint['model'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.scaler.load_state_dict(checkpoint['scaler'])

            self.step = checkpoint['step']
            self.early_stop_counter = checkpoint['early_stop_counter']
            self.early_stop_best_score = checkpoint['early_stop_best_score']
        else:
            print('没有检查点，从头开始')
            
    #核心方法
    def train(self):

        self._load_checkpoint()
        #获得数据加载器
        dataloader = self._get_dataloader(self.train_dataset) 

        #循环迭代
        for epoch in range(self.config.epochs):
            for inputs in tqdm(dataloader,desc=f"[训练：Epoch{epoch + 1}]"):
                this_loss = self._train_one_step(inputs)
                self.step += 1
                #判断是否达到50次，模型和日志保存
                if self.step % self.config.save_steps == 0:
                    #保存日志
                    tqdm.write(f"[训练：Epoch{epoch + 1}] Step {self.step} Loss: {this_loss:.4f}")
                    self.writer.add_scalar('loss',this_loss,self.step)
                    #进行验证，得到评估指标
                    metrics = self.evaluate()
                    metrics_str = '|'.join([f'{k}:{v:.4f}'for k, v in metrics.items()])
                    tqdm.write(f"[Evaluate]{metrics_str}")

                    #早停
                    if self._should_early_stop(metrics):
                        tqdm.write("早停")
                        
                        return

                    #定期保存检查点
                    self._save_checkpoint()

                    #判断是否保存模型
                    # if metrics['loss'] < self.min_loss:
                    #     self.min_loss = metrics['loss']
                    #     #保存模型
                    #     tqdm.write("保存模型")
                    #     self.model.save_pretrained(self.config.out_dir)

    #验证方法
    def evaluate(self) -> dict:
        #获得数据加载器
        dataloader = self._get_dataloader(self.valid_dataset)
        self.model.eval()
        #记录总损失，用于计算指标1，验证集平均损失
        total_loss = 0.0
        #记录所有数据的预测标签和真实值，用于计算指标2，验证集准确率、精确率、召回率和F1值
        predictions = []
        labels = []

        #遍历验证集
        with torch.no_grad():
            for inputs in tqdm(dataloader,desc="[验证]"):
                inputs = {k : v.to(self.device) for k,v in inputs.items()}
                #前向传播
                outputs = self.model(**inputs)
                #获取损失
                total_loss += outputs.loss.item()
                #添加预测结果到列表
                this_prediction = torch.argmax(outputs.logits,dim=-1)
                predictions.extend(this_prediction.tolist())
                #获取真实标签列表
                this_lables = inputs['labels']
                labels.extend(this_lables.tolist())

        #计算pinggu指标
        #指标一
        loss = total_loss/len(dataloader)
        #指标二 其他   
        metrics = self.computer_metrics(predictions,labels)

        return {'loss':loss,**metrics}

def train():
    #1.定义设备
    print("start")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    #3.加载模型
    #处理标签
    with open(MODEL_DIR / LABELS_FILE,'r',encoding='utf-8') as f:
        all_labels = f.read().splitlines()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(all_labels),
        id2label = {i:label for i,label in enumerate(all_labels)},
        label2id = {label:i for i,label in enumerate(all_labels)}
    )
    model.to(device)
    #4.定义训练器
    #获取数据集
    train_dataset = get_dataset(ds_type = "train")
    valid_dataset = get_dataset(ds_type = "valid")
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
        train_dataset= train_dataset,
        valid_dataset= valid_dataset,
        collator= collator,
        computer_metrics= computer_metrics,
        device = device,
        config= TrainConfig()
    )

    #开始训练
    trianer.train()

if __name__ == '__main__':
    train()

