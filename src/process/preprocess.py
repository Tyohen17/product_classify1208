import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from datasets import ClassLabel, load_dataset
from transformers import AutoTokenizer
from config.config import *

def preprocess():
    print('数据预处理')
    #1. 加载数据集
    dataset_dict = load_dataset('csv',data_files={
        'train':str(RAW_DATA_DIR / TRAIN_DATA_FILE),
        'valid':str(RAW_DATA_DIR / VALID_DATA_FILE),
        'test':str(RAW_DATA_DIR / TEST_DATA_FILE)
    }, delimiter='\t')
    # print(dataset_dict)
    # print('========')
    # print(type(dataset_dict["train"]))
    # print(type(dataset_dict["train"][0]))
    # print('========')
    # print(dataset_dict["train"])
    # print(dataset_dict["train"][0])
    dataset_dict = dataset_dict.filter(lambda x: x['text_a'] is not None and x['label'] is not None)
     #2. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    #3.处理编码标签
    #3.1获取所有标签
    all_labels = sorted(set(dataset_dict['train']['label']))
    print(all_labels)
    #3.2将标签列表保存成文件
    with open(MODEL_DIR / LABELS_FILE,'w',encoding='utf-8') as f:
        f.write('\n'.join(all_labels))
    #3.3将label转化classlabel
    class_label = ClassLabel(names=all_labels)
    dataset_dict = dataset_dict.cast_column('label',class_label)

    #4. 定义分词函数
    def batch_encode(batch):
        inputs = tokenizer(batch['text_a'],truncation = True)
        inputs['labels'] = batch['label']
        return inputs
    dataset_dict = dataset_dict.map(batch_encode,batched=True,remove_columns=['text_a','label'])
    print(dataset_dict['train'][0:3])

    #5. 保存处理后的数据集
    dataset_dict.save_to_disk(PROCESSED_DATA_DIR)
if __name__ == '__main__':
    preprocess()
    