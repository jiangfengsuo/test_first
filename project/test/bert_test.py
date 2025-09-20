import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd
import re
import os
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from sklearn.metrics import f1_score
from datetime import datetime

# 1. 定义数据集类（保持与训练时一致的预处理）
class TextClassificationDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=128):
        self.texts = df["sentence"].tolist()
        self.labels = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        text = re.sub(r"[^\w\s]", " ", text)
        text = text.lower()

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": label
        }

# 2. 评估函数（计算损失、准确率和F1）
def evaluate(model, dataloader, criterion, device):
    model.eval()  # 切换到评估模式
    total_loss = 0.0
    correct_preds = 0
    total_samples = 0
    all_preds = []  # 存储所有预测结果
    all_labels = []  # 存储所有真实标签

    with torch.no_grad():  # 禁用梯度计算
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            batch_size = labels.size(0)
            total_samples += batch_size

            # 模型预测
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # 计算损失
            loss = criterion(logits, labels)
            total_loss += loss.item() * batch_size

            # 计算准确率
            preds = torch.argmax(logits, dim=1)
            correct_preds += torch.sum(preds == labels).item()
            
            # 收集预测结果和真实标签（用于计算F1）
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算评估指标
    avg_loss = total_loss / total_samples
    accuracy = correct_preds / total_samples
    f1 = f1_score(all_labels, all_preds, average='binary')  # 二分类用binary
    
    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "f1": f1,
        "total_samples": total_samples,
        "preds": all_preds,
        "labels": all_labels
    }

# 3. 主测试函数
def test_only():
    # 配置参数
    TEST_PATH = "/home/user_home/jiangfeng/project/data/test.csv"  # 测试集路径
    MODEL_PATH = "./bert_best_bert_finetuned.pth"  # 已训练好的模型权重
    local_model_dir = "/home/user_home/huggingface_hub/BERT1"  # 基础模型目录（用于加载结构）
    RESULT_PATH = "/home/user_home/jiangfeng/project/result/bert_test_only_results.txt"  # 结果保存路径
    MAX_LENGTH = 128
    BATCH_SIZE = 32
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    # 加载测试数据
    print("加载测试数据...")
    test_df = pd.read_csv(TEST_PATH)
    print(f"测试集样本数量：{len(test_df)}")

    # 加载分词器和模型结构
    print("加载分词器和模型...")
    tokenizer = BertTokenizer.from_pretrained(local_model_dir)
    
    # 加载模型结构
    model = BertForSequenceClassification.from_pretrained(
        local_model_dir,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    
    # 加载训练好的权重
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    print("模型权重加载完成")

    # 创建测试集数据加载器
    test_dataset = TextClassificationDataset(test_df, tokenizer, max_length=MAX_LENGTH)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    # 在测试集上评估
    print("开始在测试集上评估...")
    results = evaluate(model, test_loader, criterion, device)

    # 打印评估结果
    print("\n测试集评估结果：")
    print(f"样本数量: {results['total_samples']}")
    print(f"损失: {results['loss']:.4f}")
    print(f"准确率: {results['accuracy']:.4f}")
    print(f"F1分数: {results['f1']:.4f}")

    # 保存结果到文件
    with open(RESULT_PATH, 'w', encoding='utf-8') as f:
        f.write("BERT模型测试集评估结果\n")
        f.write(f"测试集样本数: {results['total_samples']}\n")
        f.write(f"准确率: {results['accuracy']:.4f}\n")
        f.write(f"F1分数: {results['f1']:.4f}\n")
 

    print(f"\n评估结果已保存至: {os.path.abspath(RESULT_PATH)}")


