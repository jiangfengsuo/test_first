import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pandas as pd
import re
from torch.utils.data import Dataset, DataLoader
from transformers import  get_scheduler
import torch.nn as nn

# 1. 读取数据集（替换为你的文件路径）
train_df = pd.read_csv("/home/user_home/jiangfeng/project/data/train.csv")
val_df = pd.read_csv("/home/user_home/jiangfeng/project/data/dev.csv")  # 验证集（用于监控过拟合）

# 2. 定义数据集类（含文本预处理）
class TextClassificationDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=128):
        self.texts = df["sentence"].tolist()
        self.labels = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length  # BERT 支持最大 512，可根据数据长度调整

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        # 基础预处理（根据任务需求添加，如去特殊符号，但保留与预训练一致的格式）
        text = re.sub(r"[^\w\s]", " ", text)  # 简单去标点（可选）
        text = text.lower()  # uncased 版本需小写（与预训练一致）

        # 分词编码（转换为模型输入格式）
        encoding = self.tokenizer(
            text,
            padding="max_length",  # 补全到 max_length
            truncation=True,       # 超长截断
            max_length=self.max_length,
            return_tensors="pt"    # 返回 PyTorch 张量
        )

        # 去除 batch 维度，返回单样本数据
        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()
        label = torch.tensor(self.labels[idx], dtype=torch.long)  # 分类标签用长整型

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": label
        }

# 本地模型目录（替换为你的路径）
local_model_dir = "/home/user_home/huggingface_hub/BERT1"

# 1. 加载分词器（复用预训练时的文本处理逻辑）
tokenizer = BertTokenizer.from_pretrained(local_model_dir)
print("✅ 本地分词器加载完成")

# 2. 加载模型（指定分类任务输出层，num_labels 需与你的任务一致）
# 若目标是二分类，num_labels=2；多分类则设为类别数
model = BertForSequenceClassification.from_pretrained(
    local_model_dir,
    num_labels=2,  # 二分类任务
    ignore_mismatched_sizes=True  # 允许预训练模型无任务头，自动适配新输出层
)
print("✅ 本地模型加载完成（输出层已适配二分类）")

# 确认设备（优先用 GPU，无 GPU 则用 CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
# print(f"使用设备：{device}")


# 3. 创建 DataLoader（批量加载数据，加速训练）
batch_size = 32  # 根据 GPU 显存调整（16/32 较常用）

train_dataset = TextClassificationDataset(train_df, tokenizer)
val_dataset = TextClassificationDataset(val_df, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # 训练集打乱
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)    # 验证集不打乱

# 1. 损失函数（二分类用交叉熵损失）
criterion = nn.CrossEntropyLoss()

# 2. 优化器（用 AdamW，BERT 微调推荐）
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5,          # 学习率（BERT 微调常用 2e-5 ~ 5e-5，较小的学习率避免破坏预训练特征）
    weight_decay=0.01 # 权重衰减，减少过拟合
)

# 3. 学习率调度器（线性衰减，稳定训练）
num_epochs = 5  # 微调轮次（数据量小则 3~5 轮，避免过拟合）
num_training_steps = num_epochs * len(train_loader)

lr_scheduler = get_scheduler(
    "linear",          # 线性衰减策略
    optimizer=optimizer,
    num_warmup_steps=0,  # 无预热（数据量小时无需预热）
    num_training_steps=num_training_steps
)


# 1. 训练一轮的函数（仅用torch）
def train_epoch(model, dataloader, criterion, optimizer, scheduler, device):
    model.train()  # 训练模式（启用 dropout）
    total_loss = 0.0
    correct_preds = 0  # 正确预测的样本数
    total_samples = 0  # 总样本数

    for batch in dataloader:
        # 加载数据到设备（GPU/CPU）
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        batch_size = labels.size(0)  # 当前批次样本数
        total_samples += batch_size

        # 前向传播（模型预测）
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # 输出 logits，形状 (batch_size, num_labels)

        # 计算损失
        loss = criterion(logits, labels)
        total_loss += loss.item() * batch_size  # 乘以批次大小，后续求平均

        # 反向传播（更新参数）
        loss.backward()
        optimizer.step()
        scheduler.step()  # 调整学习率
        optimizer.zero_grad()  # 清空梯度

        # 计算准确率（用torch原生函数）
        preds = torch.argmax(logits, dim=1)  # 取概率最大的类别（形状与labels一致）
        correct_preds += torch.sum(preds == labels).item()  # 统计正确预测数

    # 计算平均损失和准确率
    avg_loss = total_loss / total_samples  # 总损失 / 总样本数
    accuracy = correct_preds / total_samples  # 正确数 / 总样本数
    return avg_loss, accuracy

# 2. 验证一轮的函数（仅用torch，无梯度计算）
def eval_epoch(model, dataloader, criterion, device):
    model.eval()  # 评估模式（禁用 dropout）
    total_loss = 0.0
    correct_preds = 0
    total_samples = 0

    with torch.no_grad():  # 禁用梯度计算
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            batch_size = labels.size(0)
            total_samples += batch_size

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)
            total_loss += loss.item() * batch_size

            # 计算准确率
            preds = torch.argmax(logits, dim=1)
            correct_preds += torch.sum(preds == labels).item()

    avg_loss = total_loss / total_samples
    accuracy = correct_preds / total_samples
    return avg_loss, accuracy

# 3. 开始微调训练（代码逻辑不变）
best_val_acc = 0.0  # 保存验证集准确率最高的模型

for epoch in range(num_epochs):
    # 训练
    train_loss, train_acc = train_epoch(
        model, train_loader, criterion, optimizer, lr_scheduler, device
    )
    # 验证
    val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)

    # 打印训练日志
    print(f"\nEpoch {epoch+1}/{num_epochs}")
    print(f"训练集：损失={train_loss:.4f}，准确率={train_acc:.4f}")
    print(f"验证集：损失={val_loss:.4f}，准确率={val_acc:.4f}")

    # 保存最优模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "./bert_best_bert_finetuned.pth")
        print(f"✅ 保存最优模型（验证集准确率={best_val_acc:.4f}）")

def predict(text, model, tokenizer, device):
    model.eval()
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits
        pred_label = torch.argmax(logits, dim=1).item()  # 预测类别
    return pred_label

# 测试示例
test_text = "This is the best experience ever!"
pred = predict(test_text, model, tokenizer, device)
print(f"\n测试文本：{test_text}")
print(f"预测标签：{pred}（1=正面，0=负面）")
    
# import os
# # 打印当前工作目录
# print("当前脚本的工作目录：", os.getcwd())