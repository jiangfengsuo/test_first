import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import pandas as pd

# 1. 配置8位量化（关键：降低显存占用）
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,  # 启用8位量化（4位用load_in_4bit=True，需调整其他参数）
    bnb_8bit_use_double_quant=True,  # 双量化：进一步减少显存
    bnb_8bit_quant_type="nf4",  # 量化类型（NF4更适合大模型）
    bnb_8bit_compute_dtype=torch.bfloat16  # 计算精度（兼容GPU）
)

# 本地模型目录（替换为你的路径）
local_model_dir = "/home/user_home/huggingface_hub/huggingface_data/Meta-Llama-3.1-8B-Instruct"


# 3. 加载分词器（Llama用SentencePiece词表，需指定padding_side="right"避免生成错误）
tokenizer = AutoTokenizer.from_pretrained(
    local_model_dir,
    padding_side="right",  # 右填充（Llama默认左填充，生成时需右填充）
    trust_remote_code=True,  # 允许加载远程配置（Llama-3需此参数）
    local_files_only=True  # 关键参数：禁用HF仓库解析，仅读本地文件
)
tokenizer.pad_token = tokenizer.eos_token  # 用EOS token作为PAD token（Llama原生无PAD）
print("✅ 本地分词器加载完成")

# 4. 加载本地模型（启用量化，适配LoRA）
model = AutoModelForCausalLM.from_pretrained(
    local_model_dir,
    quantization_config=bnb_config,
    device_map="auto",  # 自动分配设备（优先GPU，剩余放CPU）
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,  # 模型精度（bfloat16适合大模型，显存占用低于float32）
)
print("✅ 本地模型加载完成")


# 5. 准备模型用于LoRA训练（冻结原模型参数，仅训练LoRA层）
model = prepare_model_for_kbit_training(model)  # 处理量化模型的梯度计算


# 确认设备（优先用 GPU，无 GPU 则用 CPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# LoRA配置（根据任务调整，8B模型推荐参数）
lora_config = LoraConfig(
    r=8,  # 低秩矩阵的秩（越大参数越多，推荐8~64）
    lora_alpha=32,  # 缩放因子（通常为r的2~4倍，控制LoRA权重贡献）
    target_modules=["q_proj", "v_proj"],  # 目标层（Llama-3的注意力Q/V投影层，效果最佳）
    lora_dropout=0.05,  # Dropout比例（防止过拟合）
    bias="none",  # 不训练偏置参数
    task_type="CAUSAL_LM"  # 任务类型：因果语言模型（生成任务）
)


# 给模型添加LoRA适配器（仅LoRA层可训练，原模型参数冻结）
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # 打印可训练参数比例（8B模型用r=8时约0.1%）


# 读取原始CSV数据
df = pd.read_csv("/home/user_home/jiangfeng/project/data/train.csv")  # 列名：sentence, label
df_dev = pd.read_csv("/home/user_home/jiangfeng/project/data/dev.csv")  # 列名：sentence, label
# 确认标签映射（根据你的任务定义，此处示例 0=负面，1=正面）
label_map = {0: "negative", 1: "positive"}

# 查看数据预览
print("原始数据预览：")
# print(df_dev.head())
print(f"\n数据总量：{len(df)}")
print(f"\n数据总量：{len(df_dev)}")


def format_for_llama(row):
    """
    将单条“句子-标签”数据转换为Llama指令格式
    row: DataFrame的单行数据（含sentence和label列）
    返回：格式化后的文本字符串
    """
    # 1. 指令：明确任务目标和输出格式（让模型知道要做什么）
    instruction = (
        "Task: Determine the sentiment tendency (positive or negative) of the following sentence."
        "Output requirement: First state the sentiment tendency, then provide the label (label definition: 0 = negative, 1 = positive). No additional explanation is needed."
    )
    
    # 2. 输入：原始句子（去除多余引号，避免格式干扰）
    input_text = row["sentence"].strip().strip('"')  # 处理原始数据中的引号
    
    # 3. 输出：结合标签的自然语言结果（让模型学习“句子→标签”的映射）
    label = row["label"]
    sentiment = label_map[label]
    output_text = f"情感倾向：{sentiment}，标签：{label}"
    
    # 4. 套用Llama-3官方指令模板（关键！必须严格遵循，否则模型无法理解）
    # 模板格式：<|begin_of_text|><|start_header_id|>user<|end_header_id|>指令+输入<|start_header_id|>assistant<|end_header_id|>输出<|end_of_text|>
    formatted_text = (
        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{instruction}\n输入句子：{input_text}\n"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{output_text}<|end_of_text|>"
    )
    
    return formatted_text

# 对所有数据应用格式化
df["formatted_text"] = df.apply(format_for_llama, axis=1)
df_dev["formatted_text"] = df_dev.apply(format_for_llama, axis=1)

# # 查看转换后的数据
# print("\n转换后的数据预览：")
# print(df_dev["formatted_text"].iloc[0])  # 打印第一条格式化结果



# 新增：数据集类与DataLoader
class LlamaDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=512):
        self.texts = df["formatted_text"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        # 分词并转换为模型输入格式
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        # 去除batch维度
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        # 因果语言模型：标签=输入ID（预测下一个token）
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

# 创建训练集和验证集的Dataset
max_length = 512  # 根据数据长度调整（Llama最大支持8192）
train_dataset = LlamaDataset(df, tokenizer, max_length)
dev_dataset = LlamaDataset(df_dev, tokenizer, max_length)

# 创建DataLoader
batch_size = 2  # 根据显存调整（8B模型8位量化：24GB显存可设2-4，12GB设1-2）
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)

# --------------------------
# 新增：训练参数配置
# --------------------------
training_args = TrainingArguments(
    output_dir="./llama_sentiment_results",  # 训练结果保存目录
    num_train_epochs=3,  # 训练轮次（数据量小时3-5轮足够）
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    gradient_accumulation_steps=4,  # 梯度累积（等效增大batch_size，减少显存占用）
    learning_rate=2e-4,  # LoRA专用学习率（高于全量微调）
    logging_dir="./logs",  # 日志目录
    logging_steps=10,  # 每10步打印一次日志
    eval_strategy="epoch",  # 旧版本参数：每轮评估（替代 evaluation_strategy）
    save_strategy="epoch",  # 每轮结束后保存模型
    save_total_limit=2,  # 最多保存2个模型（避免占用空间）
    fp16=True,  # 启用混合精度训练（加速且省显存）
    optim="paged_adamw_8bit",  # 适配8位量化的优化器
    report_to="none"  # 不使用wandb等可视化工具（如需可改为"wandb"）
)

# 数据收集器（处理语言模型的损失计算）
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # 因果语言模型不需要掩码语言建模
)


# 新增：初始化Trainer并开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    data_collator=data_collator
)


# 开始训练
print("🚀 开始训练...")
trainer.train()


# 保存最终LoRA权重
model.save_pretrained("/home/user_home/jiangfeng/project/llama_sentiment_lora_final")
print("✅ 训练完成，LoRA权重已保存到 ./llama_sentiment_lora_final")
    