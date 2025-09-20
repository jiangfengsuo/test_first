import torch
import pandas as pd
import re
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel
from tqdm import tqdm  # 仅用于显示进度条，可注释（无影响核心功能）

# --------------------------
# 1. 基础配置（务必根据你的实际路径修改）
# --------------------------
# 原Llama模型路径（训练时使用的基础模型）
BASE_MODEL_DIR = "/home/user_home/huggingface_hub/huggingface_data/Meta-Llama-3.1-8B-Instruct"
# 训练好的LoRA权重路径（训练后保存的目录）
LORA_MODEL_DIR = "/home/user_home/jiangfeng/project/llama_sentiment_lora_final"
# 测试集路径（CSV格式，需含sentence列，可选含label列）
TEST_DATA_PATH = "/home/user_home/jiangfeng/project/data/test.csv"
# 测试结果保存路径（输出CSV文件）
OUTPUT_RESULT_PATH = "./llama_test_results.csv"
# 设备配置（优先GPU，无GPU自动使用CPU）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[初始化] 使用设备：{DEVICE}")


# --------------------------
# 2. 加载训练好的Llama模型（原模型 + LoRA权重）
# --------------------------
def load_finetuned_llama(base_model_dir, lora_model_dir):
    """加载带LoRA微调的Llama模型和分词器"""
    # 8位量化配置（与训练时一致，降低显存占用）
    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_use_double_quant=True,
        bnb_8bit_quant_type="nf4",
        bnb_8bit_compute_dtype=torch.bfloat16
    )

    # 加载原Llama基础模型（因果语言模型）
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        quantization_config=bnb_config,
        device_map="auto",  # 自动分配GPU/CPU资源
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        local_files_only=True  # 仅加载本地文件，不访问HF仓库
    )

    # 加载训练好的LoRA权重（合并到原模型）
    finetuned_model = PeftModel.from_pretrained(
        base_model,
        lora_model_dir,
        device_map="auto",
        local_files_only=True
    )

    # 加载Llama专属分词器（与训练时一致）
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_dir,
        padding_side="right",  # 右填充（Llama生成任务必须，避免左填充干扰）
        trust_remote_code=True,
        local_files_only=True
    )
    tokenizer.pad_token = tokenizer.eos_token  # Llama无原生PAD，用EOS token替代
    print(f"[模型加载] 成功加载原模型和LoRA权重")
    return finetuned_model, tokenizer


# 执行模型加载
model, tokenizer = load_finetuned_llama(BASE_MODEL_DIR, LORA_MODEL_DIR)


# --------------------------
# 3. 测试集数据处理（转为Llama指令格式）
# --------------------------
class LlamaTestDataset(Dataset):
    """测试集数据集类：将句子转为Llama指令格式，生成模型输入"""
    def __init__(self, df, tokenizer, max_length=512):
        self.sentences = df["sentence"].tolist()  # 测试句子列表
        # 若测试集有label列则读取，无则填充为None（仅用于指标计算）
        self.true_labels = df["label"].tolist() if "label" in df.columns else [None]*len(df)
        self.tokenizer = tokenizer
        self.max_length = max_length  # 最大序列长度（Llama支持最大8192，此处用512足够）

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        # 提取单条数据
        sentence = self.sentences[idx].strip().strip('"')  # 清理句子（去除多余引号/空格）
        true_label = self.true_labels[idx]

        # 生成Llama指令格式输入（与训练时完全一致！确保模型理解任务）
        instruction = (
        "Task: Determine the sentiment tendency (positive or negative) of the following sentence."
        "Output requirement: First state the sentiment tendency, then provide the label (label definition: 0 = negative, 1 = positive). No additional explanation is needed."
        )
        formatted_input = (
            f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{instruction}\nInput sentence: {sentence}\n"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

        # 分词（转为模型可识别的token ID）
        tokenized = self.tokenizer(
            formatted_input,
            truncation=True,  # 超长句子截断
            max_length=self.max_length,
            return_tensors="pt"  # 返回PyTorch张量
        )

        # 去除batch维度（因DataLoader用batch_size=1，单条处理更稳定）
        return {
            "raw_sentence": sentence,  # 原始句子（用于结果保存）
            "true_label": true_label,  # 真实标签（用于指标计算）
            "input_ids": tokenized["input_ids"].squeeze(0).to(DEVICE),  # 输入token ID
            "attention_mask": tokenized["attention_mask"].squeeze(0).to(DEVICE)  # 注意力掩码
        }


# 读取并验证测试集
def load_test_data(test_data_path):
    """读取测试集CSV，验证格式合法性"""
    try:
        df = pd.read_csv(test_data_path, encoding="utf-8-sig")
        print(f"[数据加载] 成功读取测试集，共{len(df)}条数据")
        
        # 验证必要列：必须含"sentence"列（测试句子）
        if "sentence" not in df.columns:
            raise ValueError(f"测试集CSV缺少必要列'sentence'（测试句子）")
        
        # 判断是否含真实标签列（用于后续指标计算）
        has_true_labels = "label" in df.columns
        if has_true_labels:
            # 验证标签格式：必须是0或1（二分类）
            valid_labels = df["label"].isin([0, 1]).all()
            if not valid_labels:
                raise ValueError(f"测试集'label'列必须仅包含0或1（二分类标签）")
            print(f"[数据加载] 测试集含真实标签列，将计算准确率和F1分数")
        else:
            print(f"[数据加载] 测试集不含真实标签列，仅输出预测结果")
        
        return df, has_true_labels
    except Exception as e:
        print(f"[数据加载错误] {str(e)}")
        exit()  # 数据格式错误，终止程序


# 执行测试集加载
test_df, has_true_labels = load_test_data(TEST_DATA_PATH)

# 创建测试集Dataset和DataLoader（batch_size=1，避免显存不足）
test_dataset = LlamaTestDataset(test_df, tokenizer, max_length=512)
test_loader = DataLoader(
    test_dataset,
    batch_size=1,  # 单条推理，显存更稳定（8B模型8位量化需12-16GB显存）
    shuffle=False,  # 测试集不打乱，确保结果可追溯
    drop_last=False  # 不丢弃最后一个不完整批次
)


# # --------------------------
# # 4. 核心：测试集批量推理（生成预测结果）
# # --------------------------
# def extract_pred_label(generated_text):
#     """从模型生成的文本中提取预测标签（0/1），异常返回-1"""
#     # 匹配格式："Label: 0"或"Label: 1"（忽略大小写，允许标签前后有空格）
#     label_pattern = r"Label:\s*(\d+)"
#     match = re.search(label_pattern, generated_text, re.IGNORECASE)
    
#     if match:
#         return int(match.group(1))  # 提取数字标签（0或1）
#     else:
#         # 格式异常：打印提示并返回-1（后续统计为异常样本）
#         print(f"[标签提取警告] 模型输出格式异常，无法提取标签：{generated_text[:60]}...")
#         return -1

# --------------------------
# 4. 批量推理（提取标签，保留完整句子）
# --------------------------
def extract_pred_label(generated_text):
    """适配中英文标签格式（如"Label: 0"或"标签：0"）"""
    # 匹配中文格式（优先，避免之前的提取警告）
    chinese_match = re.search(r"标签[:：]\s*(\d+)", generated_text)
    if chinese_match:
        return int(chinese_match.group(1))
    
    # 匹配英文格式（兼容训练时的英文指令）
    english_match = re.search(r"Label[:：]\s*(\d+)", generated_text, re.IGNORECASE)
    if english_match:
        return int(english_match.group(1))
    
    # 格式异常处理
    print(f"[标签提取警告] 无法识别格式：{generated_text[:80]}...")
    return -1


def batch_inference(model, test_loader):
    """批量推理测试集，返回每条数据的完整结果（原始句子、真实标签、预测标签、模型输出）"""
    model.eval()  # 切换到评估模式（禁用dropout，确保结果稳定）
    test_results = []  # 保存所有测试结果

    print(f"\n[推理开始] 共需处理{len(test_loader)}条测试数据")
    # 进度条（可注释，不影响核心功能）
    with tqdm(total=len(test_loader), desc="推理进度") as pbar:
        # 禁用梯度计算（加速推理，节省显存）
        with torch.no_grad():
            for batch in test_loader:
                # 提取批次数据（batch_size=1，故取索引0）
                raw_sentence = batch["raw_sentence"][0]
                true_label = batch["true_label"][0]
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]

                # 模型生成预测文本（基于指令格式输入）
                generated_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=50,  # 仅生成标签相关内容，50个token足够
                    temperature=0.1,  # 低随机性（0.1-0.3），确保预测稳定
                    do_sample=False,  # 确定性生成（避免相同输入不同输出）
                    eos_token_id=tokenizer.eos_token_id  # 遇到EOS token停止生成
                )

                # 解码token ID为可读文本（保留特殊token，便于提取assistant输出）
                full_generated_text = tokenizer.decode(
                    generated_ids[0],
                    skip_special_tokens=False
                )

                # 提取assistant的输出部分（忽略user的指令输入）
                if "<|start_header_id|>assistant<|end_header_id|>" in full_generated_text:
                    # 分割并保留assistant后的内容
                    assistant_output = full_generated_text.split(
                        "<|start_header_id|>assistant<|end_header_id|>\n\n"
                    )[-1]
                    # 去除末尾的<|end_of_text|>特殊token
                    assistant_output = assistant_output.split("<|end_of_text|>")[0].strip()
                else:
                    # 格式异常：直接使用完整生成文本
                    assistant_output = full_generated_text

                # 提取预测标签
                pred_label = extract_pred_label(assistant_output)

                # 保存当前样本的完整结果
                test_results.append({
                    "raw_sentence": raw_sentence,
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "assistant_output": assistant_output
                })

                pbar.update(1)  # 更新进度条（可注释）

    print(f"[推理结束] 完成所有测试数据推理，共{len(test_results)}条结果")
    return test_results


# 执行批量推理
test_results = batch_inference(model, test_loader)


# --------------------------
# 5. 手动计算核心指标（准确率 + 宏平均F1）
# --------------------------
def calculate_confusion_matrix(true_labels, pred_labels):
    """手动计算二分类混淆矩阵（TP, TN, FP, FN）"""
    # 初始化混淆矩阵4个指标
    tp = 0  # 真正例：真实1，预测1
    tn = 0  # 真负例：真实0，预测0
    fp = 0  # 假正例：真实0，预测1
    fn = 0  # 假负例：真实1，预测0
    valid_count = 0  # 有效样本数（有真实标签且预测正常）

    for t, p in zip(true_labels, pred_labels):
        # 仅统计：有真实标签（t≠None）且预测正常（p=0或1）的样本
        if t is None or p not in [0, 1]:
            continue
        
        valid_count += 1
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 0:
            tn += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 1 and p == 0:
            fn += 1

    return tp, tn, fp, fn, valid_count


def calculate_accuracy(tp, tn, valid_count):
    """计算准确率：(TP + TN) / 有效样本数"""
    if valid_count == 0:
        return 0.0  # 无有效样本时准确率为0
    accuracy = (tp + tn) / valid_count * 100  # 转为百分比
    return round(accuracy, 2)  # 保留2位小数


def calculate_precision_recall_f1(tp, fp, fn):
    """计算单类的精确率、召回率、F1分数（默认针对1类/正面）"""
    # 精确率（Precision）：TP / (TP + FP)，避免除以0
    precision = tp / (tp + fp) if (tp + fp) != 0 else 0.0
    # 召回率（Recall）：TP / (TP + FN)，避免除以0
    recall = tp / (tp + fn) if (tp + fn) != 0 else 0.0
    # F1分数：2*(P*R)/(P+R)，避免除以0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0.0

    # 转为百分比并保留2位小数
    return round(precision*100, 2), round(recall*100, 2), round(f1*100, 2)


def calculate_macro_f1(true_labels, pred_labels):
    """计算宏平均F1：对0类（负面）和1类（正面）分别计算F1后取平均"""
    # 1. 计算1类（正面）的F1
    tp_1, tn_1, fp_1, fn_1, _ = calculate_confusion_matrix(true_labels, pred_labels)
    _, _, f1_1 = calculate_precision_recall_f1(tp_1, fp_1, fn_1)

    # 2. 计算0类（负面）的F1（将0视为"正例"，1视为"负例"）
    # 转换标签：0→1，1→0（便于复用已有函数）
    true_labels_0 = [1 if t == 0 else 0 for t in true_labels if t is not None]
    pred_labels_0 = [1 if p == 0 else 0 for p in pred_labels if p in [0, 1]]
    # 确保两个列表长度一致（仅保留有效样本）
    min_len = min(len(true_labels_0), len(pred_labels_0))
    true_labels_0 = true_labels_0[:min_len]
    pred_labels_0 = pred_labels_0[:min_len]
    # 计算0类的混淆矩阵和F1
    tp_0, tn_0, fp_0, fn_0, _ = calculate_confusion_matrix(true_labels_0, pred_labels_0)
    _, _, f1_0 = calculate_precision_recall_f1(tp_0, fp_0, fn_0)

    # 3. 宏平均F1：(0类F1 + 1类F1) / 2
    macro_f1 = round((f1_0 + f1_1) / 2, 2)
    return macro_f1, f1_0, f1_1



def summarize_metrics(test_results):
    """汇总所有指标：样本统计 + 正确率（准确率）+ F1"""
    true_labels = [res["true_label"] for res in test_results]
    pred_labels = [res["pred_label"] for res in test_results]

    # 样本统计
    total = len(test_results)
    abnormal = sum(1 for p in pred_labels if p == -1)  # 预测异常样本
    tp, tn, fp, fn, valid = calculate_confusion_matrix(true_labels, pred_labels)

    # 计算核心指标
    accuracy = calculate_accuracy(tp, tn, valid)  # 正确率（准确率）
    macro_f1, f1_0, f1_1 = calculate_macro_f1(true_labels, pred_labels)

    return {
        "总样本数": total,
        "有效样本数（可计算指标）": valid,
        "预测异常样本数": abnormal,
        "正确率（准确率）(%)": accuracy,
        "宏平均F1(%)": macro_f1,
        "负面类F1(%)": f1_0,
        "正面类F1(%)": f1_1
    }


# 输出指标（有真实标签时）
if has_true_labels:
    metrics = summarize_metrics(test_results)
    print(f"\n" + "="*60)
    print(f"[测试集指标汇总]")
    for key, value in metrics.items():
        print(f"{key:<25}: {value}")
    print("="*60)
else:
    print(f"\n" + "="*60)
    print(f"[测试集无真实标签] 仅输出预测结果，不计算指标")
    print("="*60)



# 6. 输出前5条预测结果（显示完整句子）
def print_top5_results(test_results):
    """打印前5条预测结果，显示完整句子"""
    print(f"\n" + "="*80)
    print(f"[前5条预测结果（完整句子）]")
    print("="*80)
    # 取前5条（若总样本不足5条，取实际数量）
    top5 = test_results[:5]
    for i, res in enumerate(top5, 1):
        print(f"\n【样本{i}】")
        print(f"完整句子：{res['full_sentence']}")  # 显示完整句子，不截断
        print(f"真实标签：{res['true_label'] if res['true_label'] is not None else '无'}")
        print(f"预测标签：{res['pred_label'] if res['pred_label'] != -1 else '异常'}")
        print(f"模型输出：{res['assistant_output']}")
        print("-"*80)


# 执行前5条结果输出
print_top5_results(test_results)


# 7. 保存结果到CSV（含完整句子）
results_df = pd.DataFrame(test_results)
results_df.to_csv(
    OUTPUT_RESULT_PATH,
    index=False,
    encoding="utf-8-sig"  # 兼容Excel，避免中文乱码
)
print(f"\n[结果保存] 所有预测结果已保存至：{OUTPUT_RESULT_PATH}")
print(f"CSV包含列：full_sentence（完整句子）、true_label、pred_label、assistant_output")