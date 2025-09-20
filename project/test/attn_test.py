from math import sqrt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import random
# 新增：用于计算F1分数的库
from sklearn.metrics import f1_score


class SelfAttention(nn.Module):
    def __init__(self, dim_q, dim_k, dim_v):
        super(SelfAttention, self).__init__()
        self.dim_q = dim_q
        self.dim_k = dim_k
        self.dim_v = dim_v
 
        self.linear_q = nn.Linear(dim_q, dim_k, bias=False)
        self.linear_k = nn.Linear(dim_q, dim_k, bias=False)
        self.linear_v = nn.Linear(dim_q, dim_v, bias=False)
        self._norm_fact = 1 / sqrt(dim_k)
 
    def forward(self, x):
        batch, n, dim_q = x.shape
        assert dim_q == self.dim_q
 
        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)
        
        dist = torch.bmm(q, k.transpose(1, 2)) * self._norm_fact
        dist = torch.softmax(dist, dim=-1)
        att = torch.bmm(dist, v)
        return att
    
class BiLSTMClassifier(nn.Module):
    """BiLSTM文本分类模型"""
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, 
                 bidirectional, dropout, pad_idx, pretrained_embeds=None):
        super().__init__()
        
        self.embedding = nn.Embedding(
            vocab_size, 
            embedding_dim, 
            padding_idx=pad_idx
        )
        
        if pretrained_embeds is not None:
            self.embedding.weight.data.copy_(pretrained_embeds)

        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.attention = SelfAttention(lstm_output_dim, lstm_output_dim, lstm_output_dim)
        
        self.rnn = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, text):
        embedded = self.dropout(self.embedding(text))
        output, (hidden, cell) = self.rnn(embedded)
        
        att_output = self.attention(output)
        att_mean = torch.mean(att_output, dim=1)
        
        return self.fc(self.dropout(att_mean))


class Vocabulary:
    """词汇表类，用于加载预生成的vocab文件"""
    def __init__(self, vocab_path, max_vocab_size=None):
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.word_freq = {}
        
        self.PAD_TOKEN = '<pad>'
        self.UNK_TOKEN = '<unk>'
        self.word_to_idx[self.PAD_TOKEN] = 0
        self.word_to_idx[self.UNK_TOKEN] = 1
        self.idx_to_word[0] = self.PAD_TOKEN
        self.idx_to_word[1] = self.UNK_TOKEN
        
        self.load_vocab(vocab_path, max_vocab_size)
        self.vocab_size = len(self.word_to_idx)
    
    def load_vocab(self, vocab_path, max_vocab_size):
        if not os.path.exists(vocab_path):
            raise FileNotFoundError(f"词汇表文件不存在: {vocab_path}")
        with open(vocab_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 1:
                    continue
                word = parts[0]
                freq = int(parts[1]) if len(parts) > 1 else 0
                if word in [self.PAD_TOKEN, self.UNK_TOKEN]:
                    continue
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word
                self.word_freq[word] = freq
                if max_vocab_size and len(self.word_to_idx) >= max_vocab_size:
                    break
    
    def word_to_index(self, word):
        return self.word_to_idx.get(word, self.word_to_idx[self.UNK_TOKEN])
    
    def index_to_word(self, idx):
        return self.idx_to_word.get(idx, self.UNK_TOKEN)


class TextDataset(Dataset):
    """文本数据集类"""
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx].lower().split()
        indices = [self.vocab.word_to_index(word) for word in text]
        
        if len(indices) < self.max_len:
            indices += [self.vocab.word_to_index(self.vocab.PAD_TOKEN)] * (self.max_len - len(indices))
        else:
            indices = indices[:self.max_len]
        
        label = self.labels[idx]
        if not isinstance(label, int):
            try:
                label = int(label)
            except:
                raise ValueError(f"无效的标签值: {label}，必须是整数")
        
        return {
            'text': torch.tensor(indices, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


def load_csv_data(file_path, text_col, label_col, sep=',', label_mapping=None):
    """加载CSV/TSV文件数据（自动处理整数标签）"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    df = pd.read_csv(file_path, sep=sep)
    
    if text_col not in df.columns:
        raise ValueError(f"文件 {file_path} 中不存在文本列: {text_col}")
    if label_col not in df.columns:
        raise ValueError(f"文件 {file_path} 中不存在标签列: {label_col}")
    
    texts = df[text_col].dropna().astype(str).tolist()
    labels = df[label_col].dropna().tolist()
    
    try:
        labels = [int(label) for label in labels]
    except ValueError as e:
        raise ValueError(f"标签列 {label_col} 包含非整数内容: {e}")
    
    print(f"从 {os.path.basename(file_path)} 加载了 {len(texts)} 条有效数据")
    return texts, labels


def load_pretrained_word2vec(vec_path, vocab, embedding_dim):
    """加载预训练的Word2Vec词向量"""
    if not os.path.exists(vec_path):
        raise FileNotFoundError(f"预训练词向量文件不存在: {vec_path}")
    pretrained_embeds = torch.randn(vocab.vocab_size, embedding_dim)
    loaded_count = 0
    with open(vec_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()
        if not first_line:
            raise ValueError("词向量文件格式错误：首行不能为空")
        vec_vocab_size, vec_dim = map(int, first_line.split())
        if vec_dim != embedding_dim:
            raise ValueError(f"预训练词向量维度（{vec_dim}）与模型嵌入维度（{embedding_dim}）不匹配")
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            word = parts[0]
            vec_values = list(map(float, parts[1:]))
            if len(vec_values) != vec_dim:
                print(f"警告：词 '{word}' 的向量维度错误，跳过")
                continue
            if word in vocab.word_to_idx:
                word_idx = vocab.word_to_idx[word]
                pretrained_embeds[word_idx] = torch.tensor(vec_values, dtype=torch.float)
                loaded_count += 1
    print(f"成功加载 {loaded_count}/{vocab.vocab_size} 个词的预训练向量")
    return pretrained_embeds


def accuracy_score_custom(y_true, y_pred):
    """自定义准确率计算函数"""
    if len(y_true) != len(y_pred):
        raise ValueError("真实标签和预测标签长度必须一致")
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    return correct / len(y_true)


def test_model():
    # 1. 配置参数（需与训练时一致）
    VOCAB_PATH = "/home/user_home/jiangfeng/project/vocab_train.txt"
    WORD2VEC_PATH = "/home/user_home/jiangfeng/project/word2vec_vectors.txt"
    MODEL_PATH = "/home/user_home/jiangfeng/project/attn_numlay_2_epoches_20_lr0.005_vocab_train_best_bilstm_model.pt"
    TEST_PATH = '/home/user_home/jiangfeng/project/data/test.csv'
    EMBEDDING_DIM = 50
    HIDDEN_DIM = 256
    OUTPUT_DIM = 2
    N_LAYERS = 2
    BIDIRECTIONAL = True
    DROPOUT = 0.5
    MAX_LEN = 100
    # 新增：结果保存路径（当前运行路径下的model_evaluation_result.txt）
    RESULT_SAVE_PATH = "/home/user_home/jiangfeng/project/result/attn_evaluation_result.txt"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 2. 加载词汇表
    vocab = Vocabulary(VOCAB_PATH)
    pad_idx = vocab.word_to_index(vocab.PAD_TOKEN)
    print(f"词汇表大小: {vocab.vocab_size}")

    # 3. 加载预训练词向量
    pretrained_embeds = load_pretrained_word2vec(
        vec_path=WORD2VEC_PATH,
        vocab=vocab,
        embedding_dim=EMBEDDING_DIM
    )

    # 4. 初始化模型并加载参数
    model = BiLSTMClassifier(
        vocab_size=vocab.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        n_layers=N_LAYERS,
        bidirectional=BIDIRECTIONAL,
        dropout=DROPOUT,
        pad_idx=pad_idx,
        pretrained_embeds=pretrained_embeds
    ).to(device)

    # 5. 加载测试数据
    test_texts, test_labels = load_csv_data(
        TEST_PATH, 
        text_col='sentence', 
        label_col='label', 
        sep=','
    )

    # 6. 创建测试数据集和数据加载器
    test_dataset = TextDataset(test_texts, test_labels, vocab, MAX_LEN)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 7. 加载模型参数并评估
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for batch in test_loader:
            text = batch['text'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(text)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            
            val_preds.extend(preds)
            val_labels.extend(labels.cpu().numpy())

    # 8. 计算准确率和F1分数
    val_acc = accuracy_score_custom(val_labels, val_preds)
    # 新增：计算F1分数（二分类用'binary'，多分类需改'macro'/'micro'，根据实际标签调整）
    val_f1 = f1_score(val_labels, val_preds, average='binary')  # 若标签是0/1二分类，用binary
    print(f"\n测试集准确率: {val_acc:.4f}")
    print(f"测试集F1分数: {val_f1:.4f}")

    # 9. 新增：将结果写入txt文件
    with open(RESULT_SAVE_PATH, 'w', encoding='utf-8') as f:
        f.write("BiLSTM+SelfAttention模型测试结果\n")
        f.write(f"测试集样本数: {len(test_labels)}\n")
        f.write(f"准确率 (Accuracy): {val_acc:.4f}\n")
        f.write(f"F1分数 (F1-Score): {val_f1:.4f}\n")
    print(f"\n结果已保存至: {os.path.abspath(RESULT_SAVE_PATH)}")  # 打印绝对路径，方便查找


if __name__ == "__main__":
    test_model()