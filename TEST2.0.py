""""
TEST测试脚本
功能：
1. 生成 submission.csv（用于 Kaggle 提交）
2. 生成 test_with_prediction2.0.csv（带原文 + 预测结果 + 置信度）
"""

import os
import re
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm

# ====================== 配置区 ======================
MODEL_NAME = "roberta-base"          # 必须和训练时一致！
MODEL_PATH = "best_model.pt"         # 最佳模型
TEST_CSV   = "test.csv"
BATCH_SIZE = 64
MAX_LENGTH = 128
# ===================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

class TestTweetDataset(Dataset):
    def __init__(self, input_ids, attention_mask):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx]
        }

def predict_with_confidence():
    if not os.path.exists(TEST_CSV):
        print(f"错误：找不到 {TEST_CSV}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"错误：找不到模型权重 {MODEL_PATH}")
        return

    print("正在加载测试数据...")
    test_df = pd.read_csv(TEST_CSV)
    test_df['text_clean'] = test_df['text'].apply(clean_text)

    print(f"加载分词器与模型：{MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    print("编码测试集...")
    encodings = tokenizer(
        test_df['text_clean'].tolist(),
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    dataset = TestTweetDataset(encodings['input_ids'], encodings['attention_mask'])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("开始预测（带置信度）...")
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting with Confidence"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 转换为 numpy
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # 提取置信度与预测标签
    confidence = np.max(all_probs, axis=1)                    # 预测为正类的置信度
    prob_disaster = all_probs[:, 1]                           # 属于灾难（1）的概率
    prob_not_disaster = all_probs[:, 0]

    # 生成详细结果表
    result_df = test_df[['id', 'text']].copy()
    result_df['text_clean'] = test_df['text_clean']
    result_df['prediction'] = all_preds
    result_df['confidence'] = confidence.round(4)
    result_df['prob_disaster'] = prob_disaster.round(4)
    result_df['prob_not_disaster'] = prob_not_disaster.round(4)
    result_df['is_disaster'] = result_df['prediction'].map({1: 'Yes', 0: 'No'})

    # 重新排序列，更美观
    result_df = result_df[[
        'id', 'text', 'text_clean',
        'prediction', 'is_disaster',
        'confidence', 'prob_disaster', 'prob_not_disaster'
    ]]

    # 保存两个文件
    # 1. 标准提交文件
    submission = pd.DataFrame({
        'id': test_df['id'],
        'target': all_preds
    })
    submission.to_csv('submission.csv', index=False)

    # 2. 增强版带预测详情文件
    result_df.to_csv('test_with_prediction2.0.csv', index=False)

    print("\n预测完成！")
    print(f"   submission.csv          → 已生成（用于提交）")
    print(f"   test_with_prediction2.0.csv → 已生成（共 {len(result_df)} 条，带置信度）")
    print(f"   预测为灾难推文：{sum(all_preds)} 条 ({sum(all_preds)/len(all_preds)*100:.2f}%)")

    # 额外：打印几个高置信度与低置信度的例子
    print("\n高置信度预测示例（>0.95）：")
    high_conf = result_df[result_df['confidence'] > 0.95].head(5)
    for _, row in high_conf.iterrows():
        print(f"   [{row['is_disaster']}] {row['confidence']:.3f} → {row['text'][:80]}...")

    print("\n低置信度预测示例（<0.60，建议人工复核）：")
    low_conf = result_df[result_df['confidence'] < 0.60].head(5)
    for _, row in low_conf.iterrows():
        print(f"   [{row['is_disaster']}] {row['confidence']:.3f} → {row['text'][:80]}...")

if __name__ == "__main__":
    predict_with_confidence()