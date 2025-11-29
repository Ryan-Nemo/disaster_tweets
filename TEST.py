"""
灾难推文分类 - 纯推理脚本（只预测 + 分析）
使用方法：
    python predict_only.py
要求：
    - 同目录下有：test.csv
    - 已经有一个训练好的 best_model.pt（或者你改成自己的路径）
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import re
from tqdm.auto import tqdm
import numpy as np

# ===================== 配置 =====================
MODEL_PATH   = "best_model.pt"           # ← 改成你的模型路径
TEST_CSV     = "test.csv"
SUBMISSION   = "submission.csv"
BATCH_SIZE   = 64
MAX_LENGTH   = 128
MODEL_NAME   = "distilbert-base-uncased"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ===================== 数据清洗（和训练时保持一致） =====================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ===================== Dataset =====================
class TestDataset(Dataset):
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

# ===================== 主推理函数 =====================
def main():
    if not os.path.exists(TEST_CSV):
        print(f"找不到 {TEST_CSV}！请放在当前目录")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"找不到模型文件 {MODEL_PATH}！请确认路径")
        return

    print("正在加载测试数据...")
    test_df = pd.read_csv(TEST_CSV)
    test_df['text_clean'] = test_df['text'].apply(clean_text)

    print("正在加载 tokenizer 和模型...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    # Tokenize
    encodings = tokenizer(
        test_df['text_clean'].tolist(),
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    dataset = TestDataset(encodings['input_ids'], encodings['attention_mask'])
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("开始预测测试集...")
    predictions = []
    confidences = []   # 记录每条的置信度（灾难类的概率）

    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits  = outputs.logits
            probs   = torch.softmax(logits, dim=1)
            pred    = torch.argmax(probs, dim=1)
            conf    = probs[:, 1]   # 类别1（灾难）的概率

            predictions.extend(pred.cpu().numpy())
            confidences.extend(conf.cpu().numpy())

    # 生成提交文件
    submission = pd.DataFrame({
        'id': test_df['id'],
        'target': predictions
    })
    submission.to_csv(SUBMISSION, index=False)
    print(f"\n{SUBMISSION} 已生成！直接提交即可")

    # ==================== 额外分析：输出置信度最高/最低的样本 ====================
    test_df['pred'] = predictions
    test_df['confidence'] = confidences
    test_df['prob_disaster'] = confidences
    test_df['prob_not_disaster'] = 1 - np.array(confidences)

    # 置信度最低的10条（最容易错的）
    print("\n置信度最低的10条（最容易误判）：")
    print(test_df.nsmallest(10, 'confidence')[['text', 'pred', 'confidence']].to_string(index=False))

    # 灾难类置信度最高的10条
    print("\n预测为灾难且最自信的10条：")
    disaster_high = test_df[test_df['pred'] == 1].nlargest(10, 'confidence')
    print(disaster_high[['text', 'confidence']].to_string(index=False))

    # 非灾难类最自信的10条
    print("\n预测为非灾难且最自信的10条：")
    normal_high = test_df[test_df['pred'] == 0].nsmallest(10, 'confidence')  # 越接近0越自信
    print(normal_high[['text', 'confidence']].to_string(index=False))

    # 保存完整带置信度的结果（方便你后续分析）
    test_df[['id', 'text', 'pred', 'confidence', 'prob_disaster']].to_csv("test_with_prediction.csv", index=False)
    print("\n详细预测结果已保存到 test_with_prediction.csv")

if __name__ == "__main__":
    main()