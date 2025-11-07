# ... existing code ...
import torch
import pandas as pd
import torch.nn as nn
from dataset import CreditDataset
from model import LoanClassifier
from torch.utils.data import DataLoader
# Deleted:total_acc = 0
# Deleted:model = LoanClassifier(17)

# 添加专业评估库
from sklearn.metrics import (
    classification_report, 
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc
)
import numpy as np
import matplotlib.pyplot as plt

model = LoanClassifier(17)
model.load_state_dict(torch.load('/Users/ryw/ai/project/perdiced_loan_payback/model_epoch_5.pt'))
model.eval()

data = CreditDataset(path='playground-series-s5e11/train.csv', if_train=False)
dataloader = DataLoader(data, batch_size=1, shuffle=False)

all_preds = []  # 存储原始概率值
all_labels = []  # 存储真实标签

for i, (x, y) in enumerate(dataloader):
    with torch.no_grad():
        y_pred = model(x).item()
    
    all_preds.append(y_pred)
    all_labels.append(y.item())

# 1. 计算专业指标
print("\n===== 专业评估报告 (阈值=0.5) =====")
print(classification_report(all_labels, [1 if p > 0.5 else 0 for p in all_preds], 
                           target_names=['会还款', '不会还款']))

# 2. 计算AUC-ROC
auc_score = roc_auc_score(all_labels, all_preds)
print(f"\nAUC-ROC: {auc_score:.4f} (理想值>0.85)")

# 3. 关键指标：违约者召回率（重点关注！）
recall = sum((p > 0.5 and l == 1) for p, l in zip(all_preds, all_labels)) / sum(all_labels)
print(f"违约者召回率: {recall:.4f} (目标>0.7)")

# 4. 绘制PR曲线（更适合不平衡数据）
precision, recall_curve, _ = precision_recall_curve(all_labels, all_preds)
pr_auc = auc(recall_curve, precision)
plt.figure()
plt.plot(recall_curve, precision, color='b', label=f'PR AUC = {pr_auc:.2f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.savefig('pr_curve.png')
print("\n已生成PR曲线图: pr_curve.png")

# 5. 寻找最佳阈值（平衡精确率和召回率）
f1_scores = []
thresholds = np.arange(0.1, 0.5, 0.05)
for thresh in thresholds:
    preds = [1 if p > thresh else 0 for p in all_preds]
    f1 = 2 * (sum((p==1 and l==1) for p,l in zip(preds,all_labels)) / 
              (sum(preds) + sum(all_labels)))
    f1_scores.append(f1)
    
best_thresh = thresholds[np.argmax(f1_scores)]
print(f"\n最佳分类阈值: {best_thresh:.2f} (当前F1={max(f1_scores):.4f})")
# ... existing code ...