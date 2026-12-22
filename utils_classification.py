import os
import numpy as np
import torch
import random
import pandas as pd
from sklearn.metrics import (f1_score, roc_auc_score, average_precision_score)
from transformers import Trainer
from datetime import datetime
from statistics import mean, stdev

# ===================== 시드 고정 =====================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ===================== Metric 계산 함수 =====================
def compute_threshold_metrics(probs, true_labels):
    best_youden = -np.inf
    best_metrics = {}
    thresholds = np.linspace(0, 1, 101)
    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        tn = ((true_labels == 0) & (preds == 0)).sum()
        fp = ((true_labels == 0) & (preds == 1)).sum()
        fn = ((true_labels == 1) & (preds == 0)).sum()
        tp = ((true_labels == 1) & (preds == 1)).sum()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        youden = sensitivity + specificity - 1
        if youden > best_youden:
            best_youden = youden
            best_metrics = {
                "Threshold": thresh,
                "Sensitivity": sensitivity,
                "Specificity": specificity,
                "PPV": ppv,
                "NPV": npv,
                "Youden": youden,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn
            }

    best_metrics["ROC-AUC"] = roc_auc_score(true_labels, probs)
    best_metrics["PR-AUC"] = average_precision_score(true_labels, probs)
    best_metrics["F1"] = f1_score(true_labels, (probs >= best_metrics["Threshold"]).astype(int))
    return best_metrics


def compute_metrics(eval_pred):
    """
    Trainer가 eval할 때 자동으로 호출되는 함수.
    logits, labels를 받아 threshold 기반으로 성능 지표를 계산한 뒤,
    로그로 남길 dictionary를 반환합니다.
    """
    logits, labels = eval_pred
    # logits이 numpy 형태일 수도 있고 torch.Tensor일 수도 있으니 변환
    if isinstance(logits, torch.Tensor):
        logits = logits.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()

    # 양성 클래스 확률
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    # threshold 탐색
    best_metrics = compute_threshold_metrics(probs, labels)

    # Trainer가 인식할 수 있는 key-value 쌍 (float 형)으로 반환
    return {
        "ROC-AUC": best_metrics["ROC-AUC"],
        "PR-AUC": best_metrics["PR-AUC"],
        "F1": best_metrics["F1"],
        "Accuracy": ((probs >= best_metrics["Threshold"]).astype(int) == labels).mean(),
        "Sensitivity": best_metrics["Sensitivity"],
        "Specificity": best_metrics["Specificity"],
        "PPV": best_metrics["PPV"],
        "NPV": best_metrics["NPV"],
        "Youden": best_metrics["Youden"],
        "Threshold": best_metrics["Threshold"],  # ★ 추가됨
        "TP": best_metrics["TP"],
        "TN": best_metrics["TN"],
        "FP": best_metrics["FP"],
        "FN": best_metrics["FN"]
    }

# ===================== WeightedTrainer 정의 =====================
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss
