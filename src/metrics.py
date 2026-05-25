"""评估指标计算模块"""

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


def calculate_metrics(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    top_k: int = 5,
) -> dict[str, float]:
    """计算分类指标

    Args:
        outputs: 模型输出 logits [B, C]
        labels: 真实标签 [B]
        num_classes: 类别总数
        top_k: Top-K 准确率计算

    Returns:
        dict: 包含 loss, acc, f1, top_k_acc 等指标
    """
    with torch.no_grad():
        # 计算交叉熵损失（需要 logits）
        loss = F.cross_entropy(outputs, labels).item()

        # 预测类别
        _, predicted = outputs.max(1)
        correct = predicted.eq(labels).sum().item()
        total = labels.size(0)
        acc = 100.0 * correct / total

        # Top-K 准确率
        if num_classes >= top_k:
            _, top_k_pred = outputs.topk(top_k, dim=1)
            top_k_correct = top_k_pred.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
            top_k_acc = 100.0 * top_k_correct / total
        else:
            top_k_acc = acc  # 类别数不足时等于 top-1

        # F1 Score (macro average)
        labels_np = labels.cpu().numpy()
        pred_np = predicted.cpu().numpy()
        f1 = f1_score(labels_np, pred_np, average="macro", zero_division=0) * 100.0

    return {
        "loss": loss,
        "acc": acc,
        "f1": f1,
        f"top{top_k}_acc": top_k_acc,
    }
