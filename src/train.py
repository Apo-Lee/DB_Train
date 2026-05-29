"""训练模块 - 支持详细指标记录和 CSV 输出 (正则化防过拟合版)"""

import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics import calculate_metrics


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        num_classes: int,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        save_dir: str = "results",
        label_smoothing: float = 0.1,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_classes = num_classes
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Label Smoothing: 软化目标分布，防止模型对训练集过于自信（目标正则化）
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # AdamW 优化器自带 weight_decay (L2 正则化)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=10,
            gamma=0.5,
        )

        self.best_acc = 0.0
        self.history: list[dict] = []

        # CSV 文件路径
        self.csv_path = self.save_dir / "training_log.csv"
        self._init_csv()

    def _init_csv(self) -> None:
        """初始化 CSV 文件"""
        headers = [
            "epoch",
            "train_loss",
            "train_acc",
            "train_f1",
            "train_top5_acc",
            "val_loss",
            "val_acc",
            "val_f1",
            "val_top5_acc",
            "lr",
            "time_sec",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
        print(f"训练日志 CSV: {self.csv_path}")

    def _write_csv_row(self, row: dict) -> None:
        """写入 CSV 一行"""
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                row["epoch"],
                f"{row['train_loss']:.6f}",
                f"{row['train_acc']:.4f}",
                f"{row['train_f1']:.4f}",
                f"{row['train_top5_acc']:.4f}",
                f"{row['val_loss']:.6f}",
                f"{row['val_acc']:.4f}",
                f"{row['val_f1']:.4f}",
                f"{row['val_top5_acc']:.4f}",
                f"{row['lr']:.6f}",
                f"{row['time_sec']:.1f}",
            ])

    def _run_epoch(self, loader: DataLoader, training: bool = True) -> dict:
        """运行一个 epoch，返回详细指标

        训练时: 先用 train 模式更新参数，再用 eval 模式重新计算准确指标
        验证时: 直接用 eval 模式计算指标

        Returns:
            dict: 包含 loss, acc, f1, top5_acc
        """
        total_loss = 0.0
        total_samples = 0

        # ---------- 阶段 1: 训练 (或验证的前向传播) ----------
        if training:
            self.model.train()
        else:
            self.model.eval()

        context = torch.enable_grad if training else torch.no_grad
        pbar = tqdm(loader, desc="Train" if training else "Val  ")

        with context():
            for images, labels in pbar:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                batch_size = images.size(0)

                if training:
                    self.optimizer.zero_grad()

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                if training:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * batch_size
                total_samples += batch_size

                # 实时显示当前 batch 的 top-1 acc (train 模式下仅作参考)
                _, predicted = outputs.detach().max(1)
                batch_acc = 100.0 * predicted.eq(labels).sum().item() / batch_size
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{batch_acc:.2f}%",
                })

        # ---------- 阶段 2: 用 eval 模式重新收集准确的 outputs ----------
        # 训练时必须切到 eval 模式，关闭 Dropout，BatchNorm 用 running statistics
        self.model.eval()
        all_outputs: list[torch.Tensor] = []
        all_labels: list[torch.Tensor] = []

        with torch.no_grad():
            eval_pbar = tqdm(loader, desc="TrainEval" if training else "ValEval ", leave=False)
            for images, labels in eval_pbar:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.model(images)
                all_outputs.append(outputs)
                all_labels.append(labels)

        # 合并所有 batch 的结果
        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        # 计算整体指标
        metrics = calculate_metrics(
            outputs=all_outputs,
            labels=all_labels,
            num_classes=self.num_classes,
            top_k=5,
        )
        # 使用阶段 1 统计的平均 loss (和训练过程一致)
        metrics["loss"] = total_loss / total_samples

        return metrics

    def train(self, epochs: int = 30) -> list[dict]:
        print(f"\n{'='*70}")
        print(f"开始训练 | Epochs: {epochs} | Device: {self.device} | Classes: {self.num_classes}")
        print(f"正则化: LabelSmoothing={self.criterion.label_smoothing:.2f}, AdamW WeightDecay")
        print(f"{'='*70}\n")

        for epoch in range(1, epochs + 1):
            start_time = time.time()

            # 训练
            train_metrics = self._run_epoch(self.train_loader, training=True)
            # 验证
            val_metrics = self._run_epoch(self.val_loader, training=False)
            # 更新学习率
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start_time

            # 构建记录
            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["acc"],
                "train_f1": train_metrics["f1"],
                "train_top5_acc": train_metrics["top5_acc"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
                "val_f1": val_metrics["f1"],
                "val_top5_acc": val_metrics["top5_acc"],
                "lr": current_lr,
                "time_sec": elapsed,
            }
            self.history.append(record)

            # 打印 epoch 结果
            print(
                f"Epoch [{epoch:02d}/{epochs}] | LR: {current_lr:.6f} | Time: {elapsed:.1f}s\n"
                f"  Train -> Loss: {train_metrics['loss']:.4f} | "
                f"Acc: {train_metrics['acc']:.2f}% | "
                f"F1: {train_metrics['f1']:.2f}% | "
                f"Top5: {train_metrics['top5_acc']:.2f}%\n"
                f"  Val   -> Loss: {val_metrics['loss']:.4f} | "
                f"Acc: {val_metrics['acc']:.2f}% | "
                f"F1: {val_metrics['f1']:.2f}% | "
                f"Top5: {val_metrics['top5_acc']:.2f}%"
            )

            # 写入 CSV
            self._write_csv_row(record)

            # 保存最佳模型
            if val_metrics["acc"] > self.best_acc:
                self.best_acc = val_metrics["acc"]
                save_path = self.save_dir / "best_model.pth"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "best_acc": self.best_acc,
                    "history": self.history,
                }, save_path)
                print(f"  >>> 最佳模型已保存 (Val Acc: {val_metrics['acc']:.2f}%)")

        print(f"\n{'='*70}")
        print(f"训练完成 | 最佳验证准确率: {self.best_acc:.2f}%")
        print(f"{'='*70}\n")

        return self.history
