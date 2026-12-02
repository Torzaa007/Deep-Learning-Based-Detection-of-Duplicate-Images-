"""
Contrastive Loss (pairwise) บน cosine distance
Loss = pos_weight * y * d^2 + neg_weight * (1-y) * max(0, margin - d)^2

โดย y=1 ถ้าเป็น class เดียวกัน (positive pair), y=0 ถ้าต่าง class (negative pair)
สร้าง pair ทั้งหมดภายใน batch (batch มาจาก PK sampler จึงมี positive pair แน่นอน)
"""
import torch
import torch.nn as nn

from src.losses.triplet_loss import pairwise_cosine_distance


class ContrastiveLoss(nn.Module):
    def __init__(self, margin: float = 0.5, pos_weight: float = 1.0, neg_weight: float = 1.0):
        super().__init__()
        self.margin = margin
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        dist_mat = pairwise_cosine_distance(embeddings)  # (B,B), ค่า 0=เหมือนกันสุด, 2=ต่างกันสุด
        labels = labels.unsqueeze(1)
        pos_mask = (labels == labels.t()).float()
        neg_mask = (labels != labels.t()).float()

        # ตัด diagonal (คู่กับตัวเอง) ออก
        eye = torch.eye(dist_mat.size(0), device=dist_mat.device)
        pos_mask = pos_mask * (1 - eye)

        pos_loss = self.pos_weight * pos_mask * dist_mat.pow(2)
        neg_loss = self.neg_weight * neg_mask * torch.relu(self.margin - dist_mat).pow(2)

        num_pos = pos_mask.sum().clamp(min=1.0)
        num_neg = neg_mask.sum().clamp(min=1.0)

        loss = pos_loss.sum() / num_pos + neg_loss.sum() / num_neg
        return loss

    def forward_pair(self, emb1: torch.Tensor, emb2: torch.Tensor, label: torch.Tensor):
        """
        ใช้เมื่อคู่ (img1, img2, label) ถูกจับคู่มาแล้วล่วงหน้าจาก CSV ที่
        preprocess_readydata_multi.py สร้างไว้ (identical / positive_near_duplicate /
        hard_negative / easy_negative) — label เป็น pair-level (1=เหมือนกัน, 0=ต่างกัน)
        ไม่ใช่ class label แบบเดิม
        """
        dist = 1.0 - (emb1 * emb2).sum(dim=1)          # cosine distance ต่อคู่
        label = label.float()

        pos_loss = self.pos_weight * label * dist.pow(2)
        neg_loss = self.neg_weight * (1 - label) * torch.relu(self.margin - dist).pow(2)

        return (pos_loss + neg_loss).mean()
