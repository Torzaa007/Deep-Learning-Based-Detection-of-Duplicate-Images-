"""
Triplet Loss พร้อม online mining (semi-hard / hard / all)
ทำงานบน embedding ที่ normalize แล้ว (cosine distance = 1 - cosine_sim)
"""
import torch
import torch.nn as nn


def pairwise_cosine_distance(embeddings: torch.Tensor) -> torch.Tensor:
    # embeddings ถูก normalize แล้ว -> dot product = cosine similarity
    sim = embeddings @ embeddings.t()
    return 1.0 - sim


class TripletLoss(nn.Module):
    def __init__(self, margin: float = 0.3, mining: str = "semi_hard"):
        super().__init__()
        self.margin = margin
        self.mining = mining

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        dist_mat = pairwise_cosine_distance(embeddings)
        labels = labels.unsqueeze(1)
        pos_mask = (labels == labels.t()).float()
        neg_mask = (labels != labels.t()).float()
        pos_mask.fill_diagonal_(0)

        losses = []
        n = embeddings.size(0)

        for i in range(n):
            pos_idx = pos_mask[i].nonzero(as_tuple=True)[0]
            neg_idx = neg_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_idx) == 0 or len(neg_idx) == 0:
                continue

            d_ap = dist_mat[i, pos_idx]      # anchor-positive distances
            d_an = dist_mat[i, neg_idx]      # anchor-negative distances

            if self.mining == "hard":
                # hardest positive (max dist) กับ hardest negative (min dist)
                ap = d_ap.max()
                an = d_an.min()
                loss = torch.relu(ap - an + self.margin)
                losses.append(loss)

            elif self.mining == "semi_hard":
                ap = d_ap.max()
                # semi-hard: negative ที่ไกลกว่า positive แต่ยังอยู่ในระยะ margin
                semi_hard_mask = (d_an > ap) & (d_an < ap + self.margin)
                candidates = d_an[semi_hard_mask]
                an = candidates.min() if len(candidates) > 0 else d_an.min()
                loss = torch.relu(ap - an + self.margin)
                losses.append(loss)

            else:  # "all" -> ใช้ทุกคู่ที่เป็นไปได้ (batch-all)
                ap_all = d_ap.unsqueeze(1)                   # (P,1)
                an_all = d_an.unsqueeze(0)                   # (1,N)
                triplet_loss = torch.relu(ap_all - an_all + self.margin)
                valid = triplet_loss[triplet_loss > 0]
                if len(valid) > 0:
                    losses.append(valid.mean())

        if len(losses) == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        return torch.stack(losses).mean()

    def forward_triplet(self, anchor_emb: torch.Tensor, positive_emb: torch.Tensor,
                         negative_emb: torch.Tensor):
        """
        ใช้เมื่อ anchor/positive/negative ถูกจับคู่มาแล้วล่วงหน้า (จาก CSV ที่
        preprocess_readydata_multi.py สร้างไว้ — mining ทำ offline แล้ว ไม่ต้อง
        mining ซ้ำใน batch อีก) — ไม่ต้องใช้ label เพราะ triplet ถูกกำหนดมาชัดเจนแล้ว
        """
        d_ap = 1.0 - (anchor_emb * positive_emb).sum(dim=1)   # cosine distance ต่อคู่
        d_an = 1.0 - (anchor_emb * negative_emb).sum(dim=1)
        loss = torch.relu(d_ap - d_an + self.margin)
        return loss.mean()
