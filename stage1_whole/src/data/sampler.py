"""
PK Sampler: สุ่ม P classes x K samples ต่อ batch
จำเป็นสำหรับ Triplet / Contrastive loss เพื่อให้ทุก batch
มี positive pair (class เดียวกัน) แน่นอน
"""
import random
import numpy as np
from torch.utils.data import Sampler


class PKSampler(Sampler):
    def __init__(self, labels, p_classes: int, k_samples: int):
        self.labels = np.array(labels)
        self.p = p_classes
        self.k = k_samples
        self.classes = np.unique(self.labels)

        self.class_to_indices = {
            c: np.where(self.labels == c)[0].tolist() for c in self.classes
        }
        # ตัด class ที่มีภาพน้อยกว่า k ออก (ไม่พอทำ positive pair)
        self.usable_classes = [
            c for c in self.classes if len(self.class_to_indices[c]) >= self.k
        ]
        if len(self.usable_classes) < self.p:
            raise ValueError(
                f"จำนวน class ที่มี sample >= k_samples ({len(self.usable_classes)}) "
                f"น้อยกว่า p_classes ({self.p}) — ลด p_classes หรือ k_samples ใน config"
            )

        self.batch_size = self.p * self.k
        self.num_batches = len(self.labels) // self.batch_size

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            chosen_classes = random.sample(self.usable_classes, self.p)
            for c in chosen_classes:
                idxs = self.class_to_indices[c]
                replace = len(idxs) < self.k
                chosen = np.random.choice(idxs, size=self.k, replace=replace)
                batch.extend(chosen.tolist())
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches
