from src.losses.triplet_loss import TripletLoss
from src.losses.contrastive_loss import ContrastiveLoss


def build_loss(cfg):
    """สลับ loss ได้ที่ config.yaml -> loss.type: 'triplet' | 'contrastive'"""
    loss_type = cfg.loss.type.lower()

    if loss_type == "triplet":
        return TripletLoss(
            margin=cfg.loss.triplet.margin,
            mining=cfg.loss.triplet.mining,
        )
    elif loss_type == "contrastive":
        return ContrastiveLoss(
            margin=cfg.loss.contrastive.margin,
            pos_weight=cfg.loss.contrastive.pos_weight,
            neg_weight=cfg.loss.contrastive.neg_weight,
        )
    else:
        raise ValueError(f"ไม่รู้จัก loss.type: {loss_type} (ใช้ 'triplet' หรือ 'contrastive')")
