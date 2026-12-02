"""
Encoder (Trained Model) ตาม diagram:
    input image -> Encoder -> embedding vector (L2-normalized)

รองรับ 8 backbone สลับได้ผ่าน config.yaml (model.backbone) โดยไม่ต้องแก้โค้ด:
    resnet50, efficientnet_b0, mobilenet_v2, vgg16          -> โหลดจาก torchvision
    vit_b16, swin_b, deit_b, beit_base                       -> โหลดจาก timm

ทุก backbone ต่อท้ายด้วย projection head เดียวกัน -> embedding_dim ที่ config กำหนด
เพื่อให้ downstream (loss / FAISS / metrics) ใช้ pipeline เดียวกันได้หมด ไม่ต้องสนใจว่า backbone ไหนอยู่ข้างใน
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

try:
    import timm
    _TIMM_AVAILABLE = True
except ImportError:
    _TIMM_AVAILABLE = False


# ต่อชื่อ backbone ใน config -> วิธีสร้างโมเดลจริง
# torchvision backbones ใช้ key "tv", timm backbones ใช้ key "timm"
_BACKBONE_REGISTRY = {
    "resnet50":        {"source": "tv",   "builder": "resnet50",     "weights": "ResNet50_Weights"},
    "efficientnet_b0":  {"source": "tv",   "builder": "efficientnet_b0", "weights": "EfficientNet_B0_Weights"},
    "mobilenet_v2":     {"source": "tv",   "builder": "mobilenet_v2", "weights": "MobileNet_V2_Weights"},
    "vgg16":            {"source": "tv",   "builder": "vgg16",        "weights": "VGG16_Weights"},
    "vit_b16":          {"source": "timm", "builder": "vit_base_patch16_224"},
    "swin_b":           {"source": "timm", "builder": "swin_base_patch4_window7_224"},
    "deit_b":           {"source": "timm", "builder": "deit_base_patch16_224"},
    "beit_base":        {"source": "timm", "builder": "beit_base_patch16_224"},
}


def _build_torchvision_backbone(name: str, pretrained: bool, weights_path: str = None):
    spec = _BACKBONE_REGISTRY[name]
    builder_fn = getattr(tvm, spec["builder"])

    if pretrained and weights_path:
        # --- โหลด weight offline จากไฟล์ .pth ในเครื่อง (ไม่ดาวน์โหลดจากอินเทอร์เน็ต) ---
        import os
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"ไม่พบไฟล์ pretrained weight: {weights_path}\n"
                f"ต้องดาวน์โหลดไฟล์ .pth มาวางไว้ก่อน"
            )
        model = builder_fn(weights=None)  # สร้างโครงสร้างเปล่า ไม่โหลดจากอินเทอร์เน็ต
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"[INFO] โหลด pretrained weight offline จาก: {weights_path}")
    elif pretrained:
        # --- โหมดเดิม: ดาวน์โหลดจากอินเทอร์เน็ตผ่าน torchvision (ต้องมีเน็ต) ---
        weights_enum = getattr(tvm, spec["weights"])
        weights = weights_enum.DEFAULT
        model = builder_fn(weights=weights)
    else:
        model = builder_fn(weights=None)

    # ตัด classification head ทิ้ง แล้วดึง in_features ของแต่ละสถาปัตยกรรม
    if name == "resnet50":
        in_features = model.fc.in_features         # 2048
        model.fc = nn.Identity()
    elif name == "efficientnet_b0":
        in_features = model.classifier[1].in_features   # 1280
        model.classifier = nn.Identity()
    elif name == "mobilenet_v2":
        in_features = model.classifier[1].in_features   # 1280
        model.classifier = nn.Identity()
    elif name == "vgg16":
        in_features = model.classifier[0].in_features    # 25088 (VGG ไม่มี global pool ก่อน FC)
        model.classifier = nn.Identity()
    else:
        raise ValueError(f"ไม่รู้จัก torchvision backbone: {name}")

    return model, in_features


def _build_timm_backbone(name: str, pretrained: bool, weights_path: str = None):
    if not _TIMM_AVAILABLE:
        raise ImportError(
            "ต้องติดตั้ง timm ก่อนใช้ backbone นี้: pip install timm>=0.9.12"
        )
    spec = _BACKBONE_REGISTRY[name]
    if pretrained and weights_path:
        import os
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"ไม่พบไฟล์ pretrained weight: {weights_path}")
        # สร้างโครงเปล่า (pretrained=False กัน timm พยายามโหลดออนไลน์) แล้ว load state_dict เองจากไฟล์
        model = timm.create_model(spec["builder"], pretrained=False, num_classes=0)
        state_dict = torch.load(weights_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"[INFO] โหลด pretrained weight offline จาก: {weights_path}")
    else:
        # num_classes=0 -> timm จะตัด head ให้อัตโนมัติ คืน pooled feature ตรงๆ
        model = timm.create_model(spec["builder"], pretrained=pretrained, num_classes=0)
    in_features = model.num_features
    return model, in_features


def _build_backbone(name: str, pretrained: bool, weights_path: str = None):
    if name not in _BACKBONE_REGISTRY:
        available = ", ".join(_BACKBONE_REGISTRY.keys())
        raise ValueError(f"ไม่รู้จัก model.backbone: '{name}' — ใช้ได้: {available}")

    source = _BACKBONE_REGISTRY[name]["source"]
    if source == "tv":
        return _build_torchvision_backbone(name, pretrained, weights_path)
    else:
        return _build_timm_backbone(name, pretrained, weights_path)


class Encoder(nn.Module):
    """
    Encoder (Trained Model) ตาม diagram — backbone-agnostic
    backbone ไหนก็ตาม สุดท้ายจะได้ embedding ขนาด embedding_dim ที่ normalize แล้วเหมือนกันหมด
    """

    def __init__(self, backbone_name: str, embedding_dim: int = 512,
                 pretrained: bool = True, freeze_backbone: bool = False,
                 weights_path: str = None):
        super().__init__()
        self.backbone_name = backbone_name

        self.backbone, in_features = _build_backbone(backbone_name, pretrained, weights_path)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Projection head: in_features -> embedding_dim (เหมือนกันทุก backbone)
        hidden_dim = max(in_features // 2, embedding_dim)
        self.projection = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x, normalize: bool = True):
        feat = self.backbone(x)
        if feat.dim() > 2:            # เผื่อ backbone บางตัวคืน feature map ไม่ใช่ vector
            feat = torch.flatten(feat, 1)
        emb = self.projection(feat)
        if normalize:
            emb = F.normalize(emb, p=2, dim=1)   # L2-normalize -> พร้อมสำหรับ cosine sim / FAISS IP
        return emb


def build_encoder(cfg) -> Encoder:
    # pretrained_weights_path เป็น optional — ถ้าไม่ตั้งใน config จะ fallback ไปโหลดออนไลน์แบบเดิม
    weights_path = cfg.model.get("pretrained_weights_path", None)
    encoder = Encoder(
        backbone_name=cfg.model.backbone,
        embedding_dim=cfg.model.embedding_dim,
        pretrained=cfg.model.pretrained,
        freeze_backbone=cfg.model.freeze_backbone,
        weights_path=weights_path,
    )
    # exp2: gradient checkpointing (ผลคำนวณเหมือนเดิม แต่ไม่เก็บ activation ทุกชั้น -> VRAM ลดมาก, เทรนช้าลง ~20-30%)
    if cfg.model.get("grad_checkpointing", False) and hasattr(encoder.backbone, "set_grad_checkpointing"):
        encoder.backbone.set_grad_checkpointing(True)
        print("[INFO] เปิด gradient checkpointing ของ backbone")
    return encoder


def list_available_backbones():
    return list(_BACKBONE_REGISTRY.keys())
