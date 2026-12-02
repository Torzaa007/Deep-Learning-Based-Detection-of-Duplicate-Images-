"""
สร้างและ query FAISS index (ตามรูป diagram: "cosine sim กับ FAISS")
ใช้ IndexFlatIP (Inner Product) กับ embedding ที่ L2-normalize แล้ว
=> Inner Product ของ vector ที่ normalize แล้ว = Cosine Similarity พอดี
"""
import os
import numpy as np
import faiss


def _resolve_path(template: str, cfg) -> str:
    """
    แก้บั๊ก: index_save_path/labels_save_path ใน config เป็น template string
    เช่น "outputs/faiss_index/gallery_fold{fold}_{index_type}.index"
    แต่ไม่เคยมีจุดไหนในโค้ดเรียก .format() ให้จริง ทำให้ทุก fold ทุก index_type
    เขียนทับไฟล์เดียวกัน (ชื่อไฟล์มี {fold}/{index_type} เป็นตัวหนังสือดิบๆ ไม่ถูกแทนค่า)
    ฟังก์ชันนี้ resolve ให้ถูกต้องตาม cfg.train.active_fold และ cfg.faiss.index_type ปัจจุบัน
    """
    return template.format(
        fold=cfg.train.active_fold,
        index_type=cfg.faiss.index_type,
    )


def build_faiss_index(embeddings: np.ndarray, cfg):
    dim = embeddings.shape[1]
    index_type = cfg.faiss.index_type

    if index_type == "flat_ip":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "ivf_flat":
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, cfg.faiss.nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings.astype("float32"))
        # nprobe = จำนวน cluster ที่จะค้นหาต่อ query (default ของ FAISS คือ 1 ซึ่งน้อยเกินไป
        # ทำให้ recall แย่ลงมากเมื่อเทียบกับ flat_ip แบบ exhaustive search)
        index.nprobe = getattr(cfg.faiss, "nprobe", 1)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    else:
        raise ValueError(f"ไม่รู้จัก faiss.index_type: {index_type}")

    index.add(embeddings.astype("float32"))
    return index


def save_index(index, labels: np.ndarray, cfg, paths: np.ndarray = None):
    index_path = _resolve_path(cfg.faiss.index_save_path, cfg)
    labels_path = _resolve_path(cfg.faiss.labels_save_path, cfg)

    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    np.save(labels_path, labels)
    print(f"[INFO] บันทึก FAISS index -> {index_path}")
    print(f"[INFO] บันทึก labels     -> {labels_path}")
    if paths is not None:
        paths_save_path = labels_path.replace("_labels.npy", "_paths.npy")
        np.save(paths_save_path, paths)
        print(f"[INFO] บันทึก paths      -> {paths_save_path}")


def load_index(cfg):
    index_path = _resolve_path(cfg.faiss.index_save_path, cfg)
    labels_path = _resolve_path(cfg.faiss.labels_save_path, cfg)

    index = faiss.read_index(index_path)
    if cfg.faiss.index_type == "ivf_flat":
        # ตั้ง nprobe ใหม่ทุกครั้งที่โหลด กันกรณีอยากปรับค่าทีหลังโดยไม่ต้อง build index ใหม่
        index.nprobe = getattr(cfg.faiss, "nprobe", 1)
    labels = np.load(labels_path)
    paths_save_path = labels_path.replace("_labels.npy", "_paths.npy")
    paths = np.load(paths_save_path, allow_pickle=True) if os.path.exists(paths_save_path) else None
    return index, labels, paths


def search(index, query_embeddings: np.ndarray, top_k: int = 10):
    """คืนค่า (similarities, indices) ของ top_k ผลลัพธ์ที่ใกล้ที่สุด"""
    sims, idxs = index.search(query_embeddings.astype("float32"), top_k)
    return sims, idxs


def dense_similarity_matrix(query_emb: np.ndarray, gallery_emb: np.ndarray, cfg) -> np.ndarray:
    """สร้าง FAISS index จาก gallery_emb ตาม cfg.faiss (index_type เดียวกับที่ใช้จริงตอน build_index/query)
    แล้ว search แบบ full (top_k = ขนาด gallery ทั้งหมด) คืนค่าเป็น dense similarity matrix
    รูปทรง (Nq, Ng) ที่เรียงลำดับตาม index เดิม (ไม่ใช่เรียงตาม rank) เพื่อให้ metrics.py เอาไปใช้ต่อได้
    เหมือนกับตอนคูณ embedding matrix ตรงๆ แต่คราวนี้ผ่าน FAISS จริง (รวม flat_ip/ivf_flat/hnsw ตาม config)
    """
    index = build_faiss_index(gallery_emb, cfg)
    n_gallery = gallery_emb.shape[0]
    sims, idxs = search(index, query_emb, top_k=n_gallery)

    n_query = query_emb.shape[0]
    # ใช้ -1.0 (ขอบเขตต่ำสุดจริงของ cosine similarity) แทน -inf เป็นค่า default
    # เพราะ ivf_flat/hnsw เป็น approximate search อาจหาไม่ครบทุกคู่ (โดยเฉพาะ nprobe < nlist)
    # -inf จะทำให้ roc_auc_score() ของ sklearn crash (ไม่รับ infinity)
    # ส่วน -1.0 มีความหมายถูกต้องอยู่แล้ว: คู่ที่ index หาไม่เจอ = "ต่างกันที่สุดเท่าที่เป็นไปได้"
    # ซึ่งสอดคล้องกับพฤติกรรมจริงของ approximate search (ถ้าหาไม่เจอ = ไม่ถูก retrieve ขึ้นมา)
    sim_matrix = np.full((n_query, n_gallery), -1.0, dtype=np.float32)
    for i in range(n_query):
        row_idxs = idxs[i]
        row_sims = sims[i]
        valid = row_idxs >= 0  # ivf_flat/hnsw บาง config อาจคืน -1 ถ้าหาไม่ครบ (แทบไม่เกิดตอน top_k=ntotal)
        sim_matrix[i, row_idxs[valid]] = row_sims[valid]
    return sim_matrix


def threshold_filter(sims: np.ndarray, idxs: np.ndarray, threshold: float):
    """กรองผลลัพธ์ที่ similarity >= threshold (ตาม diagram box 'threshold')"""
    results = []
    for row_sims, row_idxs in zip(sims, idxs):
        mask = row_sims >= threshold
        results.append((row_idxs[mask], row_sims[mask]))
    return results