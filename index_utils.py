import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Optional, Tuple


def set_seed(seed: int = 42):
    """Set seeds for reproducibility."""
    import random
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        # torch optional
        pass
    np.random.seed(seed)
    random.seed(seed)


def embed_texts(model_name: str, texts: List[str], batch_size: int = 64, device: str = "cpu") -> np.ndarray:
    """Encode a list of texts using SentenceTransformers and return numpy array of embeddings.

    Model is loaded inside the function to keep this utility self-contained.
    """
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    return embeddings


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings (in-place copy) for cosine with inner-product index."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embeddings / norms


def build_faiss_index(embeddings: np.ndarray, use_ivf: bool = False, nlist: int = 100) -> faiss.Index:
    """Build a FAISS index. If use_ivf=True, build an IndexIVFFlat (faster at scale).

    Embeddings are expected to be float32. For cosine similarity use IndexFlatIP with normalized vectors.
    """
    d = embeddings.shape[1]
    if use_ivf:
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        # train then add
        index.train(embeddings)
        index.add(embeddings)
    else:
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)
    return index


def save_faiss_index(index: faiss.Index, path: str):
    faiss.write_index(index, path)


def load_faiss_index(path: str) -> faiss.Index:
    return faiss.read_index(path)


def save_embeddings(embeddings: np.ndarray, path: str):
    np.save(path, embeddings)


def load_embeddings(path: str) -> np.ndarray:
    return np.load(path)


def save_metadata(metadata: List[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def load_metadata(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def persist_index_assets(index: faiss.Index,
                          embeddings: Optional[np.ndarray],
                          metadata: Optional[List[dict]],
                          out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    save_faiss_index(index, os.path.join(out_dir, "index.faiss"))
    if embeddings is not None:
        save_embeddings(embeddings, os.path.join(out_dir, "embeddings.npy"))
    if metadata is not None:
        save_metadata(metadata, os.path.join(out_dir, "metadata.json"))
