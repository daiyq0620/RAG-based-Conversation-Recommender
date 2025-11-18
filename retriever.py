from typing import List, Optional, Dict
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import pandas as pd

from index_utils import normalize_embeddings


def mmr_rerank(query_emb: np.ndarray, doc_embs: np.ndarray, doc_texts: List[str], k: int = 5, lambda_mult: float = 0.7):
    """Simple MMR re-ranking implementation.
    Returns list of selected indices (relative to doc_embs) in the chosen order.
    """
    if len(doc_texts) == 0:
        return []
    selected = []
    unselected = list(range(len(doc_texts)))
    # compute similarity matrices
    doc_sim = cosine_similarity(doc_embs, doc_embs)
    query_sim = cosine_similarity(doc_embs, query_emb)
    # first select the highest scoring by query similarity
    first = int(np.argmax(query_sim))
    selected.append(first)
    unselected.remove(first)

    while len(selected) < min(k, len(doc_texts)):
        scores = []
        for idx in unselected:
            relevance = query_sim[idx, 0]
            diversity = max([doc_sim[idx, s] for s in selected]) if selected else 0
            score = lambda_mult * relevance - (1 - lambda_mult) * diversity
            scores.append((score, idx))
        scores.sort(reverse=True)
        chosen = scores[0][1]
        selected.append(chosen)
        unselected.remove(chosen)

    return selected


class Retriever:
    def __init__(self, index, embeddings: np.ndarray, metadata: List[dict], model_name: str = "all-mpnet-base-v2", device: str = "cpu"):
        """index: FAISS index (expect inner-product on normalized vectors)
           embeddings: numpy array of normalized embeddings (N, d)
           metadata: list of dicts (length N) with fields like 'review_text', 'product_id', 'star_rating', 'date'
        """
        self.index = index
        self.embeddings = embeddings
        self.metadata = pd.DataFrame(metadata)
        self.model = SentenceTransformer(model_name, device=device)

    def _apply_metadata_filter(self, candidate_ids: List[int], filter_dict: Optional[Dict]) -> List[int]:
        if not filter_dict:
            return candidate_ids
        df = self.metadata.iloc[candidate_ids]
        mask = np.ones(len(df), dtype=bool)
        for k, v in filter_dict.items():
            if k in df.columns:
                mask = mask & (df[k] == v)
        return list(df[mask].index)

    def retrieve(self, query: str, top_k: int = 10, filter_dict: Optional[Dict] = None, mmr: bool = False) -> List[dict]:
        # encode
        q_emb = self.model.encode([query], convert_to_numpy=True)
        q_emb = q_emb.astype(np.float32)
        # normalize for inner-product cosine
        q_emb = normalize_embeddings(q_emb)

        search_k = min(max(top_k * 4, top_k + 10), self.embeddings.shape[0])
        D, I = self.index.search(q_emb, search_k)
        candidate_ids = [int(i) for i in I[0] if i != -1]

        # apply metadata filter (if any)
        if filter_dict:
            candidate_ids = self._apply_metadata_filter(candidate_ids, filter_dict)

        if len(candidate_ids) == 0:
            return []

        # create arrays for reranking
        cand_embs = self.embeddings[candidate_ids]
        if mmr:
            selected_rel = mmr_rerank(q_emb, cand_embs, [self.metadata.iloc[i]['review_text'] for i in candidate_ids], k=top_k)
            selected_ids = [candidate_ids[i] for i in selected_rel]
        else:
            # compute cosine similarity to order reliably
            sims = cosine_similarity(q_emb, cand_embs)[0]
            order = np.argsort(-sims)[:top_k]
            selected_ids = [candidate_ids[i] for i in order]

        results = []
        for sid in selected_ids:
            row = dict(self.metadata.iloc[sid])
            row.update({"_id": int(sid)})
            results.append(row)

        return results
