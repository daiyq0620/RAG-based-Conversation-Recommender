import os
import json
from typing import List, Optional
import numpy as np
from retriever import Retriever
from index_utils import load_faiss_index, load_embeddings, load_metadata, set_seed


def call_openai_completion(prompt: str, model: str = "gpt-3.5-turbo", max_tokens: int = 256) -> str:
    """Simple OpenAI ChatCompletion wrapper. Requires OPENAI_API_KEY in env.
    Falls back to returning the prompt if OpenAI not configured.
    """
    try:
        import openai
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            return "OPENAI_API_KEY not found in environment. Prompt built:\n\n" + prompt
        openai.api_key = key
        # chat completion format
        response = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"OpenAI call failed or OpenAI not installed: {e}\n\nPrompt:\n" + prompt


class RAG:
    def __init__(self, index_path: str, embeddings_path: str, metadata_path: str, model_name: str = "all-mpnet-base-v2", device: str = "cpu"):
        set_seed(42)
        self.index = load_faiss_index(index_path)
        self.embeddings = load_embeddings(embeddings_path)
        self.metadata = load_metadata(metadata_path)
        # Ensure embeddings are normalized for inner-product cosine
        # (Assume saved normalized; if not, call normalize here.)
        self.retriever = Retriever(self.index, self.embeddings, self.metadata, model_name=model_name, device=device)

    def build_context(self, docs: List[dict], max_chars: int = 1500) -> str:
        """Concatenate retrieved docs with provenance. Truncate to max_chars."""
        parts = []
        total = 0
        for i, d in enumerate(docs):
            text = d.get("review_text") or d.get("text") or ""
            meta = []
            if "product_id" in d:
                meta.append(f"product_id={d['product_id']}")
            if "star_rating" in d:
                meta.append(f"star={d['star_rating']}")
            header = f"[SRC {d.get('_id', i)} {' '.join(meta)}]"
            chunk = f"{header}\n{text}\n"
            if total + len(chunk) > max_chars:
                break
            parts.append(chunk)
            total += len(chunk)
        return "\n---\n".join(parts)

    def answer(self, query: str, top_k: int = 5, filter_dict: Optional[dict] = None, mmr: bool = True, llm_model: str = "gpt-3.5-turbo") -> dict:
        docs = self.retriever.retrieve(query, top_k=top_k, filter_dict=filter_dict, mmr=mmr)
        context = self.build_context(docs)
        prompt = f"You are an assistant. Use the following reviews as context to answer the question.\n\nCONTEXT:\n{context}\n\nQUESTION: {query}\n\nAnswer concisely and cite sources like [SRC id]."
        gen = call_openai_completion(prompt, model=llm_model)
        return {"query": query, "context": context, "answer": gen, "docs": docs}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a simple RAG query against saved index/assets")
    parser.add_argument("--index", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    rag = RAG(args.index, args.embeddings, args.metadata)
    out = rag.answer(args.query, top_k=args.topk)
    print(json.dumps(out, ensure_ascii=False, indent=2))
