
# Conversational Recommendation 

## What & Why

This repository provides a compact, reproducible implementation of a Retrieval-Augmented Generation (RAG) pipeline built around product reviews. It demonstrates how to turn a corpus of reviews into a searchable semantic index, retrieve relevant evidence for a user query, and condition a generative model on that evidence to produce grounded answers.

## Related work & Dataset

To support model development we use the Amazon Product Review dataset available on Hugging Face. The full corpus contains hundreds of millions of reviews; to keep experiments focused and feasible we narrow the scope to the **Appliances** category. Appliances are high-consideration purchases often discussed in detail and contain reviews with meaningful sentiment signals.

## Preprocessing Summary

To ensure high-quality inputs for embedding, retrieval, and generation, we applied the following preprocessing steps to the raw reviews:

- Filtering: removed reviews missing main text or title; removed duplicate entries (~22,000 duplicates).
- Minimum length: kept reviews with at least five words to ensure sufficient semantic signal.
- Normalization: lowercased text and stripped punctuation for consistent tokenization and embedding.

After preprocessing the Appliances subset, the working dataset contains approximately **900,000** reviews. 

## What this project does

- Builds dense vector embeddings from text reviews using a Sentence-Transformers model.
- Indexes embeddings with FAISS for fast semantic retrieval.
- Provides metadata-aware retrieval (filter by product id, star rating, date) and a simple MMR re-ranker for diversity.
- Shows how to assemble retrieved passages into a context and call an LLM to generate an answer (RAG).
- Persists index assets and metadata for fast reload and reproducible experiments.

## Key features

- Embedding + normalization helpers (`index_utils.py`).
- FAISS index build/load/save with optional IVF (`IndexFlatIP` for cosine via inner product).
- Retriever with metadata filtering and a lightweight MMR re-ranker (`retriever.py`).
- Small RAG wrapper that builds context and calls an LLM (OpenAI by default) with a CLI entrypoint (`main.py`).
- Example notebook that demonstrates preprocessing, TF-IDF analysis, embedding, and semantic search.

## How it works (high level)

- Preprocess raw reviews and optionally chunk long texts.
- Embed texts with a Sentence-Transformers model (e.g. `all-mpnet-base-v2`) and L2-normalize vectors.
- Build a FAISS index (inner-product) and persist embeddings + metadata.
- On a query: encode the query, search FAISS, optionally filter by metadata, re-rank with MMR or a cross-encoder, then assemble a short context.
- Pass the context + query to an LLM to generate a grounded answer and return citations.

## Files of interest

- `index_utils.py` — embedding helpers, index build/save/load, seed control.
- `retriever.py` — `Retriever` class (metadata-filtering, MMR).
- `main.py` — RAG runner and simple OpenAI-backed generation; CLI included.
- `Coversational_Rec_System_Combined.ipynb` — merged notebook for step-by-step exploration and demo.



