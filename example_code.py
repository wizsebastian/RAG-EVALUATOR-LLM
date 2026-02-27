# rag_local.py
import os
import json
import math
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import fitz  # PyMuPDF
from tqdm import tqdm
from typing import List, Dict

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma")  # recomendado
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gpt-oss:20b")  # o el que tengas local

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "documents"

# -------- PDF -> texto --------
def extract_text_from_pdf(path: str) -> List[Dict]:
    """Devuelve lista de {'page': int, 'text': str}"""
    doc = fitz.open(path)
    pages = []
    for i in range(len(doc)):
        text = doc[i].get_text("text")
        pages.append({"page": i+1, "text": text})
    return pages

# -------- chunking --------
def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    """Split por caracteres manteniendo solapamiento"""
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end >= len(text):
            break
        start = end - overlap
    return chunks

# -------- Ollama embeddings --------
def embed_texts_ollama(texts: List[str], model: str = OLLAMA_EMBED_MODEL) -> List[List[float]]:
    url = f"{OLLAMA_URL}/api/embed"
    embeddings = []
    # Ollama acepta batch (un array input), pero la API simple acepta single input; hacemos por item para simplicidad
    for t in texts:
        r = requests.post(url, json={"model": model, "input": t})
        r.raise_for_status()
        data = r.json()
        # formato: {"model": "...", "embeddings": [[...]], ...}
        emb = data.get("embeddings")
        if emb is None:
            raise RuntimeError(f"Respuesta inesperada de Ollama: {data}")
        embeddings.append(emb[0])
    return embeddings

# -------- Qdrant client & upload --------
def ensure_collection(client: QdrantClient, name: str, vector_size: int, distance=Distance.COSINE):
    # Crear colección si no existe
    collections = client.get_collections().collections
    if not any(c.name == name for c in collections):
        client.recreate_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )

def upsert_chunks_to_qdrant(client: QdrantClient, collection_name: str, items: List[Dict]):
    # items: [{'id': str, 'vector': [...], 'payload': {...}}]
    points = [PointStruct(id=item["id"], vector=item["vector"], payload=item["payload"]) for item in items]
    # upsert en batches
    BATCH = 128
    for i in range(0, len(points), BATCH):
        client.upsert(collection_name=collection_name, points=points[i:i+BATCH])

# -------- Indexar carpeta de PDFs --------
def index_pdf_folder(folder: str):
    q = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    next_id = 1
    all_items = []
    for fname in os.listdir(folder):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(folder, fname)
        pages = extract_text_from_pdf(path)
        for p in pages:
            chunks = chunk_text(p["text"], max_chars=1200, overlap=200)
            # embed cada chunk
            embs = embed_texts_ollama(chunks)
            for idx, (chunk, emb) in enumerate(zip(chunks, embs)):
                item = {
                    "id": f"{fname}::p{p['page']}::c{idx}",
                    "vector": emb,
                    "payload": {
                        "source": fname,
                        "page": p["page"],
                        "chunk_index": idx,
                        "text": chunk[:2000]  # guárdalo (o un summary) para mostrar
                    }
                }
                all_items.append(item)
        print(f"Indexado {fname}, chunks: {len(all_items)} so far")
    if not all_items:
        raise RuntimeError("No se encontró contenido para indexar.")
    # asegurar colección con el tamaño vector correcto (tomamos el tamaño del primer vector)
    vector_size = len(all_items[0]["vector"])
    ensure_collection(q, COLLECTION_NAME, vector_size)
    upsert_chunks_to_qdrant(q, COLLECTION_NAME, all_items)
    print("Indexación completada. Total puntos:", len(all_items))

# -------- Búsqueda y RAG --------
def search_qdrant(query: str, top_k: int = 5):
    q = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    q_emb = embed_texts_ollama([query])[0]
    hits = q.search(collection_name=COLLECTION_NAME, query_vector=q_emb, limit=top_k)
    # hits contiene payload y score
    return hits

def assemble_rag_prompt(query: str, hits) -> str:
    pieces = []
    for h in hits:
        payload = h.payload or {}
        txt = payload.get("text", "")
        src = payload.get("source", "unknown")
        page = payload.get("page", -1)
        pieces.append(f"### source: {src} (page {page})\n{txt}\n")
    context = "\n---\n".join(pieces)
    prompt = f"""You are a helpful assistant. Use the following extracted document fragments to answer the question as precisely as possible.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"""
    return prompt

def generate_answer_ollama(prompt: str, model: str = OLLAMA_CHAT_MODEL, max_tokens: int = 512):
    url = f"{OLLAMA_URL}/api/chat"
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    r = requests.post(url, json=payload)
    r.raise_for_status()
    data = r.json()
    # obtén la respuesta (formato puede variar según versión)
    # intento común:
    msg = data.get("message", {}).get("content") or data.get("output") or str(data)
    return msg

# -------- ejemplo simple de uso --------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-folder", help="Carpeta con PDFs para indexar")
    ap.add_argument("--query", help="Hacer una consulta sobre los documentos")
    args = ap.parse_args()
    if args.index_folder:
        index_pdf_folder(args.index_folder)
    if args.query:
        hits = search_qdrant(args.query, top_k=5)
        prompt = assemble_rag_prompt(args.query, hits)
        ans = generate_answer_ollama(prompt)
        print("=== RESPUESTA ===\n", ans)
