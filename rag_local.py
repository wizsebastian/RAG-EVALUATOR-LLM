import os
import argparse
import hashlib
import logging
import sys
import threading
import time
import json
import math
import shutil
from datetime import datetime, timezone
from typing import Dict, List, Any, Tuple

import requests
import pymupdf as fitz
from requests.adapters import HTTPAdapter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    PointStruct,
    VectorParams,
)
from urllib3.util.retry import Retry

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gpt-oss:20b")
GEMINI_API = os.getenv("GEMINI_API", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
)
RAG_STRICT_INSPECTOR = os.getenv("RAG_STRICT_INSPECTOR", "0").lower() in {
    "1",
    "true",
    "yes",
}

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "documents-rag")
LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("rag_local")

DEFAULT_EVAL_MODELS = [
    "gpt-oss:20b",
    "gpt-oss:120b",
    "qwen2:7b",
    "deepseek-r1:1.5b",
]


def mask_secret(value: str, show: int = 4) -> str:
    if not value:
        return "<empty>"
    if len(value) <= show:
        return "*" * len(value)
    return "*" * (len(value) - show) + value[-show:]


def create_retry_session() -> requests.Session:
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "rag-local/1.0"})
    return session


HTTP = create_retry_session()


def validate_gemini_inspector_api() -> Tuple[bool, str]:
    """Valida configuración y acceso del inspector de recomendación (Gemini)."""
    if not GEMINI_API:
        return False, "GEMINI_API no está definida."
    if not GEMINI_API.startswith("AIza") or len(GEMINI_API) < 20:
        return False, "GEMINI_API no parece válida por formato."
    if not GEMINI_BASE_URL.startswith("https://"):
        return False, "GEMINI_BASE_URL debe iniciar con https://"

    check_url = f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}?key={GEMINI_API}"
    try:
        r = HTTP.get(check_url, timeout=20)
        if r.status_code >= 400:
            try:
                detail = r.json().get("error", {}).get("message", "").strip()
            except Exception:
                detail = r.text.strip()
            return (
                False,
                "API del inspector inválida o sin acceso al modelo "
                f"'{GEMINI_MODEL}' (status={r.status_code}). "
                f"Detalle: {detail or 'sin detalle'}",
            )
        return True, ""
    except requests.RequestException as exc:
        return (
            False,
            "No se pudo validar la API del inspector contra Gemini. "
            f"Error de red/HTTP: {exc}",
        )


ANSI = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "cyan": "\033[96m",
    "blue": "\033[94m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "magenta": "\033[95m",
    "red": "\033[91m",
    "gray": "\033[90m",
}


def log_step(emoji: str, message: str) -> None:
    logger.info("%s %s", emoji, message)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def print_pretty_json(data: Dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def style(text: str, *effects: str) -> str:
    return "".join(ANSI[e] for e in effects) + text + ANSI["reset"]


def term_width() -> int:
    return max(80, min(140, shutil.get_terminal_size((100, 24)).columns))


def separator(char: str = "─") -> str:
    return char * term_width()


def print_banner(title: str, subtitle: str) -> None:
    width = term_width()
    line = "═" * width
    print(style(line, "magenta"))
    print(style(title.center(width), "bold", "cyan"))
    print(style(subtitle.center(width), "gray"))
    print(style(line, "magenta"))


def print_panel(title: str, body: str, color: str = "blue") -> None:
    width = term_width()
    max_body_width = width - 6
    top = f"┌{'─' * (width - 2)}┐"
    title_line = f"│ {title[: max_body_width].ljust(width - 4)} │"
    print(style(top, color))
    print(style(title_line, color))
    print(style(f"├{'─' * (width - 2)}┤", color))
    for raw_line in body.splitlines() or [""]:
        line = raw_line
        while len(line) > max_body_width:
            segment = line[:max_body_width]
            print(style(f"│ {segment} │", color))
            line = line[max_body_width:]
        print(style(f"│ {line.ljust(max_body_width)} │", color))
    print(style(f"└{'─' * (width - 2)}┘", color))


def parse_models_arg(models_arg: str | None) -> List[str]:
    if not models_arg:
        return DEFAULT_EVAL_MODELS
    models = [m.strip() for m in models_arg.split(",") if m.strip()]
    if not models:
        raise ValueError("La lista de modelos no puede estar vacía.")
    return models


def format_table(headers: List[str], rows: List[List[str]]) -> str:
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    def make_row(cells: List[str]) -> str:
        return (
            "│ "
            + " │ ".join(c.ljust(col_widths[i]) for i, c in enumerate(cells))
            + " │"
        )

    top = "┌─" + "─┬─".join("─" * w for w in col_widths) + "─┐"
    mid = "├─" + "─┼─".join("─" * w for w in col_widths) + "─┤"
    bot = "└─" + "─┴─".join("─" * w for w in col_widths) + "─┘"

    lines = [top, make_row(headers), mid]
    lines.extend(make_row(r) for r in rows)
    lines.append(bot)
    return "\n".join(lines)


def _build_recommendation_fallback(results: List[Dict[str, Any]]) -> str:
    ok = [r for r in results if not r.get("error")]
    if not ok:
        return "Ningún modelo completó la respuesta exitosamente."

    # Score balanceado: premia velocidad y respuestas con contenido.
    # log(chars+1) evita sesgo extremo por respuestas muy largas.
    def score(r: Dict[str, Any]) -> float:
        elapsed = max(float(r["elapsed_seconds"]), 0.001)
        chars = max(int(r["chars"]), 0)
        return math.log(chars + 1.0) / elapsed

    best = max(ok, key=score)
    return (
        f"Recomendado: {best['model']} "
        f"(fallback local, tiempo={best['elapsed_seconds']:.2f}s, chars={best['chars']}, score={score(best):.3f})."
    )


def build_recommendation(query: str, results: List[Dict[str, Any]]) -> str:
    ok = [r for r in results if not r.get("error")]
    if not ok:
        return "Ningún modelo completó la respuesta exitosamente."

    if not GEMINI_API:
        return _build_recommendation_fallback(results)

    compact_results = [
        {
            "model": r["model"],
            "elapsed_seconds": round(float(r["elapsed_seconds"]), 3),
            "chars": int(r["chars"]),
            "answer": r["answer"],
        }
        for r in ok
    ]
    prompt = (
        "Eres un evaluador técnico de respuestas RAG.\n"
        "Debes recomendar UN SOLO modelo de esta lista, priorizando: "
        """
        1) relevancia respecto a la pregunta, 
        2) claridad/factualidad, 
        3) tiempo de respuesta.
        \n"""
        "Responde en una sola línea con este formato exacto:\n"
        """Recomendado: 
            {model: "", "recomendation"", justification:""}
            \n\n"""
        f"Pregunta:\n{query}\n\n"
        f"Resultados:\n{json.dumps(compact_results, ensure_ascii=False)}"
    )
    url = f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API}"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt,
                    }
                ]
            }
        ]
    }

    safe_key = mask_secret(GEMINI_API)
    try:
        log_step("♊", f"Solicitando recomendación a Gemini ({GEMINI_MODEL})")
        r = HTTP.post(url, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        text = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "")
            .strip()
        )
        if text:
            return text
        raise RuntimeError("Gemini devolvió respuesta vacía en el inspector.")
    except Exception as exc:
        logger.warning(
            "⚠️ Falló recomendación con Gemini (inspector). "
            "Se usará fallback local. "
            "model=%s, base_url=%s, api_key=%s, detalle=%s",
            GEMINI_MODEL,
            GEMINI_BASE_URL,
            safe_key,
            exc,
        )
        return _build_recommendation_fallback(results)


def to_qdrant_point_id(raw_id: str) -> int:
    """Convierte un id textual en uint64 estable para Qdrant."""
    digest = hashlib.blake2b(raw_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def extract_text_from_pdf(path: str) -> List[Dict[str, Any]]:
    """Devuelve lista de {'page': int, 'text': str}."""
    log_step("📄", f"Extrayendo texto de PDF: {path}")
    doc = fitz.open(path)
    pages: List[Dict[str, Any]] = []
    try:
        for i in range(len(doc)):
            text = doc[i].get_text("text")
            pages.append({"page": i + 1, "text": text})
    finally:
        doc.close()
    log_step("📚", f"Extracción completada. Páginas leídas: {len(pages)}")
    return pages


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    if max_chars <= 0:
        raise ValueError("max_chars debe ser mayor que 0")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap debe ser >= 0 y menor que max_chars")

    text = text.strip()
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def embed_texts_ollama(
    texts: List[str], model: str = OLLAMA_EMBED_MODEL
) -> List[List[float]]:
    if not texts:
        return []
    log_step("🧠", f"Generando embeddings ({len(texts)} textos) con modelo: {model}")
    url = f"{OLLAMA_URL}/api/embed"
    embeddings = []
    for t in texts:
        r = requests.post(url, json={"model": model, "input": t}, timeout=120)
        r.raise_for_status()
        data = r.json()
        emb = data.get("embeddings")
        if emb is None:
            raise RuntimeError(f"Respuesta inesperada de Ollama: {data}")
        embeddings.append(emb[0])
    log_step("✅", f"Embeddings generados: {len(embeddings)}")
    return embeddings


def ensure_collection(
    client: QdrantClient,
    name: str,
    vector_size: int,
    distance: Distance = Distance.COSINE,
) -> None:
    collections = client.get_collections().collections
    if not any(c.name == name for c in collections):
        log_step("🗂️", f"Creando colección Qdrant '{name}' (dim={vector_size})")
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
    else:
        log_step("🗂️", f"Colección Qdrant '{name}' ya existe")


def upsert_chunks_to_qdrant(
    client: QdrantClient, collection_name: str, items: List[Dict[str, Any]]
) -> None:
    points = [
        PointStruct(id=item["id"], vector=item["vector"], payload=item["payload"])
        for item in items
    ]
    log_step("📥", f"Insertando {len(points)} chunks en Qdrant")
    batch = 128
    for i in range(0, len(points), batch):
        client.upsert(collection_name=collection_name, points=points[i : i + batch])
    log_step("✅", "Upsert en Qdrant completado")


def collection_exists(client: QdrantClient, name: str) -> bool:
    collections = client.get_collections().collections
    return any(c.name == name for c in collections)


def build_pdf_path_filter(pdf_path: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(
                key="pdf_path",
                match=MatchValue(value=pdf_path),
            )
        ]
    )


def get_indexed_pdf_info(file_path: str) -> Dict[str, Any]:
    abs_path = os.path.abspath(file_path)
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    if not collection_exists(client, COLLECTION_NAME):
        return {
            "indexed": False,
            "pdf_name": os.path.basename(abs_path),
            "pdf_path": abs_path,
            "scanned_at": None,
            "chunks": 0,
        }

    pdf_filter = build_pdf_path_filter(abs_path)
    count_result = client.count(
        collection_name=COLLECTION_NAME, count_filter=pdf_filter, exact=True
    )
    chunks = int(count_result.count)

    if chunks == 0:
        return {
            "indexed": False,
            "pdf_name": os.path.basename(abs_path),
            "pdf_path": abs_path,
            "scanned_at": None,
            "chunks": 0,
        }

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=pdf_filter,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    payload = points[0].payload if points else {}

    return {
        "indexed": True,
        "pdf_name": payload.get("pdf_name", os.path.basename(abs_path)),
        "pdf_path": payload.get("pdf_path", abs_path),
        "scanned_at": payload.get("scanned_at"),
        "chunks": chunks,
    }


def index_pdf(file_path: str) -> Dict[str, Any]:
    abs_path = os.path.abspath(file_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"No existe el archivo: {abs_path}")

    scanned_at = now_utc_iso()
    pdf_name = os.path.basename(abs_path)
    log_step("🚀", f"Iniciando indexación: {pdf_name}")

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    all_items: List[Dict[str, Any]] = []
    pages = extract_text_from_pdf(abs_path)

    for p in pages:
        chunks = chunk_text(p["text"], max_chars=1200, overlap=200)
        log_step("✂️", f"Página {p['page']}: {len(chunks)} chunks")
        if not chunks:
            continue
        embs = embed_texts_ollama(chunks)
        for idx, (chunk, emb) in enumerate(zip(chunks, embs)):
            raw_id = f"{abs_path}::scan:{scanned_at}::p{p['page']}::c{idx}"
            item = {
                "id": to_qdrant_point_id(raw_id),
                "vector": emb,
                "payload": {
                    "raw_id": raw_id,
                    "pdf_name": pdf_name,
                    "pdf_path": abs_path,
                    "scanned_at": scanned_at,
                    "page": p["page"],
                    "chunk_index": idx,
                    "text": chunk[:2000],
                },
            }
            all_items.append(item)

    if not all_items:
        raise RuntimeError("No se encontró contenido útil para indexar.")

    vector_size = len(all_items[0]["vector"])
    ensure_collection(client, COLLECTION_NAME, vector_size)
    upsert_chunks_to_qdrant(client, COLLECTION_NAME, all_items)
    log_step(
        "🎯", f"Indexación finalizada para {pdf_name}. Total chunks: {len(all_items)}"
    )

    return {
        "indexed": True,
        "pdf_name": pdf_name,
        "pdf_path": abs_path,
        "scanned_at": scanned_at,
        "chunks": len(all_items),
    }


def search_qdrant(query: str, top_k: int = 5, pdf_path: str | None = None):
    log_step("🔎", f"Buscando en Qdrant (top_k={top_k}) para query: {query}")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    q_emb = embed_texts_ollama([query])[0]
    query_filter = build_pdf_path_filter(pdf_path) if pdf_path else None
    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_emb,
            query_filter=query_filter,
            limit=top_k,
        )
        hits = response.points
    elif hasattr(client, "search"):
        hits = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=q_emb,
            query_filter=query_filter,
            limit=top_k,
        )
    else:
        raise RuntimeError(
            "Tu versión de qdrant-client no soporta ni query_points ni search."
        )
    log_step("📌", f"Resultados recuperados de Qdrant: {len(hits)}")
    return hits


def assemble_rag_prompt(query: str, hits: List[Any]) -> str:
    log_step("🧩", f"Armando prompt RAG con {len(hits)} chunks")
    pieces = []
    for h in hits:
        payload = h.payload or {}
        txt = payload.get("text", "")
        src = payload.get("pdf_name", "unknown")
        page = payload.get("page", -1)
        scanned_at = payload.get("scanned_at", "unknown")
        pieces.append(
            f"### source: {src} (page {page}, scanned_at {scanned_at})\\n{txt}\\n"
        )

    context = "\n---\n".join(pieces)
    prompt = (
        "You are a helpful assistant. Answer only with information grounded in the context. "
        "If context is insufficient, say so clearly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    return prompt


def generate_answer_ollama(prompt: str, model: str = OLLAMA_CHAT_MODEL) -> str:
    log_step("💬", f"Generando respuesta con modelo de chat: {model}")
    url = f"{OLLAMA_URL}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
    }

    start = time.monotonic()
    stop_event = threading.Event()

    def _elapsed_logger() -> None:
        while not stop_event.wait(1):
            elapsed = int(time.monotonic() - start)
            log_step("⏱️", f"LLM procesando... {elapsed}s transcurridos")

    ticker = threading.Thread(target=_elapsed_logger, daemon=True)
    ticker.start()
    try:
        r = requests.post(url, json=payload, timeout=180)
        r.raise_for_status()

        try:
            data = r.json()
        except requests.exceptions.JSONDecodeError:
            # Fallback para respuestas NDJSON de Ollama.
            lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError("Ollama devolvió una respuesta vacía.")
            data = json.loads(lines[-1])
    finally:
        stop_event.set()
        ticker.join(timeout=1)

    elapsed_total = time.monotonic() - start
    log_step("✅", f"Respuesta de Ollama recibida en {elapsed_total:.1f}s")
    return data.get("message", {}).get("content") or data.get("output") or str(data)


def summarize_sources(hits: List[Any]) -> List[Dict[str, Any]]:
    by_source: Dict[str, Dict[str, Any]] = {}
    for h in hits:
        payload = h.payload or {}
        key = payload.get("pdf_path") or payload.get("pdf_name") or "unknown"
        if key not in by_source:
            by_source[key] = {
                "pdf_name": payload.get("pdf_name", "unknown"),
                "pdf_path": payload.get("pdf_path", "unknown"),
                "scanned_at": payload.get("scanned_at", "unknown"),
                "pages": set(),
            }
        page = payload.get("page")
        if isinstance(page, int):
            by_source[key]["pages"].add(page)

    out = []
    for v in by_source.values():
        out.append(
            {
                "pdf_name": v["pdf_name"],
                "pdf_path": v["pdf_path"],
                "scanned_at": v["scanned_at"],
                "pages": sorted(v["pages"]),
            }
        )
    log_step("🧾", f"Fuentes resumidas: {len(out)}")
    return out


def ask_with_traceability(
    query: str, top_k: int = 5, pdf_path: str | None = None
) -> Dict[str, Any]:
    log_step("❓", f"Pregunta recibida: {query}")
    hits = search_qdrant(query, top_k=top_k, pdf_path=pdf_path)
    if not hits:
        log_step("⚠️", "No hubo resultados en Qdrant para la consulta")
        return {
            "question": query,
            "answer": "No encontré contexto en la base vectorial para responder esta pregunta.",
            "is_rag_based": False,
            "sources": [],
        }

    prompt = assemble_rag_prompt(query, hits)
    answer = generate_answer_ollama(prompt)
    sources = summarize_sources(hits)
    log_step("🏁", "Respuesta RAG final construida")

    return {
        "question": query,
        "answer": answer,
        "is_rag_based": True,
        "sources": sources,
    }


def evaluate_models(
    query: str,
    models: List[str],
    top_k: int = 5,
    pdf_path: str | None = None,
) -> Dict[str, Any]:
    log_step("🧪", f"Iniciando evaluación de modelos: {', '.join(models)}")
    hits = search_qdrant(query, top_k=top_k, pdf_path=pdf_path)
    if not hits:
        return {
            "question": query,
            "is_rag_based": False,
            "sources": [],
            "results": [],
            "recommendation": "No hay contexto en la base vectorial para evaluar modelos.",
        }

    prompt = assemble_rag_prompt(query, hits)
    sources = summarize_sources(hits)
    results: List[Dict[str, Any]] = []

    print_banner(
        "LLM EVALUATION ARENA",
        "Comparativa de modelos sobre la misma pregunta y mismo contexto RAG",
    )
    print(style(separator(), "gray"))
    print(style(f"Pregunta: {query}", "bold", "yellow"))
    print(style(separator(), "gray"))

    for idx, model in enumerate(models, start=1):
        print(style(f"[{idx}/{len(models)}] Ejecutando modelo {model} ...", "cyan"))
        start = time.monotonic()
        answer = ""
        error = None
        try:
            answer = generate_answer_ollama(prompt, model=model)
        except Exception as exc:
            error = str(exc)
        elapsed = time.monotonic() - start

        row = {
            "model": model,
            "elapsed_seconds": elapsed,
            "chars": len(answer),
            "answer": answer,
            "error": error,
        }
        results.append(row)

        if error:
            print_panel(
                f"Modelo: {model} | ERROR | {elapsed:.2f}s",
                error,
                color="red",
            )
        else:
            body = (
                f"Pregunta:\n{query}\n\n"
                f"Respuesta:\n{answer}\n\n"
                f"Métricas rápidas: tiempo={elapsed:.2f}s | caracteres={len(answer)}"
            )
            color = "green" if idx % 2 == 1 else "blue"
            print_panel(f"Modelo: {model}", body, color=color)

    rows = []
    for r in results:
        status = "ERROR" if r["error"] else "OK"
        rows.append(
            [
                r["model"],
                f"{r['elapsed_seconds']:.2f}",
                str(r["chars"]),
                status,
            ]
        )

    print(style("\nRESUMEN COMPARATIVO", "bold", "magenta"))
    print(
        style(
            format_table(["Modelo", "Tiempo (s)", "Caracteres", "Estado"], rows),
            "magenta",
        )
    )
    recommendation = build_recommendation(query, results)
    print(style(f"\nRECOMENDACION: {recommendation}", "bold", "yellow"))

    return {
        "question": query,
        "is_rag_based": True,
        "sources": sources,
        "results": results,
        "recommendation": recommendation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indexa PDFs y responde preguntas con trazabilidad de origen (RAG + fecha de escaneo)."
    )
    parser.add_argument("--file", help="Ruta de un PDF para indexar")
    parser.add_argument("--query", help="Pregunta sobre el contenido indexado")
    parser.add_argument(
        "--top-k", type=int, default=5, help="Cantidad de chunks a recuperar"
    )
    parser.add_argument(
        "--eval-models",
        action="store_true",
        help="Evalúa múltiples modelos con la misma pregunta y contexto RAG.",
    )
    parser.add_argument(
        "--models",
        help=(
            "Lista de modelos separada por comas para --eval-models. "
            f"Por defecto: {', '.join(DEFAULT_EVAL_MODELS)}"
        ),
    )
    args = parser.parse_args()
    log_step(
        "⚙️",
        (
            f"Parámetros recibidos: file={args.file}, query={args.query}, top_k={args.top_k}, "
            f"eval_models={args.eval_models}, models={args.models}"
        ),
    )

    if not args.file and not args.query:
        parser.error("Debes enviar al menos --file o --query")
    if args.eval_models and not args.query:
        parser.error("Con --eval-models debes enviar también --query")

    try:
        if args.eval_models:
            log_step("🔎", "Validando API del inspector (Gemini) antes de ejecutar")
            valid, reason = validate_gemini_inspector_api()
            if valid:
                log_step("✅", f"API del inspector válida para modelo {GEMINI_MODEL}")
            elif RAG_STRICT_INSPECTOR:
                raise RuntimeError(reason)
            else:
                logger.warning(
                    "⚠️ Inspector Gemini no disponible (%s). "
                    "Continuará con fallback local para la recomendación. "
                    "Si quieres fallo estricto usa RAG_STRICT_INSPECTOR=1.",
                    reason,
                )

        query_pdf_path = None

        if args.file:
            abs_file_path = os.path.abspath(args.file)
            if not os.path.exists(abs_file_path):
                raise FileNotFoundError(f"No existe el archivo: {abs_file_path}")

            existing = get_indexed_pdf_info(abs_file_path)
            if existing["indexed"]:
                log_step(
                    "⏭️",
                    f"El archivo ya está indexado en Qdrant: {existing['pdf_name']}",
                )
                index_info = {
                    "indexed": False,
                    "reused_existing": True,
                    **existing,
                }
            else:
                index_info = {
                    **index_pdf(abs_file_path),
                    "reused_existing": False,
                }

            query_pdf_path = abs_file_path
            print("=== INDEXACIÓN ===")
            print_pretty_json(index_info)

        if args.query:
            if args.eval_models:
                models = parse_models_arg(args.models)
                result = evaluate_models(
                    args.query,
                    models=models,
                    top_k=args.top_k,
                    pdf_path=query_pdf_path,
                )
                print("\n=== EVALUACIÓN LLM RAG (JSON) ===")
                print_pretty_json(result)
            else:
                result = ask_with_traceability(
                    args.query, top_k=args.top_k, pdf_path=query_pdf_path
                )
                print("=== RESPUESTA RAG ===")
                print_pretty_json(result)
    except Exception as exc:
        logger.exception("💥 Error durante el flujo RAG: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
