from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import requests
import yaml

HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options", "trace")
MAX_CHUNK_CHARS = 6000      # cap on what one chunk contributes to the LLM prompt
MAX_SCHEMA_LINES = 60       # cap on rendered fields per schema


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def parse_spec(raw: str | bytes) -> dict:
    """Parse JSON or YAML text into a dict and sanity-check that it is an OpenAPI spec."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig", errors="replace")
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        spec = yaml.load(raw, Loader=loader)
    if not isinstance(spec, dict) or "paths" not in spec:
        raise ValueError("This doesn't look like an OpenAPI/Swagger spec (no 'paths' section).")
    if "openapi" not in spec and "swagger" not in spec:
        raise ValueError("Missing 'openapi' / 'swagger' version field.")
    return spec


def load_spec_from_url(url: str, timeout: int = 90) -> dict:
    resp = requests.get(url, timeout=timeout, headers={"Accept": "application/json, application/yaml, */*"})
    resp.raise_for_status()
    return parse_spec(resp.content)


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    id: str
    kind: str            # "operation" | "schema"
    title: str           # e.g. "POST /v1/customers"
    embed_text: str      # compact text used for embeddings + keyword search
    text: str            # richer markdown given to the LLM
    meta: dict = field(default_factory=dict)


def _clean(text) -> str:
    """Strip HTML tags and collapse whitespace (Some OpenAPI docs descriptions are HTML)."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def _short(text, n: int) -> str:
    text = _clean(text)
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _split_words(identifier: str) -> str:
    """PostCustomersCustomer / list_all-refunds -> 'Post Customers Customer' / 'list all refunds'."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", identifier or "")
    return re.sub(r"[_\-./{}]+", " ", s).strip()


class SpecChunker:
    """Turns a spec into one chunk per operation (plus, optionally, one per schema)."""

    def __init__(self, spec: dict):
        self.spec = spec

    # ---- $ref handling ---------------------------------------------------- #
    def resolve(self, node, _hops: int = 0):
        """Follow local '#/...' refs. External refs are left as-is."""
        while isinstance(node, dict) and isinstance(node.get("$ref"), str) and _hops < 20:
            ref = node["$ref"]
            if not ref.startswith("#/"):
                return {"description": f"(external reference: {ref})"}
            target = self.spec
            try:
                for part in ref[2:].split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
            except (KeyError, TypeError):
                return {"description": f"(unresolved reference: {ref})"}
            node, _hops = target, _hops + 1
        return node if isinstance(node, dict) else {}

    # ---- schema rendering ------------------------------------------------- #
    def _type(self, schema, depth: int = 0) -> str:
        if not isinstance(schema, dict) or depth > 3:
            return "any"
        ref_name = schema["$ref"].rsplit("/", 1)[-1] if isinstance(schema.get("$ref"), str) else None
        s = self.resolve(schema)
        if "enum" in s:
            vals = [str(v) for v in s["enum"][:8]]
            return "enum[" + ", ".join(vals) + (", …" if len(s["enum"]) > 8 else "") + "]"
        t = s.get("type")
        if t == "array":
            return f"array<{self._type(s.get('items', {}), depth + 1)}>"
        if ref_name and (t == "object" or "properties" in s or "allOf" in s):
            return ref_name
        for key in ("anyOf", "oneOf"):
            if isinstance(s.get(key), list):
                kinds = list(dict.fromkeys(self._type(v, depth + 1) for v in s[key][:4]))
                return " | ".join(kinds)
        if isinstance(t, list):
            return " | ".join(map(str, t))
        if t:
            return f"{t}({s['format']})" if s.get("format") else str(t)
        return "object" if ("properties" in s or "allOf" in s) else "any"

    def _props(self, schema) -> tuple[dict, set]:
        """Collect properties + required names, merging allOf and the first object variant."""
        s = self.resolve(schema)
        props, required = dict(s.get("properties") or {}), set(s.get("required") or [])
        for sub in s.get("allOf") or []:
            p, r = self._props(sub)
            props = {**p, **props}
            required |= r
        if not props:
            for key in ("oneOf", "anyOf"):
                for sub in s.get(key) or []:
                    p, _ = self._props(sub)
                    if p:
                        return p, set()
        return props, required

    def render_schema(self, schema, max_depth: int = 2) -> list[str]:
        lines: list[str] = []

        def walk(sch, depth, indent):
            props, required = self._props(sch)
            for name, prop in props.items():
                if len(lines) >= MAX_SCHEMA_LINES:
                    return
                p = self.resolve(prop)
                req = ", required" if name in required else ""
                desc = _short(p.get("description"), 160)
                lines.append(f"{indent}- `{name}` ({self._type(prop)}{req})" + (f": {desc}" if desc else ""))
                if depth < max_depth:
                    inner = self.resolve(p.get("items", {})) if p.get("type") == "array" else p
                    # only expand inline objects; named ($ref) models are identified by name
                    is_ref = "$ref" in prop or "$ref" in (p.get("items") or {})
                    if not is_ref and (inner.get("properties") or inner.get("allOf")):
                        walk(inner, depth + 1, indent + "  ")

        walk(schema, 1, "")
        total = len(self._props(schema)[0])
        if len(lines) >= MAX_SCHEMA_LINES and total:
            lines.append("- … (more fields omitted)")
        if not lines:
            t = self._type(schema)
            if t != "any":
                lines.append(f"- ({t})")
        return lines

    # ---- doc overview --------------------------------------------------------- #
    def base_urls(self) -> list[str]:
        urls = [s.get("url", "") for s in self.spec.get("servers") or [] if isinstance(s, dict)]
        if not urls and self.spec.get("host"):  # Swagger 2.0
            scheme = (self.spec.get("schemes") or ["https"])[0]
            urls = [f"{scheme}://{self.spec['host']}{self.spec.get('basePath', '')}"]
        return [u for u in urls if u]

    def overview(self) -> str:
        info = self.spec.get("info") or {}
        out = [f"API: {info.get('title', 'Untitled')} (version {info.get('version', '?')})"]
        if info.get("description"):
            out.append(f"Description: {_short(info['description'], 600)}")
        if self.base_urls():
            out.append("Base URL(s): " + ", ".join(self.base_urls()[:3]))
        schemes = (self.spec.get("components") or {}).get("securitySchemes") or self.spec.get("securityDefinitions") or {}
        for name, sc in schemes.items():
            sc = self.resolve(sc)
            detail = " ".join(str(sc[k]) for k in ("type", "scheme", "in", "name", "bearerFormat") if sc.get(k))
            out.append(f"Auth scheme `{name}`: {detail}. {_short(sc.get('description'), 200)}".strip())
        return "\n".join(out)

    # ---- operations ------------------------------------------------------- #
    def _operation_chunk(self, path: str, method: str, op: dict, path_params: list) -> Chunk:
        title = f"{method.upper()} {path}"
        summary, desc = _clean(op.get("summary")), _clean(op.get("description"))
        op_id, tags = op.get("operationId", ""), [str(t) for t in op.get("tags") or []]

        params = [self.resolve(p) for p in [*path_params, *(op.get("parameters") or [])]]
        body_schema, body_type = None, ""
        if "requestBody" in op:  # OpenAPI 3
            content = self.resolve(op["requestBody"]).get("content") or {}
            if content:
                body_type = next(iter(content))
                body_schema = (content[body_type] or {}).get("schema")
        for p in params:  # Swagger 2 body parameter
            if p.get("in") == "body" and p.get("schema"):
                body_schema, body_type = p["schema"], "application/json"
        params = [p for p in params if p.get("in") != "body" and p.get("name")]

        md = [f"### {title}"]
        if summary:
            md.append(f"Summary: {summary}")
        if desc:
            md.append(f"Description: {_short(desc, 900)}")
        if op_id:
            md.append(f"operationId: {op_id}")
        if tags:
            md.append("Tags: " + ", ".join(tags))
        if op.get("deprecated"):
            md.append("DEPRECATED")
        if op.get("security"):
            names = sorted({k for item in op["security"] if isinstance(item, dict) for k in item})
            if names:
                md.append("Security: " + ", ".join(names))

        if params:
            md.append("\nParameters:")
            for p in params:
                schema = p.get("schema") or {k: p[k] for k in ("type", "enum", "items", "format") if k in p}
                req = ", required" if p.get("required") else ""
                d = _short(p.get("description"), 200)
                md.append(f"- `{p['name']}` (in {p.get('in', '?')}, {self._type(schema)}{req})" + (f": {d}" if d else ""))

        body_fields: list[str] = []
        if body_schema:
            lines = self.render_schema(body_schema, max_depth=2)
            body_fields = list(self._props(body_schema)[0])
            if lines:
                md.append(f"\nRequest body ({body_type}):")
                md.extend(lines)

        responses = op.get("responses") or {}
        if responses:
            md.append("\nResponses:")
            for code, resp in list(responses.items())[:6]:
                resp = self.resolve(resp)
                md.append(f"- {code}: {_short(resp.get('description'), 160)}")
                content = resp.get("content") or {}
                schema = (next(iter(content.values())) or {}).get("schema") if content else resp.get("schema")
                if schema and str(code).startswith("2"):
                    md.append(f"  Returns: {self._type(schema)}")
                    md.extend("  " + ln for ln in self.render_schema(schema, max_depth=1)[:25])

        embed = [title, _split_words(path), summary, _short(desc, 500)]
        if op_id:
            embed.append(f"operation: {_split_words(op_id)}")
        if tags:
            embed.append("tags: " + ", ".join(tags))
        if params:
            embed.append("parameters: " + ", ".join(p["name"] for p in params[:25]))
        if body_fields:
            embed.append("body fields: " + ", ".join(body_fields[:30]))

        text = "\n".join(md)
        if len(text) > MAX_CHUNK_CHARS:
            text = text[:MAX_CHUNK_CHARS] + "\n… (truncated)"
        return Chunk(
            id=f"op:{method}:{path}", kind="operation", title=title,
            embed_text="\n".join(x for x in embed if x), text=text,
            meta={"method": method.upper(), "path": path, "summary": summary or _short(desc, 120), "tags": tags},
        )

    def _schema_chunks(self) -> Iterable[Chunk]:
        schemas = (self.spec.get("components") or {}).get("schemas") or self.spec.get("definitions") or {}
        for name, schema in schemas.items():
            s = self.resolve(schema)
            lines = self.render_schema(s, max_depth=1)
            if not lines:
                continue
            desc = _clean(s.get("description") or s.get("title"))
            text = f"### Schema `{name}`\n" + (f"{_short(desc, 600)}\n" if desc else "") + "Fields:\n" + "\n".join(lines)
            fields = ", ".join(list(self._props(s)[0])[:30])
            yield Chunk(
                id=f"schema:{name}", kind="schema", title=f"Schema {name}",
                embed_text=f"{_split_words(name)} object schema\n{_short(desc, 400)}\nfields: {fields}",
                text=text[:MAX_CHUNK_CHARS], meta={"summary": _short(desc, 120)},
            )

    def chunks(self, include_schemas: bool = False) -> list[Chunk]:
        out: list[Chunk] = []
        for path, item in (self.spec.get("paths") or {}).items():
            item = self.resolve(item)
            path_params = item.get("parameters") or []
            for method in HTTP_METHODS:
                if isinstance(item.get(method), dict):
                    out.append(self._operation_chunk(path, method, item[method], path_params))
        if include_schemas:
            out.extend(self._schema_chunks())
        return out


# --------------------------------------------------------------------------- #
# Retrieval: dense embeddings + BM25, merged with reciprocal rank fusion
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", _split_words(text).lower())
    # crude plural stemming so "customers" matches "customer", "refunds" matches "refund"
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return out


class SpecIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, overview: str = ""):
        self.chunks = chunks
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.embeddings = embeddings / np.clip(norms, 1e-12, None)
        self.bm25 = BM25([c.embed_text for c in chunks])
        self.overview = overview

    def search(self, query: str, query_vec: np.ndarray, k: int = 6) -> list[tuple[Chunk, float]]:
        q = np.asarray(query_vec, dtype=float).ravel()
        dense = self.embeddings @ (q / max(np.linalg.norm(q), 1e-12))
        sparse = self.bm25.scores(query)
        fused = np.zeros(len(self.chunks))
        for scores in (dense, sparse):
            order = np.argsort(-scores)
            ranks = np.empty(len(order), dtype=int)
            ranks[order] = np.arange(len(order))
            # ignore chunks with no keyword match at all in the sparse ranking
            fused += np.where(scores > 0, 1.0 / (60 + ranks), 0.0)
        top = np.argsort(-fused)[:k]
        return [(self.chunks[i], float(dense[i])) for i in top]


class EmbeddingStore:
    """Persistent per-chunk embedding cache backed by a local Chroma database.
    """

    MAX_BATCH = 4000  # stay under Chroma's per-call batch limit

    def __init__(self, path: str | Path = ".chroma"):
        import chromadb
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))

    def _collection(self, model: str):
        name = "emb_" + hashlib.sha256(model.encode()).hexdigest()[:16]
        return self.client.get_or_create_collection(
            name, metadata={"model": model, "hnsw:space": "cosine"}, embedding_function=None
        )

    @staticmethod
    def _id(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()[:32]

    def get_or_embed(
        self, model: str, texts: list[str], embed_fn: Callable[[list[str]], np.ndarray]
    ) -> np.ndarray:
        col = self._collection(model)
        ids = [self._id(model, t) for t in texts]
        unique_ids = list(dict.fromkeys(ids))
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(unique_ids), self.MAX_BATCH):
            got = col.get(ids=unique_ids[i : i + self.MAX_BATCH], include=["embeddings"])
            found.update(zip(got["ids"], np.asarray(got["embeddings"], dtype=np.float32)))

        missing = [i for i in unique_ids if i not in found]
        if missing:
            text_by_id = dict(zip(ids, texts))
            new = np.asarray(embed_fn([text_by_id[i] for i in missing]), dtype=np.float32)
            for i in range(0, len(missing), self.MAX_BATCH):
                batch = missing[i : i + self.MAX_BATCH]
                col.upsert(ids=batch, embeddings=new[i : i + self.MAX_BATCH],
                           documents=[text_by_id[j] for j in batch])
            found.update(zip(missing, new))
        return np.stack([found[i] for i in ids])


def build_index(
    spec: dict,
    embed_fn: Callable[[list[str]], np.ndarray],
    include_schemas: bool = False,
    store: EmbeddingStore | None = None,
    cache_key: str = "",
) -> SpecIndex:
    """Chunk the spec and embed it. With a store, embeddings persist per chunk in Chroma."""
    chunker = SpecChunker(spec)
    chunks = chunker.chunks(include_schemas=include_schemas)
    if not chunks:
        raise ValueError("No operations found in this spec.")
    texts = [c.embed_text for c in chunks]
    if store is not None:
        emb = store.get_or_embed(cache_key, texts, embed_fn)
    else:
        emb = np.asarray(embed_fn(texts), dtype=np.float32)
    return SpecIndex(chunks, emb, chunker.overview())
