"""SQLite + FTS5 + CPU ONNX text-embedding clip vault (`clip_vault.db`).

Uses `BAAI/bge-small-en-v1.5` (384-dim quantized ONNX via onnxruntime on CPU)
when cached under `VISION_DIRECTOR_MODELS_DIR`, with a deterministic hashed
TF-IDF / token-projection 384-dim fallback when offline without weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

EMBED_DIM = 384


def _default_models_dir() -> Path:
    env = os.environ.get("VISION_DIRECTOR_MODELS_DIR", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".cache" / "editx-vision-director" / "models"


def _deterministic_embed(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Offline deterministic 384-dim normalized token-hash embedding (zero deps)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec
    # Unigrams + bigrams for strong phrase/synonym sensitivity offline
    features = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i+1]}")
    for feat in features:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        weight = 1.25 if "_" in feat else 1.0
        vec[idx] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec.astype(np.float32)


def _download_file(url: str, dest: Path) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, str(dest))


class BgeOnnxEmbedder:
    """Lazy wrapper around `BAAI/bge-small-en-v1.5` quantized ONNX with safe fallback."""

    HF_ONNX_URL = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/onnx/model_quantized.onnx"
    HF_TOK_URL = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main/tokenizer.json"

    def __init__(self, models_dir: Path | None = None, *, auto_download: bool = False) -> None:
        self.models_dir = models_dir or _default_models_dir()
        self._session: Any = None
        self._tokenizer: Any = None
        self.backend_name = "deterministic_hash_384"
        if auto_download:
            self.ensure_downloaded()
        self._try_load_onnx()

    def ensure_downloaded(self) -> tuple[Path, Path]:
        model_dir = self.models_dir / "bge-small-en-v1.5"
        onnx_path = model_dir / "model_quantized.onnx"
        tok_path = model_dir / "tokenizer.json"
        if not onnx_path.is_file() or onnx_path.stat().st_size == 0:
            _download_file(self.HF_ONNX_URL, onnx_path)
        if not tok_path.is_file() or tok_path.stat().st_size == 0:
            _download_file(self.HF_TOK_URL, tok_path)
        return onnx_path, tok_path

    def _try_load_onnx(self) -> None:
        onnx_path = self.models_dir / "bge-small-en-v1.5" / "model_quantized.onnx"
        tok_path = self.models_dir / "bge-small-en-v1.5" / "tokenizer.json"
        if not (onnx_path.is_file() and tok_path.is_file()):
            return
        try:
            import onnxruntime as ort

            tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
            vocab: dict[str, int] = tok_data["model"]["vocab"]
            self._tokenizer = vocab
            self._cls_id = int(vocab.get("[CLS]", 101))
            self._sep_id = int(vocab.get("[SEP]", 102))
            self._unk_id = int(vocab.get("[UNK]", 100))
            self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.backend_name = "bge-small-en-v1.5-onnx"
        except Exception:
            self._session = None
            self._tokenizer = None

    def _wordpiece_encode(self, text: str, max_len: int = 512) -> list[int]:
        vocab: dict[str, int] = self._tokenizer
        ids: list[int] = [self._cls_id]
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in vocab:
                ids.append(vocab[word])
            else:
                start = 0
                sub_ids: list[int] = []
                while start < len(word):
                    end = len(word)
                    found: int | None = None
                    while start < end:
                        piece = word[start:end] if start == 0 else f"##{word[start:end]}"
                        if piece in vocab:
                            found = vocab[piece]
                            break
                        end -= 1
                    if found is None:
                        sub_ids = [self._unk_id]
                        break
                    sub_ids.append(found)
                    start = end
                ids.extend(sub_ids)
            if len(ids) >= max_len - 1:
                break
        ids = ids[: max_len - 1]
        ids.append(self._sep_id)
        return ids

    def embed(self, text: str) -> np.ndarray:
        if self._session is not None and self._tokenizer is not None:
            return self.embed_batch([text])[0]
        return _deterministic_embed(text, EMBED_DIM)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        if self._session is None or self._tokenizer is None:
            return np.stack([_deterministic_embed(t, EMBED_DIM) for t in texts], axis=0)
        encoded = [self._wordpiece_encode(t, max_len=128) for t in texts]
        max_len = max(len(e) for e in encoded)
        ids = np.zeros((len(encoded), max_len), dtype=np.int64)
        mask = np.zeros((len(encoded), max_len), dtype=np.int64)
        for i, seq in enumerate(encoded):
            n = len(seq)
            ids[i, :n] = seq
            mask[i, :n] = 1
        tids = np.zeros_like(ids, dtype=np.int64)
        out = self._session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": tids})
        hidden = np.asarray(out[0], dtype=np.float32)
        # Mean pooling with attention mask + L2 normalization
        mask_f = mask[..., None].astype(np.float32)
        pooled = np.sum(hidden * mask_f, axis=1) / np.maximum(np.sum(mask_f, axis=1), 1e-8)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / np.maximum(norms, 1e-8)
        return pooled.astype(np.float32)


BgeSmallOnnxEmbedder = BgeOnnxEmbedder


def build_indexed_text(
    *,
    action_verb: str,
    scene_caption: str,
    subject: str,
    camera: str,
    energy: int,
) -> str:
    return f"{action_verb} | {scene_caption} | subject:{subject} | camera:{camera} | energy:{energy}"


@dataclass(frozen=True)
class VaultCandidate:
    clip_id: str
    file_path: str
    in_sec: float
    out_sec: float
    duration_sec: float
    action_verb: str
    scene_caption: str
    subject: str
    camera: str
    energy: int
    contaminants: list[str]
    strip_path: str
    domain: str
    score: float
    cosine_sim: float
    bm25_norm: float
    duration_fit: float


class ClipVaultDB:
    """Pure SQLite + FTS5 + NumPy atomic clip vault."""

    def __init__(self, db_path: str | Path, *, embedder: BgeOnnxEmbedder | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or BgeOnnxEmbedder()
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS clips (
                clip_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                in_sec REAL NOT NULL,
                out_sec REAL NOT NULL,
                duration_sec REAL NOT NULL,
                action_verb TEXT NOT NULL,
                scene_caption TEXT NOT NULL,
                subject TEXT NOT NULL,
                camera TEXT NOT NULL,
                energy INTEGER NOT NULL,
                contaminants_json TEXT NOT NULL,
                strip_path TEXT NOT NULL,
                embedding BLOB NOT NULL,
                domain TEXT NOT NULL DEFAULT 'general'
            );
            CREATE INDEX IF NOT EXISTS idx_clips_sha ON clips(file_sha256);
            CREATE INDEX IF NOT EXISTS idx_clips_domain ON clips(domain);
            CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5(
                clip_id UNINDEXED,
                action_verb,
                scene_caption,
                subject,
                camera,
                tokenize='porter'
            );
            CREATE TABLE IF NOT EXISTS vault_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS source_files (
                file_sha256 TEXT PRIMARY KEY,
                drive_file_id TEXT,
                drive_folder_id TEXT,
                original_name TEXT,
                local_cache_path TEXT,
                size_bytes INTEGER
            );
            """
        )
        self.conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM vault_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO vault_meta (key, value) VALUES (?, ?)",
            (key, value),
        )
        self.conn.commit()

    def upsert_source_file(
        self,
        file_sha256: str,
        *,
        drive_file_id: str | None = None,
        drive_folder_id: str | None = None,
        original_name: str | None = None,
        local_cache_path: str | None = None,
        size_bytes: int | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO source_files (
                file_sha256, drive_file_id, drive_folder_id, original_name, local_cache_path, size_bytes
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (file_sha256, drive_file_id, drive_folder_id, original_name, local_cache_path, size_bytes),
        )
        self.conn.commit()

    def get_source_file(self, file_sha256: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM source_files WHERE file_sha256 = ?",
            (file_sha256,),
        ).fetchone()
        return dict(row) if row is not None else None

    def reembed_all(self, *, batch_size: int = 64) -> int:
        """Re-compute all clips.embedding rows in batches using the active embedder."""
        rows = self.conn.execute(
            "SELECT clip_id, action_verb, scene_caption, subject, camera, energy FROM clips ORDER BY clip_id"
        ).fetchall()
        if not rows:
            return 0
        bs = max(1, int(batch_size))
        updates: list[tuple[bytes, str]] = []
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            texts = [
                build_indexed_text(
                    action_verb=str(r["action_verb"]),
                    scene_caption=str(r["scene_caption"]),
                    subject=str(r["subject"]),
                    camera=str(r["camera"]),
                    energy=int(r["energy"]),
                )
                for r in chunk
            ]
            embs = self.embedder.embed_batch(texts)
            for r, emb in zip(chunk, embs):
                updates.append((emb.astype(np.float32).tobytes(), str(r["clip_id"])))
        with self.conn:
            self.conn.executemany("UPDATE clips SET embedding = ? WHERE clip_id = ?", updates)
            self.conn.execute(
                "INSERT OR REPLACE INTO vault_meta (key, value) VALUES ('embedder_model', ?)",
                (self.embedder.backend_name,),
            )
        return len(updates)

    def close(self) -> None:
        self.conn.close()

    def has_file_sha256(self, file_sha256: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM clips WHERE file_sha256 = ? LIMIT 1",
            (file_sha256,),
        ).fetchone()
        return row is not None

    def delete_file_sha256(self, file_sha256: str) -> None:
        ids = [
            r["clip_id"]
            for r in self.conn.execute(
                "SELECT clip_id FROM clips WHERE file_sha256 = ?",
                (file_sha256,),
            ).fetchall()
        ]
        for cid in ids:
            self.conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (cid,))
        self.conn.execute("DELETE FROM clips WHERE file_sha256 = ?", (file_sha256,))
        self.conn.commit()

    def upsert_clip(self, seg: dict[str, Any], embedding: np.ndarray | None = None) -> None:
        doc = build_indexed_text(
            action_verb=str(seg["action_verb"]),
            scene_caption=str(seg["scene_caption"]),
            subject=str(seg["subject"]),
            camera=str(seg["camera"]),
            energy=int(seg["energy"]),
        )
        emb = embedding if embedding is not None else self.embedder.embed(doc)
        emb = np.asarray(emb, dtype=np.float32).reshape(EMBED_DIM)
        contams = seg.get("contaminants") or ["none"]
        cid = str(seg["clip_id"])

        self.conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (cid,))
        self.conn.execute(
            """
            INSERT OR REPLACE INTO clips (
                clip_id, file_path, file_sha256, in_sec, out_sec, duration_sec,
                action_verb, scene_caption, subject, camera, energy,
                contaminants_json, strip_path, embedding, domain
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                str(seg["file_path"]),
                str(seg["file_sha256"]),
                float(seg["in_sec"]),
                float(seg["out_sec"]),
                float(seg["duration_sec"]),
                str(seg["action_verb"]),
                str(seg["scene_caption"]),
                str(seg["subject"]),
                str(seg["camera"]),
                int(seg["energy"]),
                json.dumps(contams),
                str(seg["strip_path"]),
                emb.tobytes(),
                str(seg.get("domain", "general")),
            ),
        )
        self.conn.execute(
            """
            INSERT INTO clips_fts (clip_id, action_verb, scene_caption, subject, camera)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                cid,
                str(seg["action_verb"]).replace("_", " "),
                str(seg["scene_caption"]),
                str(seg["subject"]).replace("_", " "),
                str(seg["camera"]).replace("_", " "),
            ),
        )
        self.conn.commit()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0])

    def _fts_bm25_scores(self, query: str) -> dict[str, float]:
        tokens = re.findall(r"[a-z0-9]+", query.lower())
        if not tokens:
            return {}
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:16])
        try:
            rows = self.conn.execute(
                "SELECT clip_id, bm25(clips_fts) AS rank FROM clips_fts WHERE clips_fts MATCH ?",
                (fts_query,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        if not rows:
            return {}
        # SQLite bm25() returns lower (more negative) = better match
        raw = {str(r["clip_id"]): max(0.0, -float(r["rank"])) for r in rows}
        max_v = max(raw.values()) or 1.0
        return {k: v / max_v for k, v in raw.items()}

    def search_vault(
        self,
        query: str,
        *,
        top_k: int = 5,
        used_clip_ids: Iterable[str] = (),
        min_duration_sec: float = 0.0,
        target_duration_sec: float | None = None,
        must_not_contain: Iterable[str] = (),
        min_energy: int | None = None,
        domain: str | None = None,
    ) -> list[VaultCandidate]:
        """Hybrid SQL pre-filter + cosine (0.65) + BM25 (0.25) + duration_fit (0.10)."""
        used_set = set(used_clip_ids)
        banned = [b.strip().lower() for b in must_not_contain if b and b.strip()]

        where = ["duration_sec >= ?"]
        params: list[Any] = [float(min_duration_sec)]
        if min_energy is not None:
            where.append("energy >= ?")
            params.append(int(min_energy))
        if domain and domain != "general":
            where.append("(domain = ? OR domain = 'general')")
            params.append(domain)

        rows = self.conn.execute(
            f"SELECT * FROM clips WHERE {' AND '.join(where)}",
            params,
        ).fetchall()
        if not rows:
            return []

        q_emb = self.embedder.embed(query)
        stored_model = self.get_meta("embedder_model")
        if stored_model and stored_model != self.embedder.backend_name:
            raise ValueError(
                f"Embedder parity mismatch: vault uses '{stored_model}', "
                f"but query embedder is '{self.embedder.backend_name}'."
            )
        bm25_map = self._fts_bm25_scores(query)
        t_dur = target_duration_sec if (target_duration_sec and target_duration_sec > 0) else max(1.0, min_duration_sec)

        candidates: list[VaultCandidate] = []
        for r in rows:
            cid = str(r["clip_id"])
            if cid in used_set:
                continue
            verb = str(r["action_verb"]).lower()
            contams = [str(c).lower() for c in json.loads(r["contaminants_json"])]
            blob = f"{verb} {' '.join(contams)}"
            if any(b in blob for b in banned):
                continue

            emb = np.frombuffer(r["embedding"], dtype=np.float32)
            if emb.shape[0] != EMBED_DIM:
                continue
            cos_sim = float(np.dot(q_emb, emb))
            # Normalize cosine [-1, 1] -> [0, 1] cleanly
            cos_norm = float(np.clip((cos_sim + 0.1) / 1.1, 0.0, 1.0)) if cos_sim > 0 else 0.0
            bm25_n = float(bm25_map.get(cid, 0.0))
            dur = float(r["duration_sec"])
            dur_fit = float(min(1.0, t_dur / dur)) if dur >= t_dur else float(max(0.0, dur / t_dur))
            score = 0.65 * cos_norm + 0.25 * bm25_n + 0.10 * dur_fit

            candidates.append(
                VaultCandidate(
                    clip_id=cid,
                    file_path=str(r["file_path"]),
                    in_sec=float(r["in_sec"]),
                    out_sec=float(r["out_sec"]),
                    duration_sec=dur,
                    action_verb=str(r["action_verb"]),
                    scene_caption=str(r["scene_caption"]),
                    subject=str(r["subject"]),
                    camera=str(r["camera"]),
                    energy=int(r["energy"]),
                    contaminants=contams,
                    strip_path=str(r["strip_path"]),
                    domain=str(r["domain"]),
                    score=round(score, 4),
                    cosine_sim=round(cos_sim, 4),
                    bm25_norm=round(bm25_n, 4),
                    duration_fit=round(dur_fit, 4),
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[: max(1, int(top_k))]


def resolve_and_fetch_clips(
    matched_timeline: dict[str, Any],
    vault_db: str | Path,
    cache_dir: str | Path,
    *,
    target_resolution: tuple[int, int] = (1280, 720),
    fps: float = 30.0,
) -> dict[str, Any]:
    """Resolve only MATCHED winning clips by file_sha256, fetch from Drive if needed, and emit editx_spec.json."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    vault = ClipVaultDB(vault_db)

    shots: list[dict[str, Any]] = []
    total_dur = 0.0
    beats = matched_timeline.get("base_tracks") or matched_timeline.get("beats") or []

    for b in beats:
        if b.get("status") != "MATCHED":
            continue
        cid = str(b.get("clip_id", ""))
        row = vault.conn.execute(
            "SELECT file_sha256, file_path, in_sec, out_sec, duration_sec FROM clips WHERE clip_id = ?",
            (cid,),
        ).fetchone()
        if row is None:
            continue
        sha = str(row["file_sha256"])
        src_info = vault.get_source_file(sha) or {}
        local_path: Path | None = None

        # 1. Existing local_cache_path
        lcp = src_info.get("local_cache_path")
        if lcp and Path(lcp).is_file():
            local_path = Path(lcp)
        # 2. Existing clip file_path
        elif row["file_path"] and Path(str(row["file_path"])).is_file():
            local_path = Path(str(row["file_path"]))
        # 3. Cached by sha256
        elif (cdir / f"{sha}.mp4").is_file():
            local_path = cdir / f"{sha}.mp4"
        # 4. Download on-demand from Google Drive if drive_file_id is linked
        elif src_info.get("drive_file_id"):
            import gdown  # type: ignore[import-not-found]

            dest = cdir / f"{sha}.mp4"
            gdown.download(id=str(src_info["drive_file_id"]), output=str(dest), quiet=True)
            if dest.is_file() and dest.stat().st_size > 0:
                local_path = dest
                vault.upsert_source_file(
                    sha,
                    drive_file_id=src_info.get("drive_file_id"),
                    drive_folder_id=src_info.get("drive_folder_id"),
                    original_name=src_info.get("original_name"),
                    local_cache_path=str(dest),
                    size_bytes=dest.stat().st_size,
                )

        if local_path is None:
            continue

        in_sec = float(b.get("in_sec", row["in_sec"]))
        out_sec = float(b.get("out_sec", row["out_sec"]))
        clip_dur = max(0.5, out_sec - in_sec)
        beat_dur = float(b.get("beat_duration_sec") or b.get("duration_sec") or clip_dur)
        speed = float(np.clip(clip_dur / max(0.5, beat_dur), 0.5, 2.0))
        shots.append(
            {
                "source": str(local_path),
                "in_sec": round(in_sec, 3),
                "out_sec": round(out_sec, 3),
                "speed": round(speed, 3),
                "camera_rig": "subtle_drift",
            }
        )
        total_dur += clip_dur / speed

    vault.close()
    return {
        "target_resolution": list(target_resolution),
        "fps": fps,
        "duration_sec": round(max(1.0, total_dur), 3),
        "shots": shots,
        "composites": [],
        "huds": [],
        "lookdev": {
            "preset": "fern_obsidian",
            "halation": 0.0,
            "promist": 0.0,
            "vignette": 0.18,
            "lut_strength": 0.75,
            "fade_out_tail_sec": 0.35,
        },
        "audio": {"target_lufs": -14.0},
        "max_workers": 4,
    }
