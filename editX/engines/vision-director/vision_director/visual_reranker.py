"""Top-5 filmstrip VLM reranker + hard `NEEDS_CLIP` rejection gate."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .query_rewriter import ExpandedQuery
from .vault_db import VaultCandidate


def _gemini_judge_strips(
    query: ExpandedQuery,
    candidates: list[VaultCandidate],
    api_key: str,
    model: str | None = None,
) -> str | None:
    """Return winning clip_id or 'NONE' (returns None on transport error)."""
    model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    available = [c for c in candidates if c.strip_path and Path(c.strip_path).is_file()]
    if not available:
        return None
    parts: list[dict[str, Any]] = [
        {
            "text": (
                f"Inspect these {len(available)} temporal 4-frame strips (1->2->3->4). "
                f"Pick the ONE candidate ID that literally depicts: '{query.visual_query}' "
                f"without ANY of these contaminants: {query.must_not_contain}. "
                "If NONE genuinely match, return 'NONE'. "
                'Return ONLY JSON: {"selected_clip_id": "<id or NONE>", "reason": "..."}. '
                f"Candidate IDs in order: {[c.clip_id for c in available]}."
            )
        }
    ]
    for c in available:
        b64 = base64.b64encode(Path(c.strip_path).read_bytes()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        data = json.loads(body["candidates"][0]["content"]["parts"][0]["text"])
        sel = str(data.get("selected_clip_id") or "NONE").strip()
        valid_ids = {c.clip_id for c in available}
        return sel if sel in valid_ids else "NONE"
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def select_best_candidate(
    query: ExpandedQuery,
    candidates: list[VaultCandidate],
    *,
    min_score: float = 0.52,
    use_rerank: bool = True,
) -> dict[str, Any]:
    """Select the single literal matching clip or emit a hard `NEEDS_CLIP` rejection."""
    rejected_summary = [
        {"clip_id": c.clip_id, "action_verb": c.action_verb, "score": c.score}
        for c in candidates
    ]
    if not candidates:
        return {
            "beat_id": query.beat_id,
            "status": "NEEDS_CLIP",
            "missing_shot_query": query.visual_query,
            "rejected_candidates": [],
            "reason": "no_candidates_after_sql_prefilter",
        }

    top = candidates[0]
    if top.score < float(min_score):
        return {
            "beat_id": query.beat_id,
            "status": "NEEDS_CLIP",
            "missing_shot_query": query.visual_query,
            "rejected_candidates": rejected_summary,
            "reason": f"top_score_{top.score:.3f}_below_{min_score:.2f}",
        }

    selected: VaultCandidate | None = top
    if use_rerank:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            verdict = _gemini_judge_strips(query, candidates, api_key)
            if verdict == "NONE":
                return {
                    "beat_id": query.beat_id,
                    "status": "NEEDS_CLIP",
                    "missing_shot_query": query.visual_query,
                    "rejected_candidates": rejected_summary,
                    "reason": "vlm_reranker_rejected_all",
                }
            if verdict is not None:
                selected = next((c for c in candidates if c.clip_id == verdict), None)
                if selected is None:
                    return {
                        "beat_id": query.beat_id,
                        "status": "NEEDS_CLIP",
                        "missing_shot_query": query.visual_query,
                        "rejected_candidates": rejected_summary,
                        "reason": "vlm_selected_invalid_id",
                    }

    assert selected is not None
    return {
        "beat_id": query.beat_id,
        "status": "MATCHED",
        "clip_id": selected.clip_id,
        "src": selected.file_path,
        "in_sec": selected.in_sec,
        "out_sec": selected.out_sec,
        "duration_sec": selected.duration_sec,
        "action_verb": selected.action_verb,
        "score": selected.score,
        "strip_path": selected.strip_path,
        "rejected_candidates": [r for r in rejected_summary if r["clip_id"] != selected.clip_id],
    }
