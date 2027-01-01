---
name: <engine-name>
version: 1.0
role: <One-line responsibility of this engine>
entry_point: ./index.ts
---

# `<engine-name>/` — AI Agent Operating Manual (Standard Repo Template)

> **Instruction for AI Agents**: Every engine in this repository (`scene-engine/`, `text-engine/`, `camera/`, `cinematic_audio_engine/`, `color-grade/`) MUST maintain a concise, accurate `SKILL.md` at its root following this exact 7-section format. Update `SKILL.md` whenever public APIs, presets, or schemas change so downstream agents never need to read full source files.

## 1. Strict Ownership & Boundaries
- **OWNS**: <Exact list of responsibilities this engine owns>
- **OFF-LIMITS**: <Exact list of sibling engines and responsibilities this engine must never duplicate>

## 2. Zero-Read Quickstart
- Exact top-level imports from `./index.ts`
- Minimal 3-step copy-paste invocation (init -> validate -> execute/render)

## 3. Public API & DSL Schema Reference
- Exact TypeScript/JSON input shapes, enum values, and default parameters
- List of all built-in presets by exact identifier (no invented names)

## 4. Extensibility & Registry Hooks
- Runtime plugin/factory helpers (if any)

## 5. Cross-Engine Handoff Contracts
- Table mapping each sibling engine to the exact callback, JSON payload, or manifest exchanged

## 6. Design / Quality Guardrails
- 3–5 concrete domain rules (e.g., anti-clutter, headroom/LUFS ceiling, safe zones, easing constraints)

## 7. Pre-Flight Validation & Common Footguns
- Exact validator function to call before execution + top 3 mistakes to avoid
