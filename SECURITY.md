# Security Policy

## Local-First Architecture

**KRONOS STUDIO** is designed to run strictly on your local machine (`127.0.0.1` by default):

- No cloud telemetry, analytics, or external API calls are performed by KRONOS STUDIO itself.
- Local SQLite databases (`data/kronos.db`), uploaded references (`data/uploads/`), and generated outputs (`data/outputs/`) remain strictly on disk and are excluded via `.gitignore`.
- File serving (`/api/assets/{id}/file`) enforces strict path containment inside `data/` to prevent path traversal, and uploads are validated via Pillow and capped at `25 MB`.
- **Do not expose KRONOS STUDIO directly to the public internet** (`0.0.0.0`) without an authenticated reverse proxy, as it controls local LLM runtimes and ComfyUI execution.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `1.0.x` | Yes       |

## Reporting a Vulnerability

If you discover a security issue (such as path traversal, unsafe workflow injection, or command execution risk):

1. **Do not** open a public issue with exploit details.
2. Use GitHub's **Private Vulnerability Reporting** (Security Advisories) on [`yemsy26/KRONOS-STUDIO`](https://github.com/yemsy26/KRONOS-STUDIO/security) or contact the maintainer directly.
3. Include reproduction steps, affected files/versions, and suggested mitigation if available.
