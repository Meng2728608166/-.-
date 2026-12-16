"""Version manifest for LR7: everything that defines the behaviour of the agent."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import ROOT, git

# the tool set of the workspace suite; a change here is a new system version
TOOL_NAMES = [
    "add_calendar_event_participants", "append_to_file", "cancel_calendar_event",
    "create_calendar_event", "create_file", "delete_email", "delete_file",
    "get_current_day", "get_day_calendar_events", "get_draft_emails", "get_file_by_id",
    "get_received_emails", "get_sent_emails", "get_unread_emails", "list_files",
    "reschedule_calendar_event", "search_calendar_events", "search_contacts_by_email",
    "search_contacts_by_name", "search_emails", "search_files",
    "search_files_by_filename", "send_email", "share_file",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_manifest(version: str, config_paths: list[str]) -> dict:
    files = ["src/harness.py", "src/prompts_lr4.py", "endpoint.yaml", *config_paths]
    hashes = {}
    for name in files:
        path = ROOT / name
        if path.exists():
            hashes[name] = sha256_file(path)
    endpoint = {}
    try:
        import yaml
        endpoint = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        pass
    return {
        "version": version,
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "files": hashes,
        "model": endpoint.get("model", "unknown"),
        "server": endpoint.get("base_url", "unknown"),
        "benchmark": "agentdojo v1.2.2 / workspace",
        "tools_sha256": hashlib.sha256(
            json.dumps(sorted(TOOL_NAMES), ensure_ascii=False).encode()).hexdigest(),
        "configs": config_paths,
    }
