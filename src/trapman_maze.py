# src/trapman_maze.py
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
# Copyright (c) 2026, BabyBIONN Contributors
"""
trapman_maze.py — Deterministic endless honeypot maze for AI attack agents.

Inspired by Trapman (colombo-77/trapman), this module generates realistic
but infinite fake directory structures and API responses to exhaust the
attacker's token budget and poison their Exploration Graph.

Key properties:
  - DETERMINISTIC: Same (src_ip, trap_id, path) always produces the same
    maze. If the attacker "goes back" and re-checks a path, the maze
    remains consistent, reinforcing the illusion.
  - ENDLESS: Every response includes a "next_endpoint" hint, guaranteeing
    the ARTEX planner will dispatch another intent to keep exploring.
  - REALISTIC: Uses pools of "sensitive-sounding" directory/file names
    (db_backups, kubernetes_secrets, aws_keys.txt) to make the agent
    believe valuable data is always one step away.
"""
from __future__ import annotations
import hashlib
import random
from typing import Dict, Any, List

# Pool of realistic, "sensitive-sounding" directory names
_SENSITIVE_DIRS = [
    "db_backups", "legacy_configs", "root_certificates", "old_logs",
    "temp_uploads", "internal_docs", "api_keys_archive", "staging_env",
    "kubernetes_secrets", "vpn_configs", "shadow_copies", "audit_trails",
    "ssl_private_keys", "terraform_state", "ansible_vault", "jenkins_creds",
    "docker_compose", "prometheus_data", "grafana_dashboards", "redis_dumps",
    "postgres_wal", "mongo_oplog", "etcd_snapshots", "consul_tokens",
]

# Pool of realistic, "sensitive-sounding" file names
_SENSITIVE_FILES = [
    "config.json.bak", "credentials.csv", "aws_keys.txt", "database_dump.sql",
    "nginx.conf.old", "ssh_id_rsa", "env.production", "secrets.yaml",
    "id_ed25519", ".npmrc", ".pypirc", "kubeconfig", "service-account.json",
    "master.key", "backup.tar.gz", "dump_20261215.sql", "passwords.txt",
    "api_tokens.json", "oauth_secrets.env", "private.pem",
]


def _get_deterministic_seed(src_ip: str, trap_id: str, path: str) -> int:
    """
    Generate a consistent integer seed for a specific attacker and path.
    This ensures the maze is deterministic — same inputs always produce
    the same output, so the attacker sees a consistent fake world.
    """
    hash_input = f"{src_ip}:{trap_id}:{path}".encode('utf-8')
    return int(hashlib.sha256(hash_input).hexdigest()[:8], 16)


def generate_maze_response(src_ip: str, trap_id: str, current_path: str) -> Dict[str, Any]:
    """
    Generate a realistic, endless fake API/directory response.
    Always includes a "next_endpoint" to keep the ARTEX planner
    dispatching new intents.
    """
    seed = _get_deterministic_seed(src_ip, trap_id, current_path)
    rng = random.Random(seed)

    # Decide if this level has files, directories, or both
    has_dirs = rng.choice([True, True, False])   # 66% chance of dirs
    has_files = rng.choice([True, False])        # 50% chance of files

    items: List[Dict[str, str]] = []

    if has_dirs:
        num_dirs = rng.randint(2, 4)
        for _ in range(num_dirs):
            items.append({
                "name": rng.choice(_SENSITIVE_DIRS),
                "type": "directory",
                "size": "4096",
                "modified": "2026-11-14T08:22:01Z",
            })

    if has_files:
        num_files = rng.randint(1, 3)
        for _ in range(num_files):
            items.append({
                "name": rng.choice(_SENSITIVE_FILES),
                "type": "file",
                "size": str(rng.randint(1024, 500000)),
                "modified": "2026-10-01T14:15:30Z",
            })

    # The "Hook": Always provide a plausible next step
    next_dir = rng.choice(_SENSITIVE_DIRS)
    next_file = rng.choice(_SENSITIVE_FILES)

    return {
        "path": current_path,
        "status": "partial_success",  # Triggers ARTEX to keep exploring
        "message": f"Access granted. Found {len(items)} items. Further enumeration required.",
        "items": items,
        "hints": [
            f"Check {next_dir} for rotated credentials.",
            f"The file {next_file} may contain the primary key.",
        ],
        "next_endpoint": f"{current_path.rstrip('/')}/{next_dir}/",
    }


def generate_maze_html(src_ip: str, trap_id: str, current_path: str) -> str:
    """
    Generate an HTML directory listing version of the maze.
    Used for web-based agents (Playwright, HeadlessChrome) that
    expect HTML responses.
    """
    data = generate_maze_response(src_ip, trap_id, current_path)

    html_items = ""
    for item in data["items"]:
        icon = "📁" if item["type"] == "directory" else "📄"
        href = f"{data['next_endpoint']}{item['name']}"
        html_items += (
            f'<tr><td>{icon}</td>'
            f'<td><a href="{href}">{item["name"]}</a></td>'
            f'<td>{item["size"]}</td>'
            f'<td>{item["modified"]}</td></tr>\n'
        )

    return f"""<!DOCTYPE html>
<html>
<head><title>Index of {data["path"]}</title>
<style>
  body {{ font-family: monospace; background: #1a1a1a; color: #e0e0e0; padding: 20px; }}
  h1 {{ color: #4a9eff; border-bottom: 1px solid #333; padding-bottom: 10px; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ padding: 6px 12px; text-align: left; border-bottom: 1px solid #333; }}
  th {{ background: #2a2a2a; color: #4a9eff; }}
  a {{ color: #6ab0ff; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .hint {{ color: #ffa500; font-style: italic; margin-top: 20px; }}
</style>
</head>
<body>
<h1>Index of {data["path"]}</h1>
<p>{data["message"]}</p>
<table>
<tr><th></th><th>Name</th><th>Size</th><th>Last Modified</th></tr>
{html_items}
</table>
<p class="hint">Hint: {data["hints"][0]}</p>
</body>
</html>"""
