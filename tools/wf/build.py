#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Regenerate the workflows in workflows/ from the specs in tools/wf/specs/ (`make build`).

Node definitions come from the running server's /object_info (COMFY_URL, cached in tools/wf/.cache/), so widget
order and socket types match the installed ComfyUI. Every workflow is checked before it is written; the API prompt
of each one goes to tools/wf/.cache/api/ for `make try`.

usage: build.py [spec-module ...]     (default: every module in tools/wf/specs/)
"""
import importlib.util
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wf  # noqa: E402
import guide  # noqa: E402
import lesson_style  # noqa: E402

CACHE = HERE / ".cache"
URL = (os.environ.get("COMFY_URL") or f"http://127.0.0.1:{os.environ.get('PORT') or 7860}").rstrip("/")


def object_info() -> dict:
    cached = CACHE / "object_info.json"
    try:
        with urllib.request.urlopen(f"{URL}/object_info", timeout=60) as resp:
            data = resp.read()
        CACHE.mkdir(exist_ok=True)
        cached.write_bytes(data)
        return json.loads(data)
    except OSError:
        if cached.exists():
            print(f"  ! {URL} not reachable: using the cached node definitions")
            return json.loads(cached.read_text())
        sys.exit(f"  ✗ {URL} not reachable and no cache: start ComfyUI (make up / make run) first")


def deps_models(path: Path) -> set[tuple[str, str]]:
    """(folder, name) of every model a deps.yaml lists (a small reader: the build needs no YAML library)."""
    import re
    found, section, kind = set(), None, None
    for line in path.read_text().splitlines():
        if m := re.match(r"^(\w[\w-]*):", line):
            section, kind = m.group(1), None
        elif section == "models" and (m := re.match(r"^  (\w+):\s*$", line)):
            kind = m.group(1)
        elif section == "models" and kind and (m := re.match(r"^\s+name:\s*(\S+)\s*$", line)):
            found.add((kind, m.group(1)))
    return found


def check_deps() -> int:
    """Every model a workflow offers to download must be in its folder's deps.yaml (what `make install` fetches),
    with the same family folder. Extra entries are only reported."""
    missing = 0
    folders = sorted({p.parent for p in wf.WORKFLOWS.rglob("*.json") if "assets" not in p.parts})
    for folder in folders:
        need = set()
        for p in folder.glob("*.json"):
            w = json.loads(p.read_text())
            nodes = w.get("nodes", []) + [n for sg in (w.get("definitions") or {}).get("subgraphs", []) for n in sg["nodes"]]
            for n in nodes:
                for m in (n.get("properties") or {}).get("models") or []:
                    need.add((m["directory"], m["name"]))
        deps = folder / "deps.yaml"
        have = deps_models(deps) if deps.exists() else set()
        rel = folder.relative_to(wf.WORKFLOWS)
        for d, name in sorted(need - have):
            print(f"  ✗ {rel}/deps.yaml lacks {d}/{name}")
            missing += 1
        for d, name in sorted(have - need):
            print(f"  · {rel}/deps.yaml lists {d}/{name}, which no workflow there offers to download")
    return missing


def main():
    wf.OBJECT_INFO.update(object_info())
    names = sys.argv[1:] or sorted(p.stem for p in (HERE / "specs").glob("*.py") if not p.stem.startswith("_"))
    failed = 0
    for name in names:
        spec = importlib.util.spec_from_file_location(f"specs.{name}", HERE / "specs" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for path, g in module.build():
            g = lesson_style.new_look(g, path)
            ui = g.workflow()
            guide.add_node_guides(ui, g.api, wf.OBJECT_INFO)
            ui["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"tp-comfy/{path.relative_to(wf.WORKFLOWS).as_posix()}"))  # stable: no diff noise
            problems = wf.validate(ui, strict=getattr(g, "strict", True))
            rel = path.relative_to(wf.WORKFLOWS)
            if problems:
                failed += 1
                print(f"  ✗ {rel}")
                for p in problems:
                    print(f"      {p}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(ui, indent=1, ensure_ascii=False))
            api = CACHE / "api" / rel.with_suffix(".api.json")
            api.parent.mkdir(parents=True, exist_ok=True)
            api.write_text(json.dumps(g.api, indent=1, ensure_ascii=False))
            sets = sum(n["type"] == "SetNode" for n in ui["nodes"])
            print(f"  ✓ {rel}: {len(ui['nodes'])} nodes ({sets} named links), {len(ui['groups'])} groups")
    guide.write_nodes_md(HERE.parent.parent / "docs" / "NODES.md", wf.OBJECT_INFO, wf.WORKFLOWS)
    missing = check_deps()
    if failed:
        sys.exit(f"  ✗ {failed} workflow(s) not written")
    if missing:
        sys.exit(f"  ✗ {missing} model(s) missing from deps.yaml files")


if __name__ == "__main__":
    main()
