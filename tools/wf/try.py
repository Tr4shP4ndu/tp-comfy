#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Run a built workflow on the server with its defaults (`make try W=1-create/zimage`).

Overrides by node title: SET='UPSCALE=true; LOOK=Neon Noir; SEED=7'. Booleans, numbers and dropdown choices are
converted. An image or video control takes a file name in ComfyUI's input folder (START_FRAME=shot.png); KEY.field=value
sets one input of any node (IMAGE_SIZE.aspect_ratio=16:9 (Widescreen)). Images the run saves are downloaded to OUT (default ~/Downloads/comfy-try).
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = HERE / ".cache" / "api"
URL = (os.environ.get("COMFY_URL") or f"http://127.0.0.1:{os.environ.get('PORT') or 7860}").rstrip("/")


def convert(text: str):
    low = text.strip().lower()
    if low in ("true", "on", "yes"):
        return True
    if low in ("false", "off", "no"):
        return False
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text.strip()


def apply(prompt: dict, overrides: str, strict: bool = True):
    def norm(s):
        return s.strip().lower().replace("_", " ")

    for item in filter(None, (s.strip() for s in overrides.split(";"))):
        title, _, value = item.partition("=")
        field = None
        if "." in title and not title.strip()[-1].isdigit():      # KEY.field=value sets one input of that node
            title, _, field = title.rpartition(".")
            field = field.strip()
        # a control's key (PROMPT HELPER / PROMPT_HELPER), else a node's full title
        node = (next((n for n in prompt.values() if norm(n["_meta"].get("key", "")) == norm(title)), None)
                or next((n for n in prompt.values() if n["_meta"]["title"].lower() == title.strip().lower()), None))
        if node is None:
            if strict:
                sys.exit(f"  ✗ no node titled '{title.strip()}'")
            print(f"  · (no '{title.strip()}' here, skipped)")
            continue
        inputs = node["inputs"]
        if field:
            if field not in inputs:
                sys.exit(f"  ✗ '{title.strip()}' has no input '{field}': {', '.join(k for k in inputs if not isinstance(inputs[k], list))}")
            inputs[field] = convert(value)
        elif node["class_type"] in ("LoadImage", "LoadImageMask"):
            inputs["image"] = value.strip()
        elif node["class_type"] == "LoadVideo":
            inputs["file"] = value.strip()
        elif node["class_type"] == "CustomCombo":
            options = [inputs[k] for k in sorted((k for k in inputs if k.startswith("option")), key=lambda k: int(k[6:])) if inputs[k]]
            if value.strip() not in options:
                sys.exit(f"  ✗ {title.strip()} must be one of: {', '.join(options)}")
            inputs["choice"], inputs["index"] = value.strip(), options.index(value.strip())
        elif "value" in inputs:
            inputs["value"] = convert(value)
        else:
            sys.exit(f"  ✗ '{title.strip()}' is not a simple control (PrimitiveX / dropdown)")
        print(f"  · {title.strip()} = {value.strip()}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    # W=<folder> runs every workflow in it; W=<folder>/<prefix> the ones whose file name starts with the prefix
    files = []
    if name:
        files = sorted(API.glob(f"{name}/**/*.api.json")) or sorted((API / name).parent.glob(f"{Path(name).name}*.api.json"))
    if not files:
        built = sorted({str(p.parent.relative_to(API)) for p in API.glob("**/*.api.json")})
        sys.exit(f"  ✗ usage: make try W=<workflow>   built: {', '.join(built) or 'none (make build)'}")
    out_dir = Path(os.environ.get("OUT") or "~/Downloads/comfy-try").expanduser()
    for path in files:
        prompt = json.loads(path.read_text())
        print(f"==> {path.name.removesuffix('.api.json')}")
        if not prompt:
            print("  · notes only, nothing to run")
            continue
        apply(prompt, os.environ.get("SET", ""), strict=len(files) == 1)
        req = urllib.request.Request(f"{URL}/prompt", data=json.dumps({"prompt": prompt, "client_id": str(uuid.uuid4())}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            pid = json.load(urllib.request.urlopen(req, timeout=300))["prompt_id"]
        except urllib.error.HTTPError as e:
            body = json.loads(e.read() or b"{}")
            print(f"  ✗ rejected: {body.get('error', {}).get('message')}")
            for node_id, info in body.get("node_errors", {}).items():
                for err in info.get("errors", []):
                    print(f"      node {node_id} ({info.get('class_type')}): {err.get('message')} {err.get('details') or ''}")
            sys.exit(1)
        except OSError:
            sys.exit(f"  ✗ ComfyUI is not reachable at {URL}: make up")
        start = time.time()
        while True:
            time.sleep(1.5)
            h = json.load(urllib.request.urlopen(f"{URL}/history/{pid}", timeout=300)).get(pid)
            if not h:
                continue
            status = h["status"]
            if status.get("status_str") == "error":
                for kind, msg in status.get("messages", []):
                    if kind == "execution_error":
                        print(f"  ✗ {msg.get('node_type')}: {msg.get('exception_message', '').strip()}")
                sys.exit(1)
            if status.get("completed"):
                break
        print(f"  ✓ finished in {time.time() - start:.1f} s")
        saved = any(i.get("type") == "output" for o in h["outputs"].values() for i in o.get("images", []) + o.get("gifs", []))
        for out in h["outputs"].values():
            for item in out.get("images", []) + out.get("gifs", []):
                # Save Image is off in 1-create and the tutorials: with nothing saved, take the previews
                if item.get("type") != "output" and (saved or item.get("type") != "temp"):
                    continue
                q = urllib.parse.urlencode({"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": item["type"]})
                dst = out_dir / (item.get("subfolder", "") if item["type"] == "output" else path.name.removesuffix(".api.json")) / item["filename"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(urllib.request.urlopen(f"{URL}/view?{q}", timeout=300).read())
                print(f"  ✓ {dst}")
            if "text" in out:
                print(f"  · text: {str(out['text'])[:160]}")


if __name__ == "__main__":
    main()
