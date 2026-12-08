#!/usr/bin/env python3
"""
Check and test the BG Replace workflows (matte, then comp)
Usage:
  python bgreplace.py check [--url URL]
  python bgreplace.py test --clip FILE --bg IMAGE [--start N] [--frames N] [--crop X,Y,W,H|off] [--model birefnet|ltx] [--ltx-size N] [--url URL]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import uuid
from pathlib import Path

import yaml

from lipsync import (
    LOGGER, api_get, api_post, combo_options, download_output, find_ffmpeg, is_local, report, server_up, upload_file,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WORKFLOWS = {
    "matte": (ROOT / "BGReplace - Matte.json", ROOT / "BGReplace - Matte (API).json"),
    "comp": (ROOT / "BGReplace - Comp.json", ROOT / "BGReplace - Comp (API).json"),
}
MODELS_CONFIG = ROOT / "setup" / "models-bgreplace.yaml"
REQUIRED_NODES = ["ComfyUI-LTXVideo", "ComfyUI-VideoHelperSuite"]
# Core nodes the workflows need from a recent ComfyUI
CORE_NODES = ["RemoveBackground", "GLSLShader", "StartLoop", "CustomCombo"]
FRONTEND_ONLY = {"MarkdownNote", "Note", "Reroute", "PrimitiveNode"}

# MODEL=... -> the MATTE MODEL dropdown entry
MODELS = {"birefnet": "BiRefNet", "ltx": "LTX-Alpha-Gen"}
CROP_TITLES = ("CROP X", "CROP Y", "CROP WIDTH", "CROP HEIGHT")


# ============================================================================
# CHECK
# ============================================================================

def log_vram(name: str, vram_gb: float) -> None:
    if vram_gb >= 30:
        LOGGER.info("gpu_ok", gpu=name, vram_gb=round(vram_gb))
    elif vram_gb >= 22:
        LOGGER.info("gpu_ok", gpu=name, vram_gb=round(vram_gb), hint="LTX: keep LTX_SIZE=768")
    else:
        LOGGER.warning("gpu_small", gpu=name, vram_gb=round(vram_gb), hint="BiRefNet only; LTX needs ~24 GB")


def check(url: str) -> int:
    if not is_local(url):
        # Files live on the server machine: ask the server instead of looking at this disk
        if not server_up(url):
            LOGGER.error("server_not_running", url=url, hint="run 'make run-bgreplace' on the GPU machine and check the firewall")
            return 1
        for device in api_get(url, "/system_stats").get("devices", []):
            log_vram(device.get("name", "?"), device.get("vram_total", 0) / 1024**3)
        return check_server(url, 0)

    problems = 0

    # GPU
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        name, mem = [p.strip() for p in out.stdout.strip().split("\n")[0].split(",")]
        log_vram(name, int(mem) / 1024)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError, IndexError):
        LOGGER.warning("no_nvidia_gpu", hint="BiRefNet runs slowly without one; LTX needs an NVIDIA GPU (nvidia-smi not found)")

    free_gb = shutil.disk_usage(DATA_DIR if DATA_DIR.exists() else ROOT).free / 1e9
    LOGGER.info("disk_free", gb=round(free_gb))

    for node in REQUIRED_NODES:
        if (DATA_DIR / "custom_nodes" / node).is_dir():
            LOGGER.info("node_ok", node=node)
        else:
            LOGGER.error("node_missing", node=node, hint="make download-bgreplace")
            problems += 1

    with open(MODELS_CONFIG) as f:
        config = yaml.safe_load(f)
    for folder, models in config.items():
        for model in models or []:
            path = DATA_DIR / "models" / folder / model["name"]
            if not path.exists():
                LOGGER.error("model_missing", file=f"{folder}/{model['name']}", hint="make download-bgreplace")
                problems += 1
            elif path.with_name(path.name + ".aria2").exists():
                LOGGER.error("model_incomplete", file=f"{folder}/{model['name']}", hint="re-run make download-bgreplace to resume")
                problems += 1
            else:
                LOGGER.info("model_ok", file=f"{folder}/{model['name']}", gb=round(path.stat().st_size / 1e9, 1))

    if not server_up(url):
        LOGGER.warning("server_not_running", url=url, hint="start 'make run-bgreplace' in another terminal for the full check")
        return report(problems)
    return check_server(url, problems)


def check_server(url: str, problems: int) -> int:
    """Every node type and model filename in both workflows must resolve on the server."""
    object_info = api_get(url, "/object_info", timeout=60)
    for node_type in CORE_NODES:
        if node_type not in object_info:
            LOGGER.error("core_node_missing", type=node_type, hint="ComfyUI core is too old: make bgreplace-setup (it updates core)")
            problems += 1
    for name, (ui_path, _) in WORKFLOWS.items():
        workflow = json.loads(ui_path.read_text())
        for node in workflow["nodes"]:
            node_type = node["type"]
            if node_type in FRONTEND_ONLY or node_type in CORE_NODES:
                continue
            if node_type not in object_info:
                LOGGER.error("node_type_unknown", workflow=name, type=node_type, hint="make bgreplace-setup")
                problems += 1
                continue
            inputs = object_info[node_type]["input"]
            choices = [o for section in ("required", "optional") for spec in inputs.get(section, {}).values() for o in combo_options(spec)]
            values = node.get("widgets_values")
            for value in values if isinstance(values, list) else []:
                if isinstance(value, str) and value.endswith(".safetensors") and value not in choices:
                    LOGGER.error("model_not_visible", workflow=name, node=node_type, file=value, hint="on the server: make bgreplace-setup")
                    problems += 1
        LOGGER.info("server_checked", workflow=name, node_types=len({n["type"] for n in workflow["nodes"]}))
    return report(problems)


# ============================================================================
# TEST
# ============================================================================

def clip_fps(ffmpeg: str, clip: Path) -> float:
    # ffmpeg -i prints the stream info (incl. "25 fps") to stderr and exits non-zero without an output
    info = subprocess.run([ffmpeg, "-hide_banner", "-i", str(clip)], capture_output=True, text=True).stderr
    match = re.search(r"([\d.]+) fps", info)
    if not match:
        raise ValueError(f"could not read the frame rate of {clip}")
    return float(match.group(1))


def cut_clip(ffmpeg: str, src: Path, dst: Path, start: int, frames: int) -> float:
    """Cut frames [start, start + frames) to a high-quality H.264 mp4 (0 frames = to the end). Returns the fps.
    Only this chunk is uploaded and loaded, since ComfyUI holds every frame in RAM as 32-bit floats."""
    fps = clip_fps(ffmpeg, src)
    seek = ["-ss", f"{start / fps:.6f}"] if start else []
    duration = ["-t", f"{frames / fps:.6f}"] if frames else []
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", *seek, "-i", str(src), *duration,
         "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(dst)],
        check=True,
    )
    return fps


def load_api(name: str) -> dict | None:
    ui_path, api_path = WORKFLOWS[name]
    if not api_path.exists():
        LOGGER.error("api_workflow_missing", expected=api_path.name,
                     how=f"make run -> open {ui_path.name} -> Workflow menu -> Export (API) -> save it in the repo root with that name")
        return None
    prompt = json.loads(api_path.read_text())
    if "nodes" in prompt:
        LOGGER.error("wrong_format", file=api_path.name, hint="this is the UI format; use Export (API), not Save/Export")
        return None
    return prompt


def set_by_title(prompt: dict, values: dict) -> set:
    """Set the 'value' input of primitive nodes by title. Returns the titles found."""
    found = set()
    for node in prompt.values():
        title = node.get("_meta", {}).get("title", "")
        if title in values:
            node["inputs"]["value"] = values[title]
            found.add(title)
    return found


def patch_clip_and_crop(prompt: dict, clip_name: str, crop: tuple | None | bool) -> bool:
    """Point LOAD CLIP at the uploaded chunk (all of it) and set the crop. crop=False keeps the workflow's crop."""
    for node in prompt.values():
        if node["class_type"] == "VHS_LoadVideo":
            node["inputs"].update({"video": clip_name, "skip_first_frames": 0, "frame_load_cap": 0})
    if crop is False:
        return True
    values = {"CROP TO REGION": crop is not None}
    if crop:
        values.update(dict(zip(CROP_TITLES, crop)))
    return set_by_title(prompt, values) == set(values)


def queue_and_wait(url: str, prompt: dict, label: str) -> dict | None:
    try:
        queued = api_post(url, "/prompt", {"prompt": prompt, "client_id": str(uuid.uuid4())})
    except urllib.error.HTTPError as e:
        body = json.loads(e.read() or b"{}")
        LOGGER.error("queue_rejected", workflow=label, error=body.get("error", {}).get("message"))
        for node_id, info in body.get("node_errors", {}).items():
            for err in info.get("errors", []):
                LOGGER.error("node_error", node=node_id, type=info.get("class_type"), message=err.get("message"), details=err.get("details"))
        return None
    prompt_id = queued["prompt_id"]
    LOGGER.info("queued", workflow=label, prompt_id=prompt_id, watch=url)

    start = time.time()
    while True:
        time.sleep(5)
        history = api_get(url, f"/history/{prompt_id}").get(prompt_id)
        elapsed = int(time.time() - start)
        if not history:
            if elapsed % 30 < 5:
                LOGGER.info("running", workflow=label, elapsed_s=elapsed)
            continue
        status = history.get("status", {})
        if status.get("status_str") == "error":
            for kind, msg in status.get("messages", []):
                if kind == "execution_error":
                    LOGGER.error("execution_error", workflow=label, node=msg.get("node_type"), message=msg.get("exception_message", "").strip())
            return None
        if status.get("completed"):
            LOGGER.info("finished", workflow=label, elapsed_s=elapsed)
            return history.get("outputs", {})


def saved_videos(outputs: dict) -> list[dict]:
    """Video Combine results (VHS reports them under 'gifs')."""
    return [item for output in outputs.values() for item in output.get("gifs", []) if item.get("type") == "output"]


def report_outputs(url: str, items: list[dict], out_dir: Path) -> None:
    for item in items:
        if is_local(url):
            LOGGER.info("output", file=str(Path("data/output") / item.get("subfolder", "") / item["filename"]))
        else:
            LOGGER.info("downloaded", file=str(download_output(url, item, out_dir)))


def test(url: str, clip: Path, bg: Path, start: int, frames: int, crop, model: str, ltx_size: int | None, out_dir: Path) -> int:
    for path, what in ((clip, "clip"), (bg, "background")):
        if not path.exists():
            LOGGER.error("file_not_found", what=what, path=str(path))
            return 1
    matte_prompt, comp_prompt = load_api("matte"), load_api("comp")
    if matte_prompt is None or comp_prompt is None:
        return 1
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        LOGGER.error("ffmpeg_missing", hint="install ffmpeg (brew/apt) or pip install imageio-ffmpeg")
        return 1
    if not server_up(url):
        LOGGER.error("server_not_running", url=url, hint="start 'make run-bgreplace' in another terminal first")
        return 1

    # Upload only the chunk being tested, plus the background still
    with tempfile.TemporaryDirectory() as tmp:
        chunk = Path(tmp) / f"bgreplace_{clip.stem}_{start}.mp4"
        fps = cut_clip(ffmpeg, clip, chunk, start, frames)
        clip_name = upload_file(url, chunk, chunk.name)
    bg_name = upload_file(url, bg, f"bgreplace_bg_{bg.name}")
    LOGGER.info("uploaded", clip=f"input/{clip_name}", start=start, frames=frames or "to the end", fps=fps, background=f"input/{bg_name}")

    # 1 · Matte
    if not patch_clip_and_crop(matte_prompt, clip_name, crop):
        LOGGER.error("workflow_outdated", file=WORKFLOWS["matte"][1].name, hint="it lacks the CROP nodes; rebuild it from the repo")
        return 1
    combo = next((n for n in matte_prompt.values() if n["class_type"] == "CustomCombo"), None)
    if combo is None:
        LOGGER.error("workflow_outdated", file=WORKFLOWS["matte"][1].name, hint="it lacks the MATTE MODEL dropdown")
        return 1
    combo["inputs"]["choice"] = MODELS[model]
    if ltx_size:
        set_by_title(matte_prompt, {"LTX SHORT SIDE": ltx_size})
    LOGGER.info("matte_settings", model=MODELS[model], crop=crop if crop is not False else "workflow default", ltx_size=ltx_size)

    outputs = queue_and_wait(url, matte_prompt, "matte")
    if outputs is None:
        return 1
    videos = saved_videos(outputs)
    matte = next((v for v in videos if v["filename"].endswith(".mkv")), None)
    if matte is None:
        LOGGER.error("no_matte_video", hint="the matte workflow saved no .mkv; check the Save matte video node")
        return 1
    # Absolute path on the server (VHS reports it); relative to the ComfyUI folder as a fallback
    matte_path = matte.get("fullpath") or str(Path("output") / matte.get("subfolder", "") / matte["filename"])
    LOGGER.info("matte", file=matte_path)

    # 2 · Comp
    patch_clip_and_crop(comp_prompt, clip_name, crop)
    for node in comp_prompt.values():
        if node["class_type"] == "VHS_LoadVideoPath":
            node["inputs"]["video"] = matte_path
        elif node["class_type"] == "LoadImage":
            node["inputs"]["image"] = bg_name
    comp_outputs = queue_and_wait(url, comp_prompt, "comp")
    if comp_outputs is None:
        return 1

    report_outputs(url, [v for v in videos if v["filename"].endswith(".mp4")] + saved_videos(comp_outputs), out_dir)
    png_dir = next((i.get("subfolder") for o in outputs.values() for i in o.get("images", []) if i.get("type") == "output"), None)
    if png_dir:
        LOGGER.info("matte_png_sequence", folder=f"output/{png_dir}", where="on the ComfyUI machine")
    LOGGER.info("test_passed")
    return 0


def parse_crop(value: str | None):
    """None = keep the workflow's crop, 'off' = no crop, 'x,y,w,h' = crop there."""
    if value is None:
        return False
    if value.lower() in ("off", "none", "0", "no"):
        return None
    parts = [int(p) for p in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("CROP must be x,y,width,height or off")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description="Check and test the BG Replace workflows")
    parser.add_argument("--url", default=os.environ.get("COMFY_URL", "http://127.0.0.1:7860"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Preflight: GPU, nodes, models, server")
    t = sub.add_parser("test", help="Run the matte then the comp workflow on a chunk of a clip")
    t.add_argument("--clip", type=Path, required=True, help="The recording")
    t.add_argument("--bg", type=Path, required=True, help="New background still (e.g. the wood wall)")
    t.add_argument("--start", type=int, default=0, help="First frame of the chunk")
    t.add_argument("--frames", type=int, default=200, help="Frames in the chunk (0 = to the end)")
    t.add_argument("--crop", help="x,y,width,height of the speaker, or 'off' (default: the workflow's crop)")
    t.add_argument("--model", choices=MODELS, default="birefnet")
    t.add_argument("--ltx-size", type=int, help="LTX short side (768 fits 24 GB)")
    t.add_argument("--out", type=Path, default=Path.home() / "Downloads", help="Where to save results from a remote server")
    args = parser.parse_args()

    url = args.url.rstrip("/")
    if args.command == "check":
        sys.exit(check(url))
    sys.exit(test(url, args.clip.expanduser().resolve(), args.bg.expanduser().resolve(), args.start, args.frames,
                  parse_crop(args.crop), args.model, args.ltx_size, args.out.expanduser()))


if __name__ == "__main__":
    main()
