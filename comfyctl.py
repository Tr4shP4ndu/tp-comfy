#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""
ComfyUI workspace tool. Usually run through the Makefile: `make help`.

Layout:
  comfy/        ComfyUI checkout (code only, never edited)
  .venv/        its Python
  data/         everything ComfyUI stores: models, custom_nodes, input, output, user, temp
                (ComfyUI's --base-directory; DATA_DIR moves it, e.g. to a bigger disk)
  essentials.yaml  node packs every machine gets (ComfyUI-Manager ships with ComfyUI and is enabled)
  workflows/    ComfyUI's Workflows sidebar: data/user/default/workflows links here, so whatever
                is saved in ComfyUI lands in the repo. A folder may have a deps.yaml (nodes + models).

Settings come from the environment (make loads .env): DATA_DIR, PORT, COMFY_URL, GPU_HOST, GPU_DIR, TORCH, HF_TOKEN
"""

import argparse
import configparser
import ctypes.util
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
COMFY = ROOT / "comfy"
VENV_PY = ROOT / ".venv" / "bin" / "python"
WORKFLOWS = ROOT / "workflows"
DATA = Path(os.environ.get("DATA_DIR") or ROOT / "data").expanduser().resolve()
SIDEBAR = DATA / "user" / "default" / "workflows"
ESSENTIALS = ROOT / "essentials.yaml"
MANAGER_REQS = COMFY / "manager_requirements.txt"
MANAGER_CONFIG = DATA / "user" / "__manager" / "config.ini"
COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
PYTHON_VERSION = "3.12"

PORT = os.environ.get("PORT") or "7860"
URL = (os.environ.get("COMFY_URL") or f"http://127.0.0.1:{PORT}").rstrip("/")
# Keep this much RAM free for decoded video frames (ComfyUI's default is ~10% of RAM)
CACHE_RAM_GB = "16"

# Node types that only exist in the browser and never reach the server (Set/Get: KJNodes named links)
FRONTEND_ONLY = {"MarkdownNote", "Note", "Reroute", "PrimitiveNode", "SetNode", "GetNode"}

# A deleted or private repo must fail the clone, not hang on a password prompt
os.environ["GIT_TERMINAL_PROMPT"] = "0"


# ============================================================================
# OUTPUT
# ============================================================================

TTY = sys.stdout.isatty()


def _color(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if TTY else text


def say(msg: str):
    print(_color("1;32", "==> ") + msg, flush=True)


def ok(msg: str):
    print(_color("32", "  ✓ ") + msg, flush=True)


def warn(msg: str):
    print(_color("33", "  ! ") + msg, flush=True)


def err(msg: str):
    print(_color("31", "  ✗ ") + msg, flush=True)


def die(msg: str):
    err(msg)
    sys.exit(1)


def must(*cmd, **kwargs):
    cmd = [str(c) for c in cmd]
    if subprocess.run(cmd, **kwargs).returncode != 0:
        die("failed: " + " ".join(cmd))


def pip(*args):
    """uv pip into the ComfyUI venv. The torch backend keeps PyTorch on the GPU build whatever pulls it in."""
    must("uv", "pip", "install", "--quiet", "--python", VENV_PY, "--torch-backend", os.environ.get("TORCH") or "auto", *args)


def need_setup():
    if not VENV_PY.exists() or not COMFY.exists():
        die("ComfyUI is not installed on this machine: run 'make setup' first")


# ============================================================================
# WORKFLOWS
# ============================================================================

def all_workflows() -> list[str]:
    """Folders that hold a workflow (.json files and/or deps.yaml), as paths like '1-create/zimage'."""
    folders = {p.parent for p in WORKFLOWS.rglob("*") if p.is_file() and (p.suffix == ".json" or p.name == "deps.yaml")}
    names = (f.relative_to(WORKFLOWS).as_posix() for f in folders if f != WORKFLOWS)
    return sorted(n for n in names if not any(part.startswith((".", "_")) for part in n.split("/")))


def expand(names: list[str]) -> list[str]:
    """Workflow names; a stage folder (e.g. '2-edit') stands for every workflow in it."""
    found = []
    for name in names:
        name = name.strip("/")
        hits = [w for w in all_workflows() if w == name or w.startswith(name + "/")]
        if not hits:
            die(f"unknown workflow '{name}'. Available: {', '.join(all_workflows())}")
        found += [h for h in hits if h not in found]
    return found


def load_deps(name: str) -> dict:
    folder = WORKFLOWS / name
    if not folder.is_dir():
        die(f"unknown workflow '{name}'. Available: {', '.join(all_workflows())}")
    path = folder / "deps.yaml"
    return (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def models_of(deps: dict) -> list[tuple[str, Path]]:
    return [(m["url"], DATA / "models" / folder / m["name"])
            for folder, items in (deps.get("models") or {}).items() for m in items or []]


def is_complete(path: Path) -> bool:
    return path.exists() and not path.with_name(path.name + ".aria2").exists()


def repo_name(url: str) -> str:
    return url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]


# ============================================================================
# SETUP / INSTALL / UPDATE / RUN
# ============================================================================

def link_sidebar():
    """Point ComfyUI's Workflows sidebar at the repo's workflows/ folder (a directory link survives ComfyUI's
    save-by-replace, so saved workflows land in the repo)."""
    SIDEBAR.parent.mkdir(parents=True, exist_ok=True)
    target = Path(os.path.relpath(WORKFLOWS, SIDEBAR.parent))
    if SIDEBAR.is_symlink():
        if SIDEBAR.resolve() == WORKFLOWS.resolve():
            ok(f"Workflows sidebar -> {WORKFLOWS.relative_to(ROOT)}/")
            return
        SIDEBAR.unlink()
    elif SIDEBAR.exists():
        warn(f"{SIDEBAR} is a real folder: move its workflows into {WORKFLOWS}/ and delete it, then re-run")
        return
    SIDEBAR.symlink_to(target, target_is_directory=True)
    ok(f"Workflows sidebar -> {WORKFLOWS.relative_to(ROOT)}/")


def essential_nodes() -> list[str]:
    return (yaml.safe_load(ESSENTIALS.read_text()) or {}).get("nodes") or [] if ESSENTIALS.exists() else []


def setup_manager():
    """ComfyUI-Manager ships with ComfyUI as a pip package. When ComfyUI listens on the network, the Manager
    only installs nodes and models in 'personal_cloud' mode (a private server, like a GPU box on the home LAN)."""
    if not MANAGER_REQS.exists():
        warn("this ComfyUI has no built-in Manager: 'make update' to get a newer ComfyUI")
        return
    pip("-r", MANAGER_REQS)
    config = configparser.ConfigParser()
    config.read(MANAGER_CONFIG)
    if "default" not in config:
        config["default"] = {}
    # Only defaults: a value changed in the Manager's settings is kept
    config["default"].setdefault("network_mode", "personal_cloud")
    config["default"].setdefault("use_uv", "True")  # the venv is made by uv and has no pip
    MANAGER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    with open(MANAGER_CONFIG, "w") as f:
        config.write(f)
    ok(f"ComfyUI-Manager (network_mode {config['default']['network_mode']})")


def cmd_setup(args):
    for sub in ("models", "custom_nodes", "input", "output"):
        (DATA / sub).mkdir(parents=True, exist_ok=True)
    ok(f"data folder: {DATA}")
    link_sidebar()
    if COMFY.exists():
        ok("ComfyUI already cloned ('make update' pulls it)")
    else:
        say("Cloning ComfyUI")
        must("git", "clone", "--depth=1", COMFY_REPO, COMFY)
    if not VENV_PY.exists():
        say(f"Creating the Python {PYTHON_VERSION} venv")
        must("uv", "venv", "--quiet", "--python", PYTHON_VERSION, ROOT / ".venv")
    say(f"Installing ComfyUI's requirements and PyTorch (backend: {os.environ.get('TORCH') or 'auto'})")
    pip("-r", COMFY / "requirements.txt")
    gpu = probe_torch()
    if gpu:
        ok(f"PyTorch {gpu['torch']}, {gpu['device']}")
    say("ComfyUI-Manager and the essential node packs (essentials.yaml)")
    setup_manager()
    for url in essential_nodes():
        install_node(url)
    say("Setup done. Next: make run (and make install W=<workflow> for a workflow's nodes and models)")


def install_node(url: str):
    dest = DATA / "custom_nodes" / repo_name(url)
    if url.startswith("./"):  # a node of this repo (tools/...): linked, so it stays in step with the repo
        src = ROOT / url
        if not src.is_dir():
            die(f"{url} is not in this repo")
        if not dest.is_symlink() and not dest.exists():
            dest.symlink_to(os.path.relpath(src, dest.parent), target_is_directory=True)
        ok(f"{dest.name} (from {url})")
        return
    if dest.exists():
        ok(f"{dest.name} ('make update' pulls it)")
    else:
        say(f"Cloning {dest.name}")
        must("git", "clone", "--quiet", "--depth=1", "--recurse-submodules", "--shallow-submodules", url, dest)
    if (dest / "requirements.txt").exists():
        pip("-r", dest / "requirements.txt")


def download(todo: list[tuple[str, Path]]):
    """Fetch (url, path) pairs. aria2c is much faster on large files; curl is the fallback. Both resume."""
    token = os.environ.get("HF_TOKEN")
    auth = lambda url: f"Authorization: Bearer {token}" if token and "huggingface.co" in url else None
    if shutil.which("aria2c"):
        lines = []
        for url, path in todo:
            lines += [url, f"  out={path.relative_to(DATA / 'models')}"]
            if auth(url):
                lines.append(f"  header={auth(url)}")
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write("\n".join(lines) + "\n")
            f.flush()
            must("aria2c", "-x", "10", "-s", "10", "--disable-ipv6", "--continue=true", "--auto-file-renaming=false",
                 "--console-log-level=warn", "--summary-interval=0", "--dir", DATA / "models", "--input-file", f.name)
        return
    for url, path in todo:
        say(f"Downloading {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        header = ["-H", auth(url)] if auth(url) else []
        must("curl", "-fL", "--retry", "3", "-C", "-", *header, "-o", part, url)
        part.rename(path)


def cmd_install(args):
    need_setup()
    names = [n for n in (expand(args.workflows) if args.workflows else all_workflows()) if (WORKFLOWS / n / "deps.yaml").exists()]
    for name in names:
        deps = load_deps(name)
        say(f"Installing {name}")
        todo = [(url, path) for url, path in models_of(deps) if not is_complete(path)]
        if todo and deps.get("gated") and not os.environ.get("HF_TOKEN"):
            err("HF_TOKEN is not set and some models are gated:")
            for url in deps["gated"]:
                print(f"      1. accept the license at {url}")
            print("      2. create a read token at https://huggingface.co/settings/tokens")
            print("      3. put HF_TOKEN=hf_... in .env and run this again")
            sys.exit(1)
        for url in deps.get("nodes") or []:
            install_node(url)
        if deps.get("pip"):
            pip(*deps["pip"])
        if todo:
            say(f"Downloading {len(todo)} model file(s)")
            download(todo)
        ok("models present")
        for item in deps.get("inputs") or []:
            src = WORKFLOWS / name / item
            if src.exists():
                shutil.copy(src, DATA / "input" / Path(item).name)
            else:  # sample inputs aren't in the git repo; the workflow still loads, with your own files
                print(f"  - sample input {item} not here (not in the repo): load your own in the workflow")
    say("Done. Restart ComfyUI if it is running, so it loads new nodes")


def cmd_update(args):
    need_setup()
    say("Updating ComfyUI")
    must("git", "-C", COMFY, "pull", "--ff-only")
    pip("-r", COMFY / "requirements.txt")
    setup_manager()
    for url in essential_nodes():
        if not (DATA / "custom_nodes" / repo_name(url)).exists():
            install_node(url)
    for node in sorted((DATA / "custom_nodes").glob("*/.git")):
        node = node.parent
        say(f"Updating {node.name}")
        if subprocess.run(["git", "-C", str(node), "pull", "--ff-only", "--quiet"]).returncode != 0:
            warn(f"{node.name}: pull failed (local changes?), left as is")
        if (node / "requirements.txt").exists():
            pip("-r", node / "requirements.txt")
    say("Updated. Restart ComfyUI to use it")


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))  # no packet is sent; this just picks the outgoing interface
            return s.getsockname()[0]
    except OSError:
        return "localhost"


def port_in_use() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", int(PORT))) == 0


def cmd_run(args):
    need_setup()
    if port_in_use():
        if shutil.which("tmux") and subprocess.run(["tmux", "has-session", "-t", "comfy"], capture_output=True).returncode == 0:
            die(f"ComfyUI is already running in the background (tmux session 'comfy', from make up): "
                "'make logs' shows it, 'make down' stops it")
        die(f"port {PORT} is already in use by another program: stop it, or PORT=7861 make run")
    extra = [a for a in args.args if a != "--"]
    cmd = [str(VENV_PY), "main.py", "--listen", "0.0.0.0", "--port", PORT,
           "--base-directory", str(DATA), "--cache-ram", CACHE_RAM_GB,
           *(["--enable-manager"] if MANAGER_REQS.exists() else []), *extra]
    # Node installs from the Manager go through uv too: keep PyTorch on the GPU build
    os.environ.setdefault("UV_TORCH_BACKEND", os.environ.get("TORCH") or "auto")
    # Nodes that fetch their own weights through Hugging Face or torch.hub keep them in data/ too
    os.environ.setdefault("HF_HOME", str(DATA / "cache" / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(DATA / "cache" / "torch"))
    # OpenCV's EXR reader/writer (used by HDR/EXR nodes) is off unless this is set before it loads
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    if Path("/opt/cuda/bin/nvcc").exists():  # Arch and Manjaro keep the CUDA compiler here (11-3d/image-to-splat builds its trainer with it)
        os.environ.setdefault("CUDA_HOME", "/opt/cuda")
    if (DATA / "custom_nodes" / "ComfyUI-Q-Spider-GNM").exists():  # 8-face-body/face-capture
        # ComfyUI's shader nodes load ANGLE, which hides the Vulkan driver from Google's face models: without the real one
        # loaded first they run on one CPU core, 20 s a frame instead of 0.1
        vulkan = ctypes.util.find_library("vulkan")
        if vulkan and "vulkan" not in os.environ.get("LD_PRELOAD", ""):
            os.environ["LD_PRELOAD"] = " ".join(filter(None, (vulkan, os.environ.get("LD_PRELOAD"))))
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # JAX otherwise takes 75% of the GPU's memory
        os.environ.setdefault("GNM_CACHE_DIR", str(DATA / "models" / "gnm"))
    say(f"Starting ComfyUI: http://localhost:{PORT} here, http://{lan_ip()}:{PORT} from other computers")
    os.chdir(COMFY)
    os.execv(cmd[0], cmd)


# ============================================================================
# BACKGROUND SESSION (make up / down / logs): on GPU_HOST over ssh, or on this machine without it
# ============================================================================

HOST = os.environ.get("GPU_HOST")
WHERE = HOST or "this machine"


def on_gpu(command: str, tty: bool = False) -> list[str]:
    """A shell command for the GPU machine: over ssh when GPU_HOST is set, else here."""
    if HOST:
        return ["ssh", *(["-t"] if tty else []), HOST, command]
    return ["sh", "-c", command]


def cmd_up(args):
    if HOST and is_local():
        warn("GPU_HOST is set but COMFY_URL points here: fine with an ssh tunnel, otherwise set COMFY_URL in .env")
    if not server_up():
        gpu_dir = (os.environ.get("GPU_DIR") or "~/repos/tp-comfy") if HOST else shlex.quote(str(ROOT))
        say(f"Starting ComfyUI on {WHERE} in the background (tmux session 'comfy')")
        # A stopped or crashed session is replaced; its console stays open after an exit so 'make logs' shows why
        must(*on_gpu("tmux kill-session -t comfy 2>/dev/null; "
                     f"tmux new-session -d -s comfy -c {gpu_dir} 'make run; echo; echo ComfyUI exited. Ctrl-b d to detach; read'"))
        deadline = time.time() + 300
        while not server_up():
            if time.time() > deadline:
                die("ComfyUI did not come up in 5 minutes: 'make logs' shows its console")
            time.sleep(3)
    ok(f"ComfyUI is up: {URL}  ('make logs' shows its console, 'make down' stops it)")
    opener = "open" if sys.platform == "darwin" else shutil.which("xdg-open")
    if opener and (HOST or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        subprocess.run([opener, URL], capture_output=True)


def cmd_down(args):
    if subprocess.run(on_gpu("tmux kill-session -t comfy"), capture_output=True).returncode == 0:
        ok(f"ComfyUI stopped on {WHERE}")
    else:
        warn(f"no background ComfyUI on {WHERE} (one started with 'make run' stops with Ctrl-C in its terminal)")


def cmd_logs(args):
    cmd = on_gpu("tmux attach -t comfy", tty=True)
    os.execvp(cmd[0], cmd)


# ============================================================================
# CHECK
# ============================================================================

def is_local() -> bool:
    return urllib.parse.urlparse(URL).hostname in ("127.0.0.1", "localhost", "::1")


def api_get(path: str, timeout: float = 10):
    with urllib.request.urlopen(f"{URL}{path}", timeout=timeout) as resp:
        return json.load(resp)


def server_up() -> bool:
    try:
        api_get("/system_stats", timeout=3)
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


TORCH_PROBE = """
import json, torch
cuda = torch.cuda.is_available()
mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
p = torch.cuda.get_device_properties(0) if cuda else None
print(json.dumps({"torch": torch.__version__, "cuda": cuda,
                  "device": p.name if p else ("Apple GPU (MPS)" if mps else "CPU only"),
                  "vram": p.total_memory / 1024**3 if p else 0}))
"""


def probe_torch() -> dict | None:
    r = subprocess.run([str(VENV_PY), "-c", TORCH_PROBE], capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        err(f"PyTorch failed to load: {(r.stderr.strip().splitlines() or ['?'])[-1]}")
        return None


def combo_options(spec) -> list:
    """Choices of a combo input in /object_info (old and new formats)."""
    if not isinstance(spec, list) or not spec:
        return []
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options", [])
    return []


def check_files(name: str) -> int:
    """Nodes and models of a workflow's deps.yaml on this disk."""
    deps = load_deps(name)
    missing = [repo_name(u) for u in deps.get("nodes") or [] if not (DATA / "custom_nodes" / repo_name(u)).is_dir()]
    for _, path in models_of(deps):
        if not is_complete(path):
            missing.append(str(path.relative_to(DATA)) + ("" if not path.exists() else " (incomplete)"))
    if missing:
        err(f"{name}: missing {', '.join(missing)}: make install W={name}")
    elif deps:
        ok(f"{name}: nodes and models installed")
    return len(missing)


def check_server(name: str, object_info: dict) -> int:
    """Every node type and model file a workflow's .json files use must resolve on the server."""
    problems = 0
    for wf in sorted((WORKFLOWS / name).glob("*.json")):
        graph = json.loads(wf.read_text())
        before = problems
        for node in graph.get("nodes", []):
            node_type = node["type"]
            if node_type in FRONTEND_ONLY:
                continue
            if node_type not in object_info:
                err(f"{wf.name}: node '{node_type}' unknown to the server: make install W={name}, or make update (core)")
                problems += 1
                continue
            inputs = object_info[node_type]["input"]
            choices = {c for section in ("required", "optional") for spec in inputs.get(section, {}).values()
                       for c in combo_options(spec)}
            values = node.get("widgets_values")
            for value in values if isinstance(values, list) else []:
                if isinstance(value, str) and value.endswith(".safetensors") and value not in choices:
                    err(f"{wf.name}: model '{value}' not visible to the server: make install W={name}")
                    problems += 1
        if problems == before:
            ok(f"{wf.name}: the server has every node and model it uses")
    return problems


def cmd_check(args):
    names = expand(args.workflows) if args.workflows else all_workflows()
    problems = 0

    if is_local():
        say(f"This machine ({DATA})")
        need_setup()
        gpu = probe_torch()
        if gpu is None:
            problems += 1
        elif not gpu["cuda"] and sys.platform != "darwin":
            err(f"PyTorch {gpu['torch']} can't use an NVIDIA GPU ({gpu['device']}). After a driver update: reboot, "
                "nvidia-smi must work. Otherwise: TORCH=cu130 make setup")
            problems += 1
        else:
            ok(f"PyTorch {gpu['torch']}, {gpu['device']}" + (f", {gpu['vram']:.0f} GB VRAM" if gpu["vram"] else ""))
        ok(f"{shutil.disk_usage(DATA).free / 1e9:.0f} GB free disk")
        if not (SIDEBAR.is_symlink() and SIDEBAR.resolve() == WORKFLOWS.resolve()):
            err("the Workflows sidebar is not linked to workflows/: make setup")
            problems += 1
        missing = [repo_name(u) for u in essential_nodes() if not (DATA / "custom_nodes" / repo_name(u)).is_dir()]
        if missing:
            err(f"essential node packs missing: {', '.join(missing)}: make setup")
            problems += len(missing)
        else:
            ok(f"essential node packs: {', '.join(repo_name(u) for u in essential_nodes())}")
        if args.workflows:
            for name in names:
                problems += check_files(name)

    say(f"ComfyUI at {URL}")
    if not server_up():
        if is_local():
            warn("not running: 'make run' starts it (then this also checks what the server sees)")
        else:
            err("not running: 'make up' starts it (or 'make run' on the GPU machine)")
            problems += 1
    else:
        for device in api_get("/system_stats").get("devices", []):
            ok(f"{device.get('name', '?')}, {device.get('vram_total', 0) / 1024**3:.0f} GB VRAM")
        object_info = api_get("/object_info", timeout=120)
        ok(f"{len(object_info)} node types loaded")
        if args.workflows:
            for name in names:
                problems += check_server(name, object_info)

    if not args.workflows:
        print(f"\n  workflows: {', '.join(all_workflows())}. 'make check W=<name>' checks one's nodes and models")
    if problems:
        die(f"{problems} problem(s)")
    say("All good")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="ComfyUI + PyTorch + Manager + essential nodes, data/, the sidebar link").set_defaults(func=cmd_setup)
    p = sub.add_parser("install", help="a workflow's nodes and models from its deps.yaml (default: all)")
    p.add_argument("workflows", nargs="*")
    p.set_defaults(func=cmd_install)
    sub.add_parser("update", help="pull ComfyUI and the installed nodes").set_defaults(func=cmd_update)
    p = sub.add_parser("run", help="start ComfyUI; arguments after -- go to ComfyUI")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("check", help="GPU, ComfyUI, and with workflows: their nodes and models")
    p.add_argument("workflows", nargs="*")
    p.set_defaults(func=cmd_check)
    sub.add_parser("up", help="start ComfyUI in the background (on GPU_HOST, or here) and open it").set_defaults(func=cmd_up)
    sub.add_parser("down", help="stop the background ComfyUI").set_defaults(func=cmd_down)
    sub.add_parser("logs", help="attach to the background ComfyUI console").set_defaults(func=cmd_logs)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
