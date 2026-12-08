# ComfyUI Workspace

ComfyUI on a GPU machine, used from the browser of any computer, with everything it stores in one `data/` folder.

```
Makefile          the commands (make help)
comfyctl.py       what they do: one script, run by uv
comfy/  .venv/    ComfyUI and its Python: code only, rebuilt by make setup (gitignored)
data/             everything ComfyUI stores (gitignored)
workflows/        ComfyUI's Workflows sidebar, versioned in the repo
.env              this machine's settings (gitignored, see .env.example)
_delete/          parked: the old node/model lists and Image Generation workflow
```

## data/

ComfyUI runs with `--base-directory data`, so there are no symlinks to keep in sync:

```
data/
├── models/         checkpoints, loras, vae, text_encoders, ...
├── custom_nodes/   installed node packs
├── input/  output/
├── user/default/   ComfyUI settings; workflows/ -> ../../../workflows (the one symlink)
├── cache/          Hugging Face / torch.hub downloads made by nodes
└── temp/
```

To keep it on another disk, set `DATA_DIR=/path` in `.env` and run `make setup`. Back up or move `data/` and you have moved the whole install, apart from code that `make setup` rebuilds.

## GPU machine

Needs [uv](https://docs.astral.sh/uv/), git, and `aria2` for fast model downloads (curl is the fallback).

```bash
make setup     # ComfyUI + PyTorch matching the GPU, data/, sidebar link (safe to re-run)
make run       # ComfyUI on the network at :7860 in this terminal (Ctrl-C stops it), ARGS=--lowvram etc. go to ComfyUI
make up        # or in the background (tmux): make logs shows it, make down stops it
make check     # GPU, PyTorch, and what the running server has loaded
make update    # pull ComfyUI and the installed node packs
```

## From another computer

Put the GPU machine in `.env`:

```bash
GPU_HOST=my-gpu-box                   # its ssh host (from ~/.ssh/config)
COMFY_URL=http://192.168.1.50:7860    # its ComfyUI address
```

```bash
make up       # start ComfyUI there in the background and open it in the browser
make logs     # its console (Ctrl-b d to detach)
make down     # stop it
make check    # the same checks, asked from the server
```

Only uv is needed on this computer. In the browser, the upload buttons on load nodes send files from here; right-click an output → Save to download it.

ComfyUI has no login: anyone who can reach port 7860 can use it. Keep it on the home network; from outside, use [Tailscale](https://tailscale.com) or an ssh tunnel (`ssh -L 7860:localhost:7860 my-gpu-box`, then `COMFY_URL=http://localhost:7860`).

## Workflows

`workflows/` is ComfyUI's Workflows sidebar: whatever you save or organise there in ComfyUI lands in this folder, ready to commit. One folder per workflow:

```
workflows/<name>/
├── *.json          the workflow(s)
├── deps.yaml       optional: the node packs and models it needs
└── ...             optional: files it needs in data/input (listed under inputs:)
```

```yaml
# deps.yaml
gated:              # Hugging Face licenses to accept before install (needs HF_TOKEN in .env)
  - https://huggingface.co/Lightricks/LTX-2.5
nodes:              # node pack git URLs, cloned into data/custom_nodes with their requirements
  - https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite
models:             # <data/models folder>: [{url, name}]
  loras:
    - url: https://huggingface.co/.../file.safetensors
      name: file.safetensors
inputs:             # files from this folder copied into data/input
  - placeholder.wav
```

```bash
make install W=<name>   # clone its nodes, install their requirements, download missing models
make check W=<name>     # are they on disk, and does the running server resolve every node and model in its .json files
```

| Workflow | What | Models |
|---|---|---|
| `lipsync` | LTX-2.3 Dub-It: an actor in a clip says a new line, voice cloned from the clip | ~50 GB |
| `bgreplace` | Matte a talking head without a green screen, then comp it over a new background | ~41 GB |

**Licenses:** BiRefNet is MIT. LTX-2.3/2.5 and their LoRAs are under the LTX-2.x Community License (commercial use allowed for entities under $10M annual revenue). Check before client work.

## Troubleshooting

- **`make check` says PyTorch can't use the GPU:** after an NVIDIA driver or kernel update on Linux, reboot (`nvidia-smi` must work). If it still fails, `TORCH=cu130 make setup` reinstalls PyTorch for CUDA 13.
- **Port 7860 already in use:** ComfyUI is already running, usually the background one from `make up`. `make logs` shows it, `make down` stops it.
- **Out of VRAM:** `make run ARGS=--lowvram`.
- **A node type is unknown to the server:** `make install W=<name>`, or `make update` when it is a ComfyUI core node. Restart ComfyUI after installing nodes.
