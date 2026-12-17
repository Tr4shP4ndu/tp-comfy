# ComfyUI Workspace

ComfyUI on a GPU machine, used from the browser of any computer, with everything it stores in one `data/` folder.

```
Makefile          the commands (make help)
comfyctl.py       what they do: one script, run by uv
essentials.yaml   node packs every machine gets
comfy/  .venv/    ComfyUI and its Python: code only, rebuilt by make setup (gitignored)
data/             everything ComfyUI stores (gitignored)
workflows/        ComfyUI's Workflows sidebar, versioned in the repo: stages 0-tutorials, 1-create, 2-edit, ...
tools/wf/         the workflow builder: specs in Python → workflows/ (make build), smoke runs (make try)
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
make setup     # ComfyUI + PyTorch matching the GPU + Manager + essentials, data/, sidebar link (safe to re-run)
make run       # ComfyUI on the network at :7860 in this terminal (Ctrl-C stops it), ARGS=--lowvram etc. go to ComfyUI
make up        # or in the background (tmux): make logs shows it, make down stops it
make check     # GPU, PyTorch, and what the running server has loaded
make update    # pull ComfyUI and the installed node packs
```

## Essentials

Every machine gets these from `make setup`, and `make update` keeps them current. Add a pack to `essentials.yaml` to give it to every machine; a pack only one workflow needs goes in that workflow's `deps.yaml`.

| Pack | Why |
|---|---|
| ComfyUI-Manager | Ships with ComfyUI and `make run` enables it (Manager button in the top bar). Set to `personal_cloud` so it can install from the browser while ComfyUI listens on the network; installs land in `data/custom_nodes` |
| [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | Utilities most shared workflows use: Set/Get, resize and mask helpers, model patches |
| [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Load/combine video with frame control; most video workflows expect it |
| [Cable Management](https://github.com/vtokic/comfyui-cable-management) | Frontend only: daisy-chained links, PCB routing, ribbon cables. Early release; workflows still load without it |

Cable Management needs, in ComfyUI's Settings: **Comfy > Nodes 2.0 > Modern Node Design** on, **Lite Graph > Graph > Cable Management** on, and **Link Render Mode** "PCB" for the routing.

Packs installed from the Manager UI aren't tracked here; move the ones worth keeping into `essentials.yaml` or a workflow's `deps.yaml`.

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
pip:                # extra Python packages a pack needs but doesn't list (optional extras)
  - OpenEXR
models:             # <data/models folder>: [{url, name}]
  loras:
    - url: https://huggingface.co/.../file.safetensors
      name: file.safetensors
inputs:             # sample files from this folder (assets/, not in git) copied into data/input when present
  - placeholder.wav
```

A workflow can sit one stage folder deep (`1-create/zimage`); `W=1-create` means every workflow in that stage.

**Sample inputs aren't in the repo.** The images and clips a workflow opens with live in its `assets/` folder, which git ignores (they stay on the machines that have them). On a fresh clone `make install` skips them and the workflow opens with an empty loader: upload your own image or clip there.

```bash
make install W=<name>   # clone its nodes, install their requirements, download missing models
make check W=<name>     # are they on disk, and does the running server resolve every node and model in its .json files
```

### Building workflows

The workflows in the numbered stages are written as Python in `tools/wf/specs/` (one file per stage) with the helpers in `tools/wf/wf.py`: notes, numbered groups, green controls, named Set/Get links, the shared upscaler. The builder takes node definitions from the running server, so widget order always matches the installed ComfyUI.

```bash
make build                                   # regenerate every workflow + check links, named links, overlaps
make try W=1-create/zimage SET='UPSCALE=true; LOOK=Neon Noir; SEED=7'   # run it on the server, save images to ~/Downloads/comfy-try
```

Changing a generated workflow in ComfyUI: **Workflow → Save As** under a new name (e.g. into `workflows/my/`), since `make build` rewrites the originals.

| Workflow | What | Models |
|---|---|---|
| `0-tutorials` | **Eight lessons**: first image, how diffusion works, keeping it tidy, controls and switches, image to image, masks, batches and frames, reading a template | (Z-Image) |
| `1-create/zimage` | **Image Generation (Z-Image-Turbo)**: cinematic images in seconds, LOOK presets, Fast/Best upscale | ~21 GB |
| `1-create/krea2` | **Photo (Krea 2 Turbo)**: realistic people, streets and products, natural light | ~28 GB |
| `1-create/flux3` | **Photo (FLUX 3 Klein)**: the most detailed photos (won the realism bake-off), ~5 s | ~25 GB |
| `1-create/ming` | **Design Image (Ming-Image 0.2)**: posters, UI, infographics, exact text | ~35 GB |
| `2-edit/edit` | **Edit (Qwen Image 2.1)**: change an image with a sentence; reference images; paint to limit the change | ~27 GB |
| `2-edit/angles` | **Angles (Qwen Edit 2511)**: the subject from any camera angle, or a front/side/back turnaround | ~31 GB |
| `3-passes/passes` | **Passes**: depth, normals, lines, pose, SAM 3.1 masks (+ Marigold normals/albedo), PNG + 32-bit EXR | ~28 GB |
| `3-passes/use-the-passes` | **Use the passes**: re-imagine a shot guided by depth / lines / pose; depth fog by compositing | ~16 GB |
| `3-passes/depth-pro` | **Depth Pro 2**: metric depth in metres (Z EXR), position pass, sky mask and a PLY point cloud, for a still or a clip | ~4.7 GB |
| `3-passes/layers` | **Layers (Qwen-Image-Layered)**: split an image into RGBA layers, background filled in behind | ~30 GB |
| `4-video/image-to-video` | **Image to video**: MiniMax H3 (start + optional last frame, best motion, ~95 s for 5 s) and LTX-2.5 (two-pass, ~45 s for 5 s), both with sound | ~45 / ~40 GB |
| `5-sheets/character-sheet` | **Character sheet (Qwen Edit 2511)**: turnaround, close-up and expressions from one picture, labelled | ~31 GB |
| `5-sheets/environment-sheet` | **Environment sheet**: establishing, reverse, sides, top-down and three moods of one place | ~31 GB |
| `6-mattes/draw-and-track` | **Draw and track (SAM 3.1 + BiRefNet)**: matte a subject through a clip by word or painted first frame, hair-accurate edges, 16-bit PNG and half-float EXR matte sequences | ~2.6 GB |
| `6-mattes/bgreplace` | Matte a talking head without a green screen, then comp it over a new background | ~41 GB |
| `7-finish/upscale-video` | **Upscale video (SeedVR2 3B)**: 2× with real detail, whole clip or chunked, keeps sound | ~4.5 GB |
| `7-finish/hdr-aces` | **HDR and ACES EXR**: SDR → HLG HDR → linear ACEScg 32-bit EXR (image or every frame) + 10-bit HDR video | core nodes |
| `7-finish/hdr-video-ltx` | **HDR video (LTX-2.5 SDR → HDR)**: re-renders a clip in HDR, recovering clipped highlights; ACEScg EXR + 10-bit HLG | ~25 GB |
| `8-face-body/face-track` | **Face track (MediaPipe)**: 478-point face mesh on every frame; face, skin and eyes+lips mask sequences | 5 MB |
| `8-face-body/replace` | **Replace or animate a character (SCAIL-2)**: put a character from a picture into a clip, or make the picture perform the clip's motion | ~27 GB |
| `8-face-body/wounds` | **Wounds and bruises on video (Bernini-R)**: a prompted edit through the clip, kept inside the tracked face | ~36 GB |
| `8-face-body/body-capture` | **Body and face capture (SAM 3D Body)**: animated GLB body with 72 face shapes, BVH mocap, check renders | ~5.5 GB |
| `8-face-body/lipsync` | **LipSync (LTX Dub-It)**: an actor says a new line (or lip-syncs a recording), voice cloned from the clip; optional face crop pasted back into the full frame | ~40 GB (shared with 4-video) |
| `9-shots/shot-image` | **Shot from sheets, image (Qwen Image 2.1)**: a character sheet + a place picture become one new still | ~27 GB |
| `9-shots/shot-video` | **Shot from sheets, video (MiniMax H3)**: the same two references become a 5-second shot with sound | ~52 GB |
| `9-shots/shot-video-ltx` | **Shot from sheets, video (LTX-2.5 Ingredients)**: the same sheets through LTX's reference-sheet IC-LoRA | ~40 GB |

**Named links instead of long wires:** the image workflows use KJNodes' **Set / Get** nodes. A control feeds a `Set_NAME` node; anywhere else, a `Get_NAME` node with the same name receives it, so no wire crosses between groups. Right-click a Get → **Go to setter** to jump to its source, or a Set → **Show connections** / **Getters**. They are frontend-only: ComfyUI turns them back into normal links when it runs.

### LondonWW (a lookdev pipeline, outside the tutorial stages)

`workflows/LondonWW/` turns a 4-second plate of London (street or drone) into the same shot in WW2 / Blitz damage, keeping the plate's camera move. The move needs no tracker: the plate's **Depth Pro 2** depth video carries it, and LTX's **Union Control IC-LoRA** follows it. There are three small steps, one model family each (step 3 comes in three versions), so run them in order and only one sits on the GPU at a time:

| Workflow | What | Models |
|---|---|---|
| `LondonWW/1-prep-plate` | **Prep the plate (Depth Pro 2)**: 4 s at 24 fps (resampled, read at 1080p), 1920 × 1080, its depth video, and the first and last frame for step 2 | ~4.7 GB |
| `LondonWW/2-ww2-look` | **WW2 look frames (Qwen Image 2.1 Edit)**: the first frame as wartime London, several variations, layout kept; optionally a last frame too | ~27 GB (shared with 2-edit) |
| `LondonWW/3-plate-to-video` | **Plate to video (LTX-2.5 + Union Control)**: the picked look + depth video → 4 s at 1920 × 1080 that moves like the plate, with sound (default: start look only, the steadiest). FOLLOW THE PLATE off goes from a first to a last frame instead | ~40 GB (shared with 4-video) |
| `LondonWW/3b-plate-to-video-h3` | **Plate to video (MiniMax H3 + Fun ControlNet)**: the alternative to step 3. Follows the depth video, or with FOLLOW THE PLATE off takes any still (a screenshot) and moves as the prompt says. ~1280 × 720, with sound | ~45 GB (shared with 4-video) |
| `LondonWW/3c-plate-to-video-matched-end` | **Plate to video, matching end frame (LTX-2.5)**: step 3 run twice: the start look following the plate, then its own last frame (sharpened) as the end frame for a second run, so the last second is held without the mid-shot fade a separately made end look causes. ~5–6 min | ~40 GB (same models as step 3) |

The specs are in `tools/wf/specs/londonww.py`. Footage taken from YouTube is for internal lookdev only: don't commit it.

**LondonWW2** (work in progress, built one step at a time next to LondonWW, which stays as is; spec `tools/wf/specs/londonww2.py`):

| Workflow | What it does | Download |
|---|---|---|
| `LondonWW2/1-frames` | **Frames (Qwen Image 2.1 + Depth Pro 2)**: one hub for the start picture. SOURCE = generate from text / my image / a frame of my video; CHANGE IT = as is / WW2 look (same layout) / my edit, with variations. From a video it also saves first, middle and last frames, the plate, its depth video and optionally a matching last frame. Switches run only what you pick | ~32 GB (shared with 2-edit and depth-pro) |

**Licenses:** Z-Image-Turbo and SeedVR2 are Apache 2.0, Ming-Image is MIT, RealESRGAN is BSD-3. BiRefNet is MIT, SAM 3.1 and SAM 3D Body are under the SAM License, MoGe is MIT, Qwen-Image-Layered is Apache 2.0. Depth Pro 2's weights are under Apple's ML research licence (research use). SCAIL-2, Wan and Bernini-R are Apache 2.0. MiniMax H3 has its own model license; Qwen Image 2.1 is Apache 2.0; FLUX 3 Klein has the Black Forest Labs FLUX.3 [klein] license. LTX-2.3/2.5 and their LoRAs are under the LTX-2.x Community License (commercial use allowed for entities under $10M annual revenue). Check before client work.

## Troubleshooting

- **`make check` says PyTorch can't use the GPU:** after an NVIDIA driver or kernel update on Linux, reboot (`nvidia-smi` must work). If it still fails, `TORCH=cu130 make setup` reinstalls PyTorch for CUDA 13.
- **Port 7860 already in use:** ComfyUI is already running, usually the background one from `make up`. `make logs` shows it, `make down` stops it.
- **Out of VRAM:** `make run ARGS=--lowvram`.
- **A node type is unknown to the server:** `make install W=<name>`, or `make update` when it is a ComfyUI core node. Restart ComfyUI after installing nodes.
