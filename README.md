# ComfyUI Workspace

ComfyUI on a GPU machine, used from the browser of any computer, with everything it stores in one `data/` folder.

```
Makefile          the commands (make help)
comfyctl.py       what they do: one script, run by uv
essentials.yaml   node packs every machine gets
comfy/  .venv/    ComfyUI and its Python: code only, rebuilt by make setup (gitignored)
data/             everything ComfyUI stores (gitignored)
workflows/        ComfyUI's Workflows sidebar, versioned in the repo: stages 0-tutorials, 1-create, 2-edit, ... 10-game, 11-3d
tools/wf/         the workflow builder: specs in Python → workflows/ (make build), smoke runs (make try)
.env              this machine's settings (gitignored, see .env.example)
_delete/          parked: the old node/model lists and Image Generation workflow
```

## data/

ComfyUI runs with `--base-directory data`, so there are no symlinks to keep in sync:

```
data/
├── models/         checkpoints, loras, vae, text_encoders, ... (one folder per model family inside, see below)
├── custom_nodes/   installed node packs
├── input/  output/
├── user/default/   ComfyUI settings; workflows/ -> ../../../workflows (the one symlink)
├── cache/          Hugging Face / torch.hub downloads made by nodes
└── temp/
```

**Model files are kept by family**: `diffusion_models/flux/`, `text_encoders/qwen-image/`, `loras/ltx/`, `vae/wan/` and so on, one bf16 (or fp16) copy per model. ComfyUI's loaders list them as `flux/flux3-image-klein-bf16.safetensors`. The rules are in `tools/wf/families.py`; the builder writes those paths into every workflow and `deps.yaml`.

```bash
make organize            # show which loose files would move into family folders, and which files no workflow uses
make organize APPLY=1    # move them; unused files go to data/_unused/ (same layout), to delete once you've checked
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

A workflow sits in a stage folder, one or two levels deep (`1-create/film-still`, `1-create/models/krea-2`); `W=1-create` means every workflow in that stage, `W=1-create/models` every model workflow.

**Sample inputs aren't in the repo.** The images and clips a workflow opens with live in its `assets/` folder, which git ignores (they stay on the machines that have them). On a fresh clone `make install` skips them and the workflow opens with an empty loader: upload your own image or clip there.

```bash
make install W=<name>   # clone its nodes, install their requirements, download missing models
make check W=<name>     # are they on disk, and does the running server resolve every node and model in its .json files
```

### Building workflows

The workflows in the numbered stages are written as Python in `tools/wf/specs/` (one file per stage) with the helpers in `tools/wf/wf.py` (nodes, notes, groups, controls, named Set/Get links, checks) and the shared parts in `tools/wf/blocks.py` (FLUX 3, Anima and Qwen Image 2.1 loaders, the prompt helper, the SeedVR2 upscaler, the lens and film finish, the control panel). The builder takes node definitions from the running server, so widget order always matches the installed ComfyUI.

**House layout** (every generated workflow; `6-mattes/bgreplace` is hand-made and keeps its own layout):
- Read **left → right**: START HERE, the **CONTROL PANEL** (every green node you change, each with a note), then the steps **① ② ③** in the order they run, then the **Result**. What never needs changing (model loaders, long texts) sits in a grey row at the bottom.
- Nodes keep **ComfyUI's own name**, then what they do: `Load Diffusion Model - loads FLUX 3 Klein`, `Int - SEED: same number = same image`. Search for the first part to find the node.
- Options are **switches**: a dropdown or toggle in the control panel drives lazy *If/Else Switch* nodes, so the parts you didn't pick never run.
- **PROMPT HELPER** (Off / Local / Qwen) wherever there's something to write (images, edits, video, shots, guided passes, layers, replace, wounds, lipsync): Local runs FLUX 3 Klein's prompt upsampler (Qwen 3.5 9B) on the GPU, free; Qwen runs the general Qwen 3.5 9B (bf16) on the GPU with the same instructions, also free. No API nodes, so ComfyUI never asks for a comfy.org sign-in. The helper **sees** the picture it works from (the start frame, the image to edit, the sheets, the first frame of a clip) and each workflow has its own **HELPER INSTRUCTIONS** text (`tools/wf/prompts/`).
- **One sample film**: the examples from 2-edit to 9-shots are one invented film, *The Cartographer*: Ada Reyne, a map-maker crossing strange worlds; the Waystation, a sandstone hall at the foot of a colossal monolith; a lantern alley in a canyon city at night; a desert market street; the Warden who keeps the hall. Everything in it was made with these workflows (1-create/models → 5-sheets → 9-shots → 4-video). The sheets made in 5-sheets feed 9-shots, the shots feed 6-mattes, 7-finish and 8-face-body.
- **FINISH PANEL** (1-create and 7-finish/lens-film-finish): a FINISH preset (Clean digital, Anamorphic 35mm, Spherical 35mm, Vintage lens, 16mm documentary, Product studio, Anime glow) plus DEFOCUS (round or oval anamorphic bokeh from Depth Pro 2 depth, focused on the main subject or a point, at an F STOP), FLARES and a CINEMA CROP (2.39, 1.85, 2:1). Built on two community packs, **Realistic Bokeh** and the **ER VFX Nodepack** (both MIT, in `essentials.yaml`). The presets live in the **FINISH LIBRARY** text at the bottom: one JSON line per lens, glow, flare and grain setting.
- `make try SET='KEY=value'` takes a control's key (`PROMPT HELPER=Local`, `SEED=7`, `DENOISE=0.4`, `FINISH=Vintage lens`).

```bash
make build                                   # regenerate every workflow + check links, named links, overlaps, and that deps.yaml lists every model
make try W=1-create/film-still SET='PROMPT HELPER=Local; LENS=Spherical 35mm; SEED=7'   # run it on the server, save images to ~/Downloads/comfy-try
```

Every step has a **Nodes in this step** note (what each node does, what you'd change, its value here; written from `tools/wf/glossary.py`) and every workflow a **How this was built** note. The design rules are in [`docs/DESIGN.md`](docs/DESIGN.md), how the workflows and the sample film were made in [`docs/HOW-THEY-ARE-MADE.md`](docs/HOW-THEY-ARE-MADE.md), which image model to pick in [`docs/MODELS.md`](docs/MODELS.md).

Changing a generated workflow in ComfyUI: **Workflow → Save As** under a new name (e.g. into `workflows/my/`), since `make build` rewrites the originals.

| Workflow | What | Models |
|---|---|---|
| `0-tutorials` | **Ten lessons**, all with cinematic subjects and one look (models first, a note above each group, Set/Get between groups, preview then save): first image, controls (Shot and Lens dropdowns, a prompt from pieces), **image to image and the right model** (film frame → anime: img2img against edit models, FLUX 3, Anima, Qwen Image 2.1), masks (a clean plate, or **draw your own** on the picture), batches (coverage takes), **better prompts** with a helper (long against short), **lens and film finish**, **VFX elements** (a fire that sits in the shot: holdout, firelight, comp), **split a design into layers** (Ming-Image 0.2 Design-Layer: a poster into PNGs, a layer editor and a PSD), **train your own LoRA** (ZenTrainer on MOSS-Image Base: pictures, captions, and a with/without test) | ~32 GB (shared with 1-create), +31 GB for Qwen Image 2.1 in Lesson 3 (shared with 2-edit), +32 GB for Lesson 9, +10 GB for Lesson 10 |
| `1-create/film-still` | **Film still (FLUX 3 Klein)**: SHOT, LENS and LOOK (film stocks and grades), 21:9, Anamorphic 35mm finish with oval bokeh, halation, flares, grain, 2.39 crop; PROMPT HELPER (Off / Local / Qwen), SeedVR2 upscale | ~33 GB |
| `1-create/architecture` | **Architecture and environment (FLUX 3 Klein)**: exteriors, interiors, landscapes, matte paintings, aerials; LIGHT (blue hour, golden hour, overcast…) and LOOK (archviz, editorial, concept art) | ~33 GB (same files) |
| `1-create/product` | **Product (FLUX 3 Klein)**: packshot, hero, lifestyle, splash, macro; **MY PRODUCT** keeps your own product (FLUX 3 reference); **CUTOUT** saves a transparent PNG (Qwen Image 2.1) | ~60 GB |
| `1-create/anime` | **Anime and illustration (Anima v1)**: anime film, TV anime, background art, key visual, manga ink, 90s retro, watercolour; QUALITY Fast (turbo LoRA, 8 steps) or Best (30 steps); Anime glow finish. Non-commercial licence | ~25 GB |
| `1-create/moss-layout` | **Layout (MOSS-Image)**: draw boxes, say what goes in each (exact text too), and MOSS paints the picture around them. Apache 2.0 | ~30 GB (shared with `models/moss-image`) |
| `1-create/ming` | **Design Image (Ming-Image 0.2)**: posters, UI, infographics, exact text; same PROMPT HELPER | ~41 GB |
| `1-create/models/*` | **One workflow per model family, each on its newest open model at full quality**, with nine ready-made cinematic prompts written for that model (SAMPLE: three people, three animals, three places), the model's **own** prompt enhancer as the Local helper, SeedVR2 7B fp16 and the finish. Same SAMPLE theme and seed across them = a fair comparison | see each row |
| `1-create/models/flux-3-klein` | **FLUX 3 Image Klein** (bf16 distilled, the checkpoint BFL serves on its API), 16 steps at 2 MP, BFL's upsampler in bf16. ~1 min with the 4K upscale. Gated (FLUX licence) | ~60 GB |
| `1-create/models/qwen-image-2.1` | **Qwen Image 2.1** full model (bf16), 40 steps at its native 2048 px, Qwen's own prompt enhancer. ~5 min with the upscale. Non-commercial | ~65 GB |
| `1-create/models/moss-image` | **MOSS-Image SFT** (bf16, Apache 2.0), the model card's 50 steps, CFG 3, layer-22 skip guidance; exact text. ~4 min | ~48 GB |
| `1-create/models/minimax-h3-image` | **MiniMax H3 Image** (int8; bf16 is 40 GB), **native 16 MP**, 6 steps, MiniMax's official 27B prompt enhancer; no upscale needed. Community licence (under 1M USD revenue) | ~68 GB |
| `1-create/models/krea-2` | **Krea 2 Turbo** (bf16), 8 steps at 2 MP (up to 4), the most aesthetic. ~1 min. Krea community licence | ~53 GB |
| `1-create/models/ideogram-4.6` | **Ideogram 4.6 Dev** (bf16), 12 steps, the Magic Prompt LoRA as helper; the best typography. ~1 min. Gated, non-commercial | ~55 GB |
| `1-create/models/ltx-2.5-still` | **A still from LTX-2.5** (a video model): a one-second shot at 1920 × 1088 with its 2× latent upscaler, **FRAME** picks the frame, then 4K. ~1 min. Gated | ~50 GB |
| `2-edit/edit` | **Edit (Qwen Image 2.1)**: change an image with a sentence; reference images; paint to limit the change | ~27 GB |
| `2-edit/edit-ideogram` | **Edit (Ideogram 4.6 bf16)**: change an image with a sentence and up to two reference pictures (replace a person, a face or an outfit, a product in the hand, a character in this pose), text, a new canvas; Snapback or a SAM 3.1 area keeps the rest pixel-identical. Non-commercial | ~45 GB (Ideogram, shared with 1-create/models) |
| `2-edit/studio-light` | **Studio light (Krea 2, FLUX 3 Klein or FLUX.1 Krea dev)**: relight a picture (or one drawn from a prompt) with a key, fill and rim light placed in 3D (angle, height, power, kelvin, softbox, beauty dish, Fresnel, snoot, strip box), shadows traced through the depth, then a re-render that keeps the face. Five presets (Film Noir, Rembrandt, Golden Hour, Beauty, Flash) or the sliders. One workflow: MODE relight/create, MODEL Krea 2 Turbo / Raw (identity lock), FLUX 3 Klein (default) or FLUX.1 Krea dev. After Maciej Tajber's ComfyUI-StudioLight. Krea 2 identity LoRA and FLUX.1 [dev] are non-commercial | ~130 GB (all four models must be on disk; Krea 2 Turbo, Klein and the helpers shared with 1-create), +5 GB Marigold |
| `2-edit/add-fx` | **Add an effect (Qwen Image 2.1 Turbo)**: fire, smoke, explosions, sparks, dust, fog, rain, snow, steam, magic, lightning, drawn into a picture and lit by it; optional painted area | ~27 GB |
| `2-edit/angles` | **Angles (Qwen Edit 2511)**: the subject from any camera angle, or a front/side/back turnaround | ~31 GB |
| `3-passes/passes` | **Passes**: Depth Pro 2 depth (PNG + Z EXR in metres), MoGe 3 normals, lines, pose, SAM 3.1 masks, MARIGOLD switch (normals/albedo), all passes on one sheet | ~28 GB |
| `3-passes/use-the-passes` | **Use the passes (Qwen Image 2.1)**: redraw a shot keeping its depth, lines or pose (the guide as a reference image, no ControlNet); depth fog by compositing; prompt helper | ~40 GB |
| `3-passes/depth-pro` | **Depth Pro 2**: metric depth in metres (Z EXR), position pass, sky mask and a PLY point cloud, for a still or a clip | ~4.7 GB |
| `3-passes/layers` | **Layers (Qwen-Image-Layered)**: split an image into RGBA layers, background filled in behind; the helper describes the picture | ~30 GB |
| `4-video/image-to-video` | **Image to video**: MiniMax H3 (start + optional last frame, best motion, ~95 s for 5 s) and LTX-2.5 (two-pass, ~45 s for 5 s), both with sound; CAMERA moves, prompt helper that sees the start frame, FINISH PANEL | ~45 / ~40 GB |
| `4-video/ripple-edit` | **Ripple edit**: change one frame of a shot (Ideogram 4.6 + Snapback from a sentence, or your own edit) and MiniMax H3 with the H3 Ripple LoRA carries it through every frame, motion and timing kept: a new background behind green-screen hair, a hair colour, a coat; ~1 min for the frame + ~5 min for 8 s at 0.5 MP, before / after video | ~95 GB |
| `5-sheets/character-sheet` | **Character sheet (Qwen Edit 2511)**: turnaround, close-up and expressions from one picture, labelled | ~31 GB |
| `5-sheets/environment-sheet` | **Environment sheet**: establishing, reverse, sides, top-down and three moods of one place | ~31 GB |
| `6-mattes/elements` | **VFX elements**: stills with alpha (Qwen Image 2.1, transparent PNGs), moving elements on black with sound (FLUX 3 + LTX-2.5, mp4 + PNG sequence with a brightness alpha), and **Comp an element onto your shot** (screen or over, placed, scaled, with glow; no models) | ~75 GB / none |
| `6-mattes/draw-and-track` | **Draw and track (SAM 3.1 + BiRefNet)**: matte a subject through a clip by word or painted first frame, hair-accurate edges, 16-bit PNG and half-float EXR matte sequences | ~2.6 GB |
| `6-mattes/green-screen` | **Green screen (key + BiRefNet)**: key a green or blue screen with the hair intact, body holes filled and tracking marks removed; despilled cut-outs, 16-bit mattes and a comp over a new background. **Green screen (CorridorKey 2.0)**: the same outputs with Corridor Digital's keying model | ~1 GB + 5 GB |
| `6-mattes/bgreplace` | Matte a talking head without a green screen, then comp it over a new background | ~41 GB |
| `7-finish/lens-film-finish` | **Lens and film finish (image or video)**: the FINISH PANEL on your own picture or clip: Depth Pro 2 defocus (subject or point focus, round or anamorphic bokeh), lens effects, glow, flares, per-frame grain, cinema crop; sound kept | ~1.3 GB |
| `7-finish/upscale-video` | **Upscale video (SeedVR2 7B)**: 2× with real detail, whole clip or chunked, keeps sound | ~17 GB |
| `7-finish/restore-image` | **Restore an image (SeedVR2 7B)**: SIZE 1 cleans AI grit, halos and mushy skin without changing the picture; 2–4 adds real detail; before / after slider. ~7 s an image | ~17 GB (same files) |
| `7-finish/restore-image` (2nd file) | **Restore an image (Kandinsky ImageSR 2.0)**: 1× to 4× in one step with a **CREATIVITY** dial (0 careful, 8 inventive); COMPARE runs SeedVR2 beside it with a slider. Crisper than SeedVR2, but keeps the grit SeedVR2 cleans. ~9 s at 2× | ~8 GB (+ SeedVR2 for COMPARE) |
| `7-finish/hdr-aces` | **HDR and ACES EXR**: SDR → HLG HDR → linear ACEScg 32-bit EXR (image or every frame) + 10-bit HDR video | core nodes |
| `7-finish/hdr-video-ltx` | **HDR video (LTX-2.5 SDR → HDR)**: re-renders a clip in HDR, recovering clipped highlights; ACEScg EXR + 10-bit HLG | ~25 GB |
| `8-face-body/face-track` | **Face track (MediaPipe)**: 478-point face mesh on every frame; face, skin and eyes+lips mask sequences | 5 MB |
| `8-face-body/replace` | **Replace or animate a character (SCAIL-2)**: put a character from a picture into a clip, or make the picture perform the clip's motion; the helper sees both | ~27 GB |
| `8-face-body/wounds` | **Wounds and bruises on video (Bernini-R)**: a prompted edit through the clip, kept inside the tracked face; the helper writes the literal instruction | ~36 GB |
| `8-face-body/body-capture` | **Body and face capture (SAM 3D Body)**: animated GLB body with 72 face shapes, BVH mocap, check renders; MoGe 3 for the lens | ~7 GB |
| `8-face-body/lipsync` | **LipSync (LTX Dub-It)**: an actor says a new line (or lip-syncs a recording), voice cloned from the clip; optional face crop pasted back into the full frame; the helper writes the scene and keeps your words exactly | ~47 GB (LTX shared with 4-video) |
| `8-face-body/perform` | **Perform a character (MiniMax H3 Face Motion)**: film yourself saying a line and a character from a picture performs it: your expressions, timing and voice, in a place you describe. The face becomes a 3D head (Google's **GNM**, through ComfyUI-MFM) and only that head guides the video model. ~3 min for 4.5 s | ~94 GB (MiniMax shared with 9-shots, helpers with 1-create) |
| `8-face-body/act-from-a-list` | **Act from a list (GNM head, MiniMax H3)**: no camera. Write the acting in a sentence, a grey 3D head (Google's **GNM**, through PixelEasel's face kit) performs it, and the person in one picture copies every turn, look, shout and wink, with sound. Silent acting, no spoken lines. Under 3 min for 5 s at the quick size | ~93 GB (all shared with perform, except 55 MB) |
| `9-shots/shot-image` | **Shot from sheets, image (Qwen Image 2.1)**: a character sheet + a place picture become one new still | ~27 GB |
| `9-shots/shot-video` | **Shot from sheets, video (MiniMax H3)**: the same two references become a 5-second shot with sound | ~52 GB |
| `9-shots/shot-video-ltx` | **Shot from sheets, video (LTX-2.5 Ingredients)**: the same sheets through LTX's reference-sheet IC-LoRA | ~40 GB |
| `10-game/sprite-animation` | **Sprite animation (MiniMax H3)**: a character picture (or a FLUX-drawn one) on magenta → an animated move → transparent sprite sheets, frames and a looping WebP, plus a team-colour version. Loop (idle, walk, run), once, or to a **key pose** made in 2-edit/edit (attacks), played out and back. PIXEL ART turns it into 32 or 64 px sprites (GridLock: hard edges, outline, one shared palette) with game files: indexed PNGs, a .gpl palette and an Aseprite sheet. FOLLOW ANIMATION makes the character move exactly like a 3D animation (a pose video from `tools/rig/render_rig.py`, e.g. free CC0 Quaternius moves). ~1 min a move. After Andrew McAlister's anj.me recipe | ~54 GB (MiniMax, shared with 9-shots), +20 GB FLUX 3 [klein] for drawing |
| `11-3d/image-to-3d` | **Image to 3D (Pixal3D, Direct3D-V3, UltraTex)**: one picture (or one FLUX 3 Klein draws from a prompt) → a textured, **watertight** 3D model: a GLB for games and Blender, an STL and a coloured OBJ (one colour per filament) for 3D printing, scaled to PRINT SIZE mm. Pixal3D builds the coarse shape for the picture's camera (MoGe 2), Direct3D-V3 1.1 refines it, Remesh + Clean Mesh make it one closed solid, UltraTex paints a 4K texture from 6 views. ~4–5 min. After bentay85's ComfyUI-3DPrintNodes workflow. UltraTex (FLUX.2 Klein base) is non-commercial | ~42 GB, +40 GB FLUX 3 [klein] and the helpers for Create (shared with 1-create) |
| `11-3d/material` | **Texture to material (Comfy Tatami)**: a flat picture of a surface (or one MiniMax H3 Image paints from words) → a **PBR material** for Blender, Unreal, Unity or Godot: basecolor, normal (OpenGL or DirectX), 16-bit height, roughness, ambient occlusion and a packed ORM, 2048 px and seamless, with a lit ball to check it. No metal map. ~1 min, ~2 with *Create* | ~31 GB for the maps (Qwen Edit 2509 shared with 3-passes), + MiniMax H3 Image for *Create* (shared with 1-create), + the helpers |
| `11-3d/image-to-splat` | **Image to splat (MiniMax H3)**: one picture → a **Gaussian splat**, photographic from every side. File 1 films the subject from four heights in an empty grey space and trains the splat; file 2 (optional) redraws the orbits at 2 MP and trains again. Slow: the author measured 18–22 min per file on an RTX 5090; **not run on the 3090 yet**. Needs the CUDA compiler (`sudo pacman -S cuda`). After tazmannner's ComfyUI-H3-Splat. VGGT-1B is non-commercial. Splats in Blender (SkySplat, SAM3 Splat Segmentation): [docs/SPLATS.md](docs/SPLATS.md) | ~103 GB (91 GB of it MiniMax, shared with 1-create, 4-video and 9-shots), +5 GB VGGT |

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
| `LondonWW/2b-touch-up-look` | **Touch up the look (NKD VFX Tools)**: between steps 2 and 3. Flatten a wall or sign, paint on it head-on with Qwen Image 2.1 (posters, period signs, quoted words spelled right) and warp it back; relight the look from its MoGe 3 normals and depth (a low sun, fire glow) without moving anything | ~29 GB (shared with step 2 and 3-passes) |
| `LondonWW/4-lens-finish` | **Lens finish (NKD VFX Tools)**: after step 3. Depth of field from the plate's depth video (click the focus point) and a real lens (barrel distortion, colour fringing, vignette, or the plate's own lens traced from its straight lines), on every frame, sound kept; saved into the take's folder as `…_lens` | none (no model) |

Everything is filed by name: a **SHOT** name (same in every step) gives `output/londonww/SHOT/plate/` and `…/SHOT/looks/`, and each video run goes to `…/SHOT/LOOK/TAKE/` (LOOK NAME and TAKE are typed in step 3's result). Step 2 also saves a labelled **contact sheet** of the original and every variation; steps 3, 3b and 3c save a **review sheet** (the plate and the shot at 5 moments, start → end), a plate | shot side-by-side video, the start look used and a notes file with the settings and prompt.

The specs are in `tools/wf/specs/londonww.py`. Footage taken from YouTube is for internal lookdev only: don't commit it.

**LondonWW2** (work in progress, built one step at a time next to LondonWW, which stays as is; spec `tools/wf/specs/londonww2.py`):

| Workflow | What it does | Download |
|---|---|---|
| `LondonWW2/1-frames` | **Frames (Qwen Image 2.1 + Depth Pro 2)**: one hub for the start picture. SOURCE = generate from text / my image / a frame of my video; CHANGE IT = as is / WW2 look (same layout) / my edit, with variations. From a video it also saves first, middle and last frames, the plate, its depth video and optionally a matching last frame. Switches run only what you pick | ~32 GB (shared with 2-edit and depth-pro) |

**Licenses:** Z-Image-Turbo (3-passes/use-the-passes) and SeedVR2 are Apache 2.0, Kandinsky ImageSR is MIT, Ming-Image is MIT, RealESRGAN is BSD-3. BiRefNet, Realistic Bokeh and the ER VFX Nodepack are MIT, SAM 3.1 and SAM 3D Body are under the SAM License, MoGe is MIT, Qwen-Image-Layered is Apache 2.0. CorridorKey 2.0 is free, also for paid work, but not to be sold or offered as a paid service (companies above $20M a year need plugin seats). Depth Pro 2's weights are under Apple's ML research licence (research use). SCAIL-2, Wan and Bernini-R are Apache 2.0. MiniMax H3 has its own model license; Qwen Image 2.1 is under the Qwen Research License (research and non-commercial use); Anima is under the CircleStone Labs Non-Commercial License; FLUX 3 Klein has the Black Forest Labs FLUX.3 [klein] license. LTX-2.3/2.5 and their LoRAs are under the LTX-2.x Community License (commercial use allowed for entities under $10M annual revenue). Check before client work.

## Troubleshooting

- **`make check` says PyTorch can't use the GPU:** after an NVIDIA driver or kernel update on Linux, reboot (`nvidia-smi` must work). If it still fails, `TORCH=cu130 make setup` reinstalls PyTorch for CUDA 13.
- **Port 7860 already in use:** ComfyUI is already running, usually the background one from `make up`. `make logs` shows it, `make down` stops it.
- **Out of VRAM:** `make run ARGS=--lowvram`.
- **A node type is unknown to the server:** `make install W=<name>`, or `make update` when it is a ComfyUI core node. Restart ComfyUI after installing nodes.
