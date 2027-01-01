# The house design: how every workflow is laid out

Every workflow in `workflows/` follows the same design, so once you can read one you can read them all. They are **generated** from Python specs (`tools/wf/specs/*.py`) by `tools/wf/build.py`, which also checks the rules below. You can still build one by hand in ComfyUI the same way, following the rules on this page.

The look comes from tutorials 01 and 02, which are made by hand in ComfyUI (`make build` leaves them alone, and `6-mattes/bgreplace` too). `tools/wf/lesson_style.py` gives it to everything else.

## 1. One row, left to right, like a sentence

```
            │ what these do │ what these do │ what these do │ what these do │ what these do │
START HERE  │ Load the      │ Control ·     │ step          │ step          │ Look at it    │ Save Image (off)
            │ models        │ one topic each│ + its preview │ + its preview │               │
```

- **START HERE** (black note, far left): what the workflow does, how to read it, the licence, and how it was built.
- **Load the models**: the files the steps read. Nothing to change.
- **Instructions and Libraries** (after the controls): what the prompt helper is told, and the words behind the dropdowns.
- **Control · …**: **everything you change**, one group per topic (Your picture, Prompt, Size and seed, Lens and film look).
- **The steps**, in the order they run. Every node sits **open on the canvas**: no subgraphs. The switches and maths are folded small, between the nodes that do the work. With a **MODEL** dropdown, each model is a step of its own, loaders included. **What a step made is previewed in it**: a picture as it is, a clip as a small looping copy. A preview is only added where it never makes a switched-off part run.
- **Look at it**: the result, large.
- **Save Image**: off until you want to keep a picture. Workflows that make clips, 3D or several files save by themselves, every Run.
- **One black note above each group** says what it does and why, then every node in it.

How it's made: a spec is still written with a control panel, numbered steps ① ② ③ and a models row at the bottom (`blocks.house_workflow`; LondonWW with coloured groups), and `new_look()` turns that into the row above when it is built. So the layout never has to be drawn by hand, and a change to the look reaches every workflow at once. Node heights are measured in ComfyUI (`tools/wf/heights.json`), so nothing overlaps. `1-create/cinematic` and `2-edit/edit` have a **MODEL** dropdown in place of one workflow per model.

## 2. Names that explain themselves

Every node is titled **`ComfyName - what it does here`**:

- `KSampler - draws the image in 16 steps`
- `VAE Loader - loads FLUX 3's VAE (pixels ↔ latent)`
- `Switch - UPSCALE on = upscaled, off = as made`

Control nodes carry a **KEY** in capitals (`SEED`, `UPSCALE_BY`, `PROMPT_HELPER`): the same word the notes use, so a note that says *set UPSCALE BY to 2* points at one node.

## 3. Short wires, everything else by name

Values travel between groups through **Set / Get** pairs (KJNodes), named after what they carry: `MODEL-Flux3`, `CLIP-Positive`, `IMG-Final`. No wire crosses a group border. **Inside a step too**: a plain wire only goes to the next node down or to about the same height in the next column; what goes further, or to several places, is a Set and its Gets (`near()` in `lesson_style.py`). So there are no long noodles to follow, and you can move, collapse or delete a step without a web of wires. The builder refuses a wire that crosses groups, a Get without its Set, and a name set twice.

## 4. Switches, not copies

Options are **switches** in the Control groups (UPSCALE on/off, PROMPT HELPER Off/Local/Qwen, FINISH presets), wired to **lazy switch** nodes: a branch that's off doesn't run and costs nothing. One workflow with switches instead of five near-copies.

## 5. Colours

| What | Colour |
|---|---|
| Groups | purple: models · grey: controls and texts · blue-grey: steps · gold: results |
| Loaders | purple |
| What you type or load | green |
| Numbers and on/off, samplers, VAE | teal |
| Dropdowns, notes | black |
| Pictures you look at | blue |
| Everything else that works | red |
| Set / Get | the colour of what they carry (model, text, picture…) |

## 6. Notes everywhere

| Note | Where | Says |
|---|---|---|
| START HERE | far left | what, how to read it, licence, which official template it started from and the tests behind the choices |
| What these do | above each group | what this group does and why, then every node: what it does, what you'd change, its value here (from `tools/wf/glossary.py`) |

## 7. Models

- **Latest open models, full precision**: bf16 (or fp16) when it fits in 24 GB, one copy per model. Exceptions (Qwen Edit 2511, Qwen Image Layered, SCAIL-2, MiniMax H3 at 40 GB) are noted in the workflow.
- **Family folders**: `diffusion_models/flux/…`, `text_encoders/qwen-image/…`, `loras/ltx/…`. ComfyUI lists them as `flux/file.safetensors`. The rules are in `tools/wf/families.py`; `make organize` moves loose files into place.
- Every model a workflow loads is listed in its folder's `deps.yaml` (the builder checks), so `make install` fetches exactly what's needed.
- Licences that limit commercial use are said in START HERE.

## 8. The look

Samples are **cinematic and invented**, not tied to a real place or culture: vast, strange worlds with a small figure for scale, one strong light, atmosphere; intimate candlelit portraits. The pickers **SHOT**, **LENS** and **LOOK**, and the **FINISH** panel (lens, glow, flare, grain, defocus, cinema crop), are the same in every workflow that makes pictures.

1-create to 5-sheets share one world: a knight in blackened armour, a scout of the frozen wastes, and the bones of dragons. The sample film from 6-mattes to 9-shots is ***The Cartographer***: Ada Reyne, a map-maker crossing strange worlds; the Waystation, a sandstone hall at the foot of a colossal monolith; a lantern alley in a canyon city; the Warden who keeps the hall. Every frame was made with these workflows (see `docs/HOW-THEY-ARE-MADE.md`).

## 9. What the builder checks

`uv run --script tools/wf/build.py` fails on:

- broken links, type mismatches, unconnected required inputs;
- a wire that crosses groups; a Get without a Set; a Set name used twice;
- overlapping nodes or groups;
- a model a workflow loads that its `deps.yaml` doesn't list.
