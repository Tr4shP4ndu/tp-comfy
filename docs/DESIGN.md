# The house design: how every workflow is laid out

Every workflow in `workflows/` follows the same design, so once you can read one you can read them all. They are **generated** from Python specs (`tools/wf/specs/*.py`) by `tools/wf/build.py`, which also checks the rules below. You can still build one by hand in ComfyUI the same way, following the rules on this page.

> **The tutorials have their own look.** Lessons 01 and 02 are made by hand in ComfyUI, and `make build` leaves them alone; the other lessons are given the same look by `tools/wf/lesson_style.py`: **Load the models** first, one black note above each group, `TYPE-Name` Set/Get nodes (`MODEL-Flux3`, `CLIP-Positive`, `IMG-Out`), colours by what a node does, a large preview, and **Save Image** in its own group, off by default. The rest of this page is about `1-create` onwards.

## 1. Left to right, like a sentence

```
START HERE │ CONTROL PANEL │ ① step │ ② step │ ③ step │ … │ Result │ Next →
───────────┴───────────────┴─────────────────────────────────────────────────
             Models row (loaders) · long texts (libraries, helper instructions) · How this was built
```

- **START HERE** (amber note, far left): what the workflow does, the steps in one line, how long it takes, the licence.
- **CONTROL PANEL** (blue group): **everything you change**, and nothing else. Green nodes are yours to edit.
- **Numbered steps ① ② ③** (teal groups): the machinery, in the order it runs. Each step has a note across its top that says what it does and why, and a **Nodes in this step** note under it that explains every node in it.
- **Result** (green group): the preview and the save node, with the output folder in its title.
- **Next →** (note, far right): where to go from here.
- **Bottom row** (grey groups): model loaders (**Models**), long texts (**PROMPT LIBRARY**, **HELPER INSTRUCTIONS**, **FINISH LIBRARY**) and **How this was built**: things you rarely touch, out of the way.

## 2. Names that explain themselves

Every node is titled **`ComfyName - what it does here`**:

- `KSampler - draws the image in 16 steps`
- `VAE Loader - loads FLUX 3's VAE (pixels ↔ latent)`
- `Switch - UPSCALE on = upscaled, off = as made`

Control nodes carry a **KEY** in capitals (`SEED`, `UPSCALE_BY`, `PROMPT_HELPER`): the same word the notes use, so a note that says *set UPSCALE BY to 2* points at one node.

## 3. Wires stay inside their group

Values travel between groups through **Set / Get** pairs (KJNodes): `Set_IMAGE` in one step, `Get_IMAGE` in the next. No wire crosses a group border, so you can move, collapse or delete a step without a web of wires. The builder refuses a wire that crosses groups, a Get without its Set, and a name set twice.

## 4. Switches, not copies

Options are **switches** in the control panel (UPSCALE on/off, PROMPT HELPER Off/Local/Qwen, FINISH presets), wired to **lazy switch** nodes: a branch that's off doesn't run and costs nothing. One workflow with switches instead of five near-copies.

## 5. Colours

| What | Colour | Hex |
|---|---|---|
| Control panel | blue | `#3f789e` |
| Steps ① ② ③ | teal | `#2e6b6b` |
| Result | green | `#8A8` |
| Models and texts (bottom row) | grey | `#444` |
| Nodes you change | green node | `#335533` |
| Notes | amber | `#653` |

## 6. Notes everywhere

| Note | Where | Says |
|---|---|---|
| START HERE | far left | what, the steps, time, licence |
| Step note | top of each step | what this step does and why |
| Nodes in this step | under each step | every node: what it does, what you'd change, its value here (from `tools/wf/glossary.py`) |
| How this was built | bottom row | which official template it started from, what was changed, the tests behind the choices |
| Next → | far right | the workflows that take this result further |

## 7. Models

- **Latest open models, full precision**: bf16 (or fp16) when it fits in 24 GB, one copy per model. Exceptions (Qwen Edit 2511, Qwen Image Layered, SCAIL-2, MiniMax H3 at 40 GB) are noted in the workflow.
- **Family folders**: `diffusion_models/flux/…`, `text_encoders/qwen-image/…`, `loras/ltx/…`. ComfyUI lists them as `flux/file.safetensors`. The rules are in `tools/wf/families.py`; `make organize` moves loose files into place.
- Every model a workflow loads is listed in its folder's `deps.yaml` (the builder checks), so `make install` fetches exactly what's needed.
- Licences that limit commercial use are said in START HERE.

## 8. The look

Samples are **cinematic and invented**, not tied to a real place or culture: vast, strange worlds with a small figure for scale, one strong light, atmosphere; intimate candlelit portraits. The pickers **SHOT**, **LENS** and **LOOK**, and the **FINISH** panel (lens, glow, flare, grain, defocus, cinema crop), are the same in every workflow that makes pictures.

The sample film from 2-edit to 9-shots is ***The Cartographer***: Ada Reyne, a map-maker crossing strange worlds; the Waystation, a sandstone hall at the foot of a colossal monolith; a lantern alley in a canyon city; the Warden who keeps the hall. Every frame was made with these workflows (see `docs/HOW-THEY-ARE-MADE.md`).

## 9. What the builder checks

`uv run --script tools/wf/build.py` fails on:

- broken links, type mismatches, unconnected required inputs;
- a wire that crosses groups; a Get without a Set; a Set name used twice;
- overlapping nodes or groups;
- a model a workflow loads that its `deps.yaml` doesn't list.
