# How these workflows (and their samples) were made

Everything here can be rebuilt by you: the workflows from their specs, the sample film from the workflows themselves.

## 1. The workflows are written as code

Each workflow is a Python function in `tools/wf/specs/` that places nodes, groups and notes with a small API (`tools/wf/wf.py`) and shared blocks (`tools/wf/blocks.py`):

```python
g = Graph()
seed = g.node("PrimitiveInt", (0, 0), (300, 100), [("value", 42)], what="same number = same result", style=USER)
ks = g.node("KSampler", (400, 0), (380, 300), [("steps", 16), ("cfg", 1.0)], what="draws the image in 16 steps")
g.link(seed, 0, ks, "seed", "INT")
g.group("③ Make the image", [ks], G_FLOW)
```

`what=` becomes the node title (`KSampler - draws the image in 16 steps`). A shared block such as `upscale_step` (SeedVR2) or `finish_steps` (lens and film) is written once and used by every workflow that needs it, which is why they all look and behave the same.

Build them all, or one stage:

```bash
uv run --script tools/wf/build.py            # every workflow
uv run --script tools/wf/build.py models     # only specs/models.py
```

The builder asks your ComfyUI for its node definitions (`/object_info`), writes the UI file (`workflows/…/*.json`) and an API copy (`tools/wf/.cache/api/`), adds the **Nodes in this step** notes (`tools/wf/guide.py` + `glossary.py`), and checks the rules in `docs/DESIGN.md`. Run one on the GPU box without opening the browser:

```bash
SET="SEED=7; UPSCALE=false" uv run --script tools/wf/try.py "1-create/models/flux-3-klein/Cinematic (FLUX 3 Klein bf16)"
```

## 2. Where each workflow starts

Almost every workflow starts from **ComfyUI's official template** for its model (Workflow → Browse Templates), unpacked into the house layout. Each one's **How this was built** note names the template and lists what changed: usually the bf16 model instead of fp8/int8, the template's subgraph opened into numbered steps, its settings turned into control-panel switches, and the shared upscale and finish added. Lesson **08 Reading an official template** shows how to read one.

When two models could do a job, we ran both on the RTX 3090 with the same input and kept the better one; the result is in the note (e.g. *Upscale video*: SeedVR2 7B vs 3B vs RelayVSR; *Edit*: Qwen Image 2.1 vs Qwen Edit 2511).

## 3. How the sample film was made

***The Cartographer*** (the examples from 2-edit to 9-shots) was made entirely with these workflows, on the RTX 3090, on 2026-12-21. To make your own film the same way, follow the same chain with your own character and places.

| # | Workflow | Settings | Result → used by |
|---|---|---|---|
| 1 | 1-create/models/flux-3-klein | My prompt (A), 3:4, 1.04 MP, UPSCALE off, FINISH Off, seed 7 | Ada on grey → `sheet_ada`, `angles_ada` |
| 2 | same | My prompt (B), 2:3 | the Warden → `replace_warden` |
| 3 | same | My prompt (C), 16:9 | the Waystation hall → `sheet_waystation`, `shots_waystation`, `depthpro_waystation` |
| 4 | same | My prompt (D), 16:9 | the empty lantern alley (a plate for step 7) |
| 5 | same | My prompts (E, F, G) | `edit_street` (SUV painted in), `edit_reference_rover`, `tutorial_teashop` |
| 6 | 5-sheets/character-sheet, environment-sheet | defaults | Ada's sheet → `shots_ada_sheet`; the hall's sheet |
| 7 | 9-shots/shot-image | sheet + hall or alley, helper Local, FINISH Off | Ada at the counter (`layers_waystation`), Ada facing camera, Ada in the alley (`video_alley`, `passes_alley`, `finish_image`) |
| 8 | 2-edit/edit | the alley still, *Change her pose: lantern raised high, looking up the alley*, seed 11 | `video_alley_last` (same frame, new pose) |
| 9 | 4-video/image-to-video (LTX-2.5) | alley still, default prompt | `finish_clip`, `depthpro_alley` |
| 10 | same | Ada facing camera, helper Off, her line in quotes | `face_ada`, `lipsync_ada` |
| 10b | 9-shots/shot-image → 4-video (LTX-2.5) | SHOT Close-up, then a 4 s locked-off clip; its first 81 frames | `wounds_ada` (a face big enough for the bruise to read) |
| 11 | same | another line, seed 11 | its sound → `lipsync_ada_voice.wav` |
| 12 | 9-shots/shot-video-ltx | defaults | Ada walking in → `matte_waystation` |

`tutorial_poster` (Lesson 9, 2026-12-27) is not a model's output: it's `layers_waystation` cropped to 4:5, with the title, tagline, emblem and frame drawn on top in code, so we know exactly which layers it has.

`tutorial_station` (Lesson 3, 2026-12-31) is a frame of the research station from Lessons 1 and 2 (FLUX 3 Klein, seed 0, 20 steps, CFG 2).

`tutorial_lora_set` (Lesson 10, 2026-12-27) is a contact sheet of 12 of the 28 pictures Ada's LoRA was trained on, made with Qwen Image 2.1 from one close-up of her. `greenscreen_ada` (6-mattes/green-screen, 2026-12-27) is a still of her on a green screen from the same model, animated with **4-video/image-to-video** (MiniMax H3). `splat_ada` (11-3d/image-to-splat, 2026-12-27) is one of the 28 LoRA pictures, cropped to a portrait: *Full body shot of her in her ochre trench coat, olive green scarf and leather satchel, crossing a desert*. `perform_ada` (8-face-body/perform, 2026-12-27) is another of them, a close-up on the dunes. `material_sandstone` (11-3d/material, 2026-12-27) is the workflow's own *Create the texture first*: MATERIAL *Waystation floor (sandstone)*, seed 42, helper Off (MiniMax H3 Image, 2048 × 2048, seamless).

The prompts:

- **A · Ada**: *Full-body studio photograph of a cartographer in her late forties standing straight and facing the camera on a plain light grey seamless background, a sun-weathered face with fine lines, grey-streaked dark hair in a low braid over one shoulder, calm searching eyes. She wears a knee-length ochre waxed-canvas expedition coat over a cream linen shirt, a dark green wool scarf, a worn leather satchel across her body, a small brass compass on a cord around her neck, dark trousers and scuffed brown boots. Soft even studio light, the whole figure in frame from head to boots, sharp detail, true colour.*
- **B · the Warden**: *Full-body studio photograph of a young station warden in his twenties … a long dark indigo uniform coat with a high collar and two rows of brass buttons, a peaked cap with a small brass emblem, a heavy ring of brass keys at his belt …* (same framing words as A).
- **C · the Waystation**: *Wide establishing interior photograph of a vast enclosed hall carved from pale sandstone deep inside a colossal monolith, at night, a high vaulted stone ceiling with carved ribs overhead. A long curved stone counter on the left with glowing brass lamps and a small brass bell on it, a broad stone staircase climbing to a gallery at the back, a row of tall arched glass windows along the right wall with a sandstorm raging outside lit by cold blue lights … Empty of people. Eye-level wide shot on a 24mm lens, deep focus, warm amber lamplight inside against the cold blue storm beyond the glass, Kodak 500T film look, fine grain.* (The first try, without *enclosed* and *ceiling*, came out as an open courtyard.)
- **D · the alley**: *A narrow stepped alley in a city carved into a canyon wall at night in the rain, wet stone steps climbing away from the camera between tall weathered stone houses, paper lanterns strung overhead glowing warm amber, a doorway on the left glowing teal, puddles reflecting the lights, a cold white searchlight beam far off in the misty sky … Empty of people.*
- **E · the street**: *A sunlit market street of sandstone houses at the foot of a colossal stone monolith, travellers in long robes …, a camel with saddlebags tied to a post, and one modern silver SUV parked at the kerb on the right.* The SUV was then painted as the mask (alpha) so the Edit example has something that doesn't belong.

What we learned making it:

- **Empty plates first, people second.** Making the place empty (C, D), then putting the character in with **9-shots** from her sheet, keeps both consistent across every shot.
- **A last frame that matches**: make it with **2-edit/edit** from the first frame (*change her pose …*), not as a new image, or the framing jumps.
- **Dialogue**: with the helper Off, write the scene, then *says: "…"*; LTX-2.5 speaks the words and makes the room sound.
- **Too small in frame** = weak passes, mattes and face tracks: ask for *close to the camera, seen from the knees up*.
- **Face work needs a face**: on the medium shot the bruise from **8-face-body/wounds** was lost; on a close-up it reads. And MediaPipe's *short* detector misses faces in medium shots (it fitted the mesh on the wall beside Ada), so the face workflows use *full*.
- **A shot dropdown needs a subject, not only a camera word** (FLUX 3 Klein, 0-tutorials/02, 2026-12-31, same seed): *close-up shot* after a scene with *ice in the foreground, mountains behind* gave the same wide view every time. Moving the shot to the front hardly helped. What worked: the shot line first and naming what the camera sees, and a scene with only place, light and mood.
- **Opening with *Cinematic film still* can paint black bars** into a 16:9 frame (same tests; not the lens, seed, steps or CFG). Name the film stock at the end instead.
- **A plain fp8 cast is not a small file done right**: the same FLUX 3 Klein file cast to fp8 while loading gave a different face from the same seed.
- **Defocus smeared over the subject = depth the wrong way round** (2026-12-31): Depth Pro 2 gives near = bright, Realistic Bokeh reads bright as far unless *depth_invert* is on. It then blurs the background *over* the subject's edges. Fixed for every DEFOCUS (`BOKEH` in tools/wf/blocks.py), along with an F STOP that was always at the blur limit.
- **Restyling a picture is an edit, not image to image** (0-tutorials/03, same picture): at denoise 0.75 FLUX 3 and Anima both built another station; FLUX 3 with the picture as a reference and Qwen Image 2.1 kept every building.
- **A longer prompt is not a better one** (0-tutorials/06, FLUX 3 Klein, same seed): the official upsampler's 200 words gave a second lighthouse and a stone arm in mid-air. Under 90 words with one light and one lens (`prompts/director_helper.txt`) was better on all five ideas we tried. The upsampler is trained for its own long format and ignores a shorter brief: use the general Qwen 3.5 9B for that.
- **An element needs a place in the shot** (0-tutorials/08): size it to its source, hide its base behind something (a holdout), light the scene from it, and darken the plate under the flames before Screen, or they turn pink over a grey sky.
