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
uv run --script tools/wf/build.py cinematic  # only specs/cinematic.py
```

The builder asks your ComfyUI for its node definitions (`/object_info`), writes the UI file (`workflows/…/*.json`) and an API copy (`tools/wf/.cache/api/`), adds the **Nodes in this step** notes (`tools/wf/guide.py` + `glossary.py`), and checks the rules in `docs/DESIGN.md`. Run one on the GPU box without opening the browser:

```bash
SET="SEED=7; MODEL=Krea 2 Turbo" uv run --script tools/wf/try.py 1-create/cinematic
```

## 2. Where each workflow starts

Almost every workflow starts from **ComfyUI's official template** for its model (Workflow → Browse Templates), unpacked into the house layout. Each one's **How this was built** note names the template and lists what changed: usually the bf16 model instead of fp8/int8, the template's subgraph opened into numbered steps, its settings turned into control-panel switches, and the shared upscale and finish added. Lesson **08 Reading an official template** shows how to read one.

When two models could do a job, we ran both on the RTX 3090 with the same input and kept the better one; the result is in the note (e.g. *Upscale video*: SeedVR2 7B vs 3B vs RelayVSR; *Edit*: Qwen Image 2.1 vs Qwen Edit 2511).

## 3. How the sample film was made

***The Cartographer*** (most examples from 6-mattes to 9-shots) was made entirely with these workflows, on the RTX 3090, on 2026-12-21. To make your own film the same way, follow the same chain with your own character and places.

| # | Workflow | Settings | Result → used by |
|---|---|---|---|
| 1 | FLUX 3 Klein (now 1-create/cinematic) | My prompt (A), 3:4, 1.04 MP, UPSCALE off, FINISH Off, seed 7 | Ada on grey → `sheet_ada` |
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

`angles_knight`, `angles_scout` and `edit_bone_beast` (2-edit, 2026-12-31) are FLUX 3 Klein from 1-create/cinematic with every dropdown on None, FINISH, DEFOCUS and CINEMA CROP Off, PROMPT HELPER off, seeds 7, 7 and 42:

- **The knight** (3:4): *A wandering knight of a ruined order in blackened, battle-scarred plate armour, a long torn crimson cloak over one shoulder, a grey wolf-fur collar, a tall visored helm with a narrow glowing slit, and a huge sword resting point down in both hands. Low teal haze behind the figure, dark smooth backdrop with nothing else in it, soft cold key light from the front so every detail reads, one warm amber rim light. Full body from head to boots, standing straight, facing the camera, eye level, 50mm lens, Kodak Vision3 500T, fine film grain.*
- **The scout** (3:4): *A nomad scout of the frozen wastes, a woman with silver-white braided hair and black war paint across her eyes, layered dark leather and bone armour, a heavy white fur mantle, a curved horn at her belt, a long spear in her right hand. Low teal haze behind the figure, dark smooth backdrop with nothing else in it, soft cold key light from the front so every detail reads, one warm amber rim light. Full body from head to boots, standing straight, facing the camera, eye level, 50mm lens, Kodak Vision3 500T, fine film grain.*
- **The bone beast** (16:9): *Medium wide shot of a knight in blackened battle-scarred plate armour, a tall pointed visored helm with a narrow glowing slit, a grey wolf-fur collar and a long torn crimson cloak, down on one knee on the left, both hands on the hilt of a huge sword planted point down in the moss in front of him, head raised towards the colossal skeleton of a horned dragon, bare bones, long jaws and huge curved ribs, looming out of the mist on the right. Misty pine forest at blue hour, mossy ground, one warm amber fire glow from the right catches the armour, the wet moss and the edges of the bones. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, low fog, cold teal shadows, Kodak Vision3 500T, fine film grain.*

The 3-passes samples (2026-12-31) are made the same way (16:9, 2 MP), one scene per workflow, each picked for what its passes need:

- **The scout and the skull** (`passes_scout`, seed 42): *Wide full-body shot of a nomad scout of the frozen wastes, a woman with silver-white braided hair and black war paint across her eyes, layered dark leather and bone armour, a heavy white fur mantle, standing in a wide fighting stance in the centre of the frame, her whole body visible from head to boots, face turned towards the camera, both bare hands gripping a long spear held across her body, breath steaming. Behind her the colossal half-buried skull of a horned dragon with long teeth, curved ribs rising from the snow into the mist, two burning torches planted in the ground. Blue hour, falling snow, cold teal light, warm amber torchlight on her side and on the bones. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.*
- **The bridge** (`depthpro_bridge`, seed 42): *Epic extreme wide shot. In the near foreground on the left, seen from behind, a knight in blackened plate armour with a long torn crimson cloak and a huge sword on his back stands at the edge of a broken stone bridge. The bridge runs straight away from the camera across a vast misty gorge, lined with broken statues that get smaller with distance, passing under the arched ribcage of a gigantic dragon skeleton lying across the gorge in the middle distance. Far beyond, a black gothic citadel on a needle of rock with tiny amber windows, snowy mountains fading into haze, a pale moon. Blue hour, cold teal shadows, one warm amber beacon fire. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.*
- **The dragon** (`layers_dragon`, seed 42): *Low angle wide shot, three clearly separate planes. In the foreground on the left a knight in blackened battle-scarred plate armour, a tall pointed visored helm, a grey wolf-fur collar and a long torn crimson cloak stands with a huge sword lowered in one hand, whole figure visible from the side. In the middle distance on the right a colossal ancient dragon, five times taller than the knight, ash-black scales, scarred ragged wings half open, long neck lowered, jaws glowing with ember light, clearly separated from the knight by empty misty air. Far behind them a ruined black citadel on a crag against a clear dusk sky with a pale moon. Bare snowy ground, clean readable silhouettes, realistic creature design, photoreal. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.*
- **The throne hall** (`guided_throne`, seed 7): *Symmetrical wide shot of a colossal gothic throne hall built from the bones of a dragon: giant curved ribs form the vaulted ceiling, two rows of black stone columns with burning iron braziers lead down a long polished floor to a wide staircase, and at the top an empty iron throne beneath the enormous horned dragon skull. Tall narrow windows on both sides with cold blue moonlight falling in shafts through the smoke, crimson banners hanging between the columns, a knight in black armour standing small on the steps for scale. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.*
- **The rider** (seed 7): *Cinematic wide tracking shot, a knight in blackened plate armour with a grey wolf-fur collar and a long torn crimson cloak rides a black armoured warhorse at a walk towards the camera along a muddy forest path, holding a burning torch high. Tall dark pine trunks stand close on both sides in the foreground and recede into low fog, giant curved dragon ribs arch over the path behind him. Blue hour, cold teal shadows, warm amber torchlight on the wet armour. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.* Then **4-video/image-to-video** (MiniMax H3), SIZE 0.9, CAMERA Slow push-in, helper Local → `depthpro_rider`: *the knight rides towards the camera at a steady walk, the horse's head nodding and hooves splashing in the mud, the crimson cloak swinging, torch flames and sparks blowing back, low fog drifting between the trunks*

The 4-video samples (2026-12-31): `video_throne` is `guided_throne`; `video_throne_drowned` is what **3-passes/use-the-passes** makes of it with its default prompt (GUIDE Depth, seed 7). The same framing in both, so MiniMax H3 can flood the hall from the one to the other.

The 5-sheets samples (2026-12-31), made the same way (characters 3:4, places 16:9):

- **The Bone Oracle** (`sheet_oracle`, seed 42): *The bone oracle, an ancient order's seer, a woman in her forties with deep brown skin, shaved head, gold leaf lines painted down her face and glowing amber eyes, a tall crown of curved dragon ribs behind her head, long layered black and crimson robes with bone plates sewn into them, dozens of small bone charms on chains, dark fingertips, empty hands relaxed at her sides. Low teal haze behind the figure, dark smooth backdrop with nothing else in it, soft cold key light from the front so every detail reads, one warm amber rim light. Full body from head to boots, standing straight, facing the camera, eye level, 50mm lens, Kodak Vision3 500T, fine film grain.*
- **The Dragon Hunter** (`sheet_hunter`, seed 7): *A dragon hunter of the frozen wastes, a woman in her thirties with long silver-white braided hair, black war paint across her eyes and pale grey eyes, a necklace of dragon teeth, layered dark leather and carved bone armour, one shoulder guard made from a dragon's jaw, a heavy white fur mantle, bone-handled axes at her belt, empty hands relaxed at her sides. Low teal haze behind the figure, dark smooth backdrop with nothing else in it, soft cold key light from the front so every detail reads, one warm amber rim light. Full body from head to boots, standing straight, facing the camera, eye level, 50mm lens, Kodak Vision3 500T, fine film grain.*
- **The Dragon Forge** (`sheet_dragon_forge`, seed 7): *Wide establishing shot, empty of people, of a colossal forge built inside the ribcage of a dead dragon: giant curved ribs form the vaulted roof, rivers of molten metal run in stone channels across the floor, black anvils, hanging chains, racks of giant swords along both walls, a huge furnace shaped like a dragon's open jaws glowing at the far end, embers drifting, cold blue moonlight falling through gaps between the ribs. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.*
- **Dragon's Rest** (`sheet_dragon_harbour`, seed 7): *Wide establishing shot, empty of people, of a fortress town built into the skeleton of a gigantic dragon on a frozen fjord: black timber houses with glowing amber windows hang between the enormous ribs, rope bridges and stairs link them, longships with torn crimson sails lie in the ice below, the horned skull forms the gate, snowy cliffs on both sides, green aurora in the blue hour sky, low fog on the ice. Cinematic film still, anamorphic 40mm lens, deep staging, volumetric haze, Kodak Vision3 500T, fine film grain.*

The second mouse of 1-create/product (2027-01-01; the first, `product_mouse`, comes from ComfyUI's workflow templates):

- **`product_mouse_2`**: 1-create/cinematic, MODEL *MiniMax H3 (large)*, seed 4, 1:1, 1 megapixel, all dropdowns None, FINISH, DEFOCUS, CINEMA CROP and PROMPT HELPER off: *Moody low-key macro product photograph of a wireless ergonomic gaming mouse with a crystal-clear glossy acrylic shell, never frosted, thick polished edges that catch thin bright lines of light. Seen from above, balanced on its rear end, front end at the top, leaning slightly to the left, filling the height of the square frame. The only light is azure blue from the right and the left and a little warm orange from the front left, so the clear plastic looks electric blue and cyan at its edges and the rest sinks into black. The front half has two long clear button plates, with layered plastic ribs, thin frames and small mechanical parts visible inside, dark red and orange tones inside the left one, a small copper switch near its lower end. Between the plates runs a narrow black mirror-polished strip with a ridged black metal scroll wheel and below it a small glossy black pill-shaped button, a warm amber gleam at the top of the strip and a cyan gleam at its lower end. A curved seam crosses the middle. The rear half is a smooth rounded clear dome, and right under it lies a black circuit board full of fine engraved traces, tiny round screws with metal rings and small components, all sharp but dimly lit in blue, a small orange lit metal part near the bottom. On the left side two slim black side buttons with a row of fine ridges beside them, and a concave clear thumb rest with a soft streak of bright blue light. Pitch-black background, one soft blurred blue reflection on the floor below. Deep blacks, rich glassy refractions, fine detail, 100mm macro, no logo, no text, no cable.*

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
