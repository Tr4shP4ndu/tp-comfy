"""1-create: text to image for professional work, all in the house layout (blocks.image_workflow).

- Film still (FLUX 3 Klein): SHOT, LENS and LOOK pickers, anamorphic defocus, flares, grain, 2.39 crop.
- Architecture & environment (FLUX 3 Klein): SUBJECT, LIGHT and LOOK pickers, verticals kept straight.
- Product (FLUX 3 Klein): your own product photo as a reference, SETUP and LIGHT pickers, transparent CUTOUT (Qwen Image 2.1).
- Anime & illustration (Anima Base v1): STYLE and SHOT pickers, QUALITY Fast (turbo LoRA) or Best.
- Design (Ming-Image 0.2): posters, layouts and exact text.
"""
from functools import partial

from blocks import (FLUX3_STEPS, G_FLOW, MATH1, anima_loaders, combo, flow_note, flux3_generate_step, flux3_loaders, image_workflow,
                    qwen21_loaders)
from wf import WORKFLOWS, hf

FLUX3_LICENSE = "FLUX.3 [klein] license (Black Forest Labs; check the model card before commercial use)"
FINISH_LICENSES = ("Depth Pro 2 (Apple sample-code and research licences), Realistic Bokeh and ER VFX Nodepack (MIT), "
                   "Apache 2.0 (SeedVR2)")

SHOTS = [
    ("Wide establishing", "Wide establishing shot: the subject small in a large environment, deep staging with foreground, midground and background."),
    ("Medium", "Medium shot from the waist up at eye level, the subject framed with breathing room."),
    ("Close-up", "Close-up on the face, the eyes in sharp focus, the background falling away."),
    ("Extreme close-up", "Extreme close-up: a single detail fills the frame."),
    ("Over the shoulder", "Over-the-shoulder shot, the dark out-of-focus shoulder of another person in the foreground."),
    ("Low angle", "Low-angle shot looking up at the subject: powerful, imposing."),
    ("High angle", "High-angle shot looking down on the subject: small, vulnerable."),
    ("Top-down", "Overhead shot looking straight down on the scene."),
    ("Aerial", "Aerial drone shot high above the scene."),
    ("Insert", "Insert shot of an object: tight, graphic, the hands that hold it."),
    ("None", ""),
]
LENSES = [
    ("Anamorphic 40mm", "Shot on a 40mm anamorphic lens: widescreen 2.39:1 frame, tall oval bokeh, gentle barrel distortion, horizontal streak flares from the lights."),
    ("Spherical 35mm", "Shot on a 35mm spherical cine prime at T2: natural perspective, round bokeh."),
    ("Portrait 85mm", "Shot on an 85mm lens at T1.5: compressed background, very shallow depth of field, creamy bokeh."),
    ("Wide 18mm", "Shot on an 18mm wide-angle lens: deep focus, dramatic perspective, strong leading lines."),
    ("Telephoto 200mm", "Shot on a 200mm telephoto lens: compressed perspective, the background stacked close behind the subject."),
    ("Vintage 1970s", "Shot on a vintage 1970s cine lens: soft contrast, warm veiling flare, swirling bokeh."),
    ("None", ""),
]
FILM_LOOKS = [
    ("Kodak 500T night", "Night exterior shot on Kodak Vision3 500T: tungsten practicals glowing warm against cool cyan shadows, wet reflective streets, haze catching the light, rich blacks."),
    ("Kodak 250D day", "Daylight shot on Kodak Vision3 250D: natural sun, soft contrast, true skin tones, gentle warm highlights."),
    ("Teal and orange", "Big-budget blockbuster grade: warm orange skin and practical lights against teal shadows, high dynamic range, volumetric light through haze."),
    ("Bleach bypass", "Bleach-bypass look: desaturated colours, silvery highlights, deep hard contrast, gritty texture."),
    ("Neon noir", "Neon noir: rain-soaked night, magenta and cyan neon signs mirrored in wet asphalt, volumetric fog, hard rim light, inky blacks."),
    ("Golden hour epic", "Golden hour: low sun backlighting, long shadows, glowing dust in the air, amber light against a soft blue sky, grand sense of scale."),
    ("Moody thriller", "Psychological thriller look: desaturated green-yellow palette, low-key light, cold fluorescent practicals, precise symmetrical composition."),
    ("Sci-fi epic", "Science-fiction epic: colossal brutalist architecture, tiny human figures for scale, hazy dusty air, sand and concrete tones with one warm accent light."),
    ("Dark fantasy", "Dark fantasy: moonlight and candlelight, drifting mist, ornate weathered textures, crimson and cold blue palette, god rays."),
    ("70s film", "1970s film look: warm faded colours, soft highlights, natural window light, a candid moment."),
    ("Black and white noir", "Black-and-white film noir: high-contrast monochrome, venetian-blind shadows, hard key light, smoky haze, deep blacks."),
    ("None", ""),
]

FILM_STILL = {
    "file": WORKFLOWS / "1-create/film-still/Film still (FLUX 3 Klein).json",
    "prefix": "film-still/still",
    "megapixels": 1.0,
    "multiple": 16,
    "aspect": "21:9 (Ultrawide)",
    "helper": "Local",
    "loaders": flux3_loaders,
    "generate": flux3_generate_step,
    "pickers": [("SHOT", SHOTS, 1), ("LENS", LENSES, 0), ("LOOK", FILM_LOOKS, 0)],
    "finish": dict(finish="Anamorphic 35mm", defocus=2, crop=1, focus=(0.5, 0.4), flare_at=(0.2, 0.4)),
    "prompt": "a detective in a soaked trench coat lights a cigarette under a flickering streetlamp in a narrow Lisbon alley, rain",
    "license": f"{FLUX3_LICENSE}; {FINISH_LICENSES}.",
    "start_note": f"""# Film still · FLUX 3 Klein

A frame from a film that was never shot: for pitch decks, mood boards, storyboards, look development and posters. **FLUX 3 Klein** draws it; then a real **lens and film finish** is added on top: depth-based **anamorphic defocus**, halation, glow, streak flares, grain and a **2.39:1 crop**.

## Read it left to right
1. **CONTROL PANEL** (blue): what to make, and how it's shot: **SHOT**, **LENS** and **LOOK** add film language to your prompt.
2. **FINISH PANEL** (blue): the lens and film look (FINISH, DEFOCUS, FLARES, CINEMA CROP).
3. **① Prompt** → **② Make the image** ({FLUX3_STEPS} steps) → **③ Upscale** (UPSCALE on).
4. **④ Defocus** and **⑤ Film look**: the finish, on the finished pixels.
5. **⑥ Result**: saved to `output/film-still/`; drag the compare to see the finish.

## A good routine
1. Write the moment in **PROMPT**, pick SHOT / LENS / LOOK, press **Run** (Ctrl+Enter).
2. Like the frame? Set **SEED** to **fixed**. Now change FINISH, DEFOCUS, FOCUS or FLARES: only the finish runs again (a second or two).
3. Final: switch **UPSCALE** on.""",
    "prompt_note": """Write the **moment**: who, doing what, where. With the **PROMPT HELPER** on, a line is enough; it writes the full shot.

Leave the camera to the pickers: **SHOT** (framing), **LENS**, **LOOK** (film stock and grade).

- Text in the frame: put it in quotes, a sign that reads **"HOTEL"**.
- FLUX 3 has no negative prompt: describe what you want instead.""",
    "picker_note": """Each picker adds a sentence of film language to your PROMPT:

- **SHOT**: the framing, from wide establishing to extreme close-up, angles, aerial, insert.
- **LENS**: anamorphic 40mm (the cinema look), spherical 35, portrait 85, wide 18, telephoto 200, vintage.
- **LOOK**: film stock and grade: 500T night, 250D day, teal and orange, bleach bypass, neon noir…

**None** leaves it out. Your own: add `LOOK · Name:: words` to **PROMPT LIBRARY** (bottom row) and type the Name into LOOK's empty option.""",
    "size_note": """**21:9 (Ultrawide)** by default: the nearest to a 2.39:1 cinema frame (CINEMA CROP trims the rest). **16:9** for TV and streaming, **9:16** for vertical.

**megapixels**: **1.0** is fast and sharp; for print, use **UPSCALE**.""",
    "built_note": f"""## How this was built

- **① ② ③**: as in ComfyUI's template **FLUX.3 [klein] distilled: Text to Image** (prompt upsampler, {FLUX3_STEPS} steps, er_sde, CFG 1) and its **SeedVR2** template, unpacked. Added: the pickers, Claude, the canvas shape.
- **④ Defocus**: *Depth Pro 2* (Apple) depth → *Realistic Bokeh* (marcsole96): physical lens blur, anamorphic oval and cat's-eye bokeh.
- **⑤ Film look**: the *ER VFX Nodepack* (esperandoelrender): Lens Effects, Glow, Lens Flare, Regrain; then KJNodes *Resize Image v2* in crop mode (centred) for CINEMA CROP.

**Try this** (SEED fixed): FINISH Anamorphic 35mm → Vintage lens → 16mm documentary; DEFOCUS round vs oval; F STOP 1.4 vs 5.6.""",
    "next_note": """## Next →

- **Change something in it**: **2-edit/edit**. Add fire or smoke into the shot: **2-edit/add-fx**.
- **Make it move**: **4-video/image-to-video**, then **7-finish/lens-film-finish** for the same look on the clip.
- **Elements to comp**: **6-mattes/elements**.

Results: `output/film-still/`.""",
}

# ============================================================================
# Architecture & environment
# ============================================================================

ARCH_SUBJECTS = [
    ("Exterior", "Architectural exterior photograph: two-point perspective with the vertical lines kept perfectly straight (tilt-shift lens), the whole building in frame, a few people for scale."),
    ("Interior", "Architectural interior photograph: wide angle from a corner at chest height, verticals straight, daylight from the windows balanced with warm lamps, materials crisp and true."),
    ("Landscape", "Landscape photograph: a strong foreground element leading into a vast scene, layered depth with atmospheric haze."),
    ("Cityscape", "Cityscape from a high viewpoint: a dense layered skyline, streets leading into the distance."),
    ("Matte painting", "Digital matte painting for a feature film: epic scale, photoreal detail, layered atmospheric perspective, a clear focal point."),
    ("Aerial establishing", "Aerial establishing shot from a drone, looking down at an angle across the whole location."),
    ("Concept environment", "Environment concept art for a film or game: strong silhouettes, one clear focal point, readable light direction, cinematic composition."),
    ("None", ""),
]
ARCH_LIGHT = [
    ("Golden hour", "Golden hour: warm low sun raking across the surfaces, long soft shadows."),
    ("Blue hour", "Blue hour just after sunset: deep blue sky, warm interior lights glowing through the windows."),
    ("Overcast", "Soft overcast daylight: no hard shadows, even and calm, true colours."),
    ("Midday sun", "Hard midday sun: crisp graphic shadows, saturated sky."),
    ("Night", "Night: architectural lighting, glowing windows and street lights, rich dark sky."),
    ("Fog", "Thick morning fog: forms fading into white, quiet and mysterious."),
    ("Rain", "Rain: wet reflective ground, overcast sky, droplets in the air."),
    ("Snow", "Fresh snow: white blanket on every surface, soft cold light."),
    ("Storm", "Approaching storm: dark dramatic clouds, a break of sun lighting the subject."),
    ("None", ""),
]
ARCH_LOOKS = [
    ("Archviz", "Photoreal architectural visualization: physically accurate materials, clean global illumination, crisp detail, magazine-ready."),
    ("Editorial magazine", "Editorial architecture photography for a design magazine: restrained palette, perfect composition, quiet atmosphere, medium format clarity."),
    ("Film still", "Cinematic film still: anamorphic widescreen, atmospheric haze, motivated practical lights, rich contrast."),
    ("Black and white", "Black-and-white architecture photograph: strong geometry, deep blacks, silver highlights, red filter sky."),
    ("Painterly concept", "Painterly concept art: loose confident brushwork, strong value structure, atmospheric colour."),
    ("Miniature tilt-shift", "Tilt-shift miniature effect: a narrow band of focus, the scene looking like a scale model."),
    ("None", ""),
]

ARCHITECTURE = {
    "file": WORKFLOWS / "1-create/architecture/Architecture and environment (FLUX 3 Klein).json",
    "prefix": "architecture/image",
    "megapixels": 1.0,
    "multiple": 16,
    "aspect": "3:2 (Photo)",
    "helper": "Local",
    "loaders": flux3_loaders,
    "generate": flux3_generate_step,
    "pickers": [("SUBJECT", ARCH_SUBJECTS, 0), ("LIGHT", ARCH_LIGHT, 1), ("LOOK", ARCH_LOOKS, 0)],
    "finish": dict(finish="Clean digital", defocus=0, crop=0),
    "prompt": "a concrete and glass house cantilevered over a waterfall in a pine forest",
    "license": f"{FLUX3_LICENSE}; {FINISH_LICENSES}.",
    "start_note": f"""# Architecture & environment · FLUX 3 Klein

Buildings, interiors, landscapes, cities, matte paintings and concept environments: for pitches, competitions, location scouting, set design and establishing shots. **FLUX 3 Klein** keeps verticals straight and materials true; the finish adds a clean lens character.

## Read it left to right
1. **CONTROL PANEL**: what to make, plus **SUBJECT** (exterior, interior, landscape, matte painting…), **LIGHT** (time and weather) and **LOOK**.
2. **FINISH PANEL**: the lens and film look (Clean digital by default).
3. **① Prompt** → **② Make the image** ({FLUX3_STEPS} steps) → **③ Upscale** → **④ Defocus** (off by default) → **⑤ Film look** → **⑥ Result** (`output/architecture/`).

## A good routine
Same building, different light: set **SEED** to **fixed** and change only **LIGHT**: golden hour, blue hour, fog, snow. For the final, **UPSCALE** 2×.""",
    "prompt_note": """Describe the **place**: the building or landscape, its materials, its setting. With the **PROMPT HELPER** on, a line is enough.

The pickers add the photographer's choices: **SUBJECT** (type of shot), **LIGHT**, **LOOK**.

- Name materials: *board-formed concrete, oak slats, travertine, weathering steel*.
- Real places work: *a café on a Lisbon side street*.""",
    "picker_note": """Each picker adds a sentence to your PROMPT:

- **SUBJECT**: exterior (straight verticals), interior, landscape, cityscape, matte painting, aerial establishing, concept environment.
- **LIGHT**: golden hour, blue hour, overcast, midday sun, night, fog, rain, snow, storm.
- **LOOK**: archviz, editorial magazine, film still, black and white, painterly concept, miniature tilt-shift.

Your own: add `LIGHT · Name:: words` (or SUBJECT, LOOK) to **PROMPT LIBRARY** (bottom row).""",
    "size_note": """**3:2 (Photo)** by default. **16:9** for establishing shots, **21:9** for matte paintings, **2:3** or **3:4** for tall buildings and interiors.

**megapixels**: **1.0** for exploring; **UPSCALE** for presentation boards.""",
    "built_note": f"""## How this was built

Same engine as **Film still**: ComfyUI's **FLUX.3 [klein] distilled** template with its prompt upsampler, SeedVR2, then the shared lens and film finish (Depth Pro 2 + Realistic Bokeh + ER VFX).

**Try this** (SEED fixed): LIGHT Blue hour → Fog → Snow; LOOK Archviz → Black and white; DEFOCUS Round with FOCUS on a detail.""",
    "next_note": """## Next →

- **Change materials or add people**: **2-edit/edit**.
- **The same place from other angles**: **5-sheets/environment-sheet**.
- **Make it move** (a slow push-in): **4-video/image-to-video**.

Results: `output/architecture/`.""",
}

# ============================================================================
# Product
# ============================================================================

SETUPS = [
    ("White packshot", "E-commerce packshot on a seamless pure white background: the product centred and upright, soft even light, a subtle contact shadow."),
    ("Hero on plinth", "Hero product shot on a stone plinth against a simple coloured backdrop, the product the clear centre of attention."),
    ("Lifestyle", "Lifestyle product photograph in a real, tasteful setting, the product in use or ready to be used, natural props."),
    ("Splash", "Dynamic product shot: liquid splashes and droplets frozen in mid-air around the product, high-speed flash."),
    ("Floating", "The product floating in mid-air with a few matching elements suspended around it, clean backdrop, soft shadow below."),
    ("Macro detail", "Macro close-up of the product's material and finish: texture, edges and logo in razor-sharp detail."),
    ("Flat lay", "Top-down flat lay: the product arranged with complementary objects on a textured surface, graphic composition."),
    ("None", ""),
]
PRODUCT_LIGHT = [
    ("Softbox studio", "Large softboxes: soft wraparound light, smooth gradients on glossy surfaces, clean highlights."),
    ("Dramatic hard light", "Hard directional light: crisp shadows, bold contrast, graphic shapes."),
    ("Dark rim light", "Dark moody studio: rim lights tracing the product's edges against near black."),
    ("Window light", "Soft natural window light from one side, gentle shadows, airy."),
    ("Golden sunlight", "Warm late sunlight with long shadows and leafy dappled light."),
    ("Neon gels", "Coloured gel lighting, magenta and cyan, glossy reflections, nightlife mood."),
    ("None", ""),
]

PRODUCT_ROWS = [("Your product", """**MY PRODUCT** is a photo of your product: a clean shot on a plain background works best. FLUX 3 looks at it and puts **that exact product** (shape, colours, label) into the new shot.

**USE MY PRODUCT** off: the product is drawn from the prompt alone.

In the PROMPT, call it *the product*, *this bottle*, *the sneaker from the reference*.

**CUTOUT** on: the result is saved **with a transparent background** (Qwen Image 2.1 cuts it out), ready for a layout. Off: the finished shot.""", 600,
                 [("MY_PRODUCT", "LoadImage", 440, [("image", "product_bottle.png"), ("upload", "image")], "a photo of your product", [("MY_PRODUCT", 0)]),
                  ("USE_MY_PRODUCT", "PrimitiveBoolean", 70, [("value", True)], "on = put your product in the shot", None),
                  ("CUTOUT", "PrimitiveBoolean", 70, [("value", False)], "on = save it on a transparent background", None)])]


def cutout_step(g, x, y, title_num="⑥"):
    """FINAL_IMAGE → CUTOUT (transparent, Qwen Image 2.1 Turbo, the template's 'Remove the background' prompt);
    RESULT = the cutout with CUTOUT on, else FINISHED. Lazy: off, Qwen doesn't run."""
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("FINAL_IMAGE", "FINISHED", "CUTOUT", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE"))}
    bx, cx, dx = x + 270, x + 690, x + 1110
    enc = g.node("TextEncodeQwenImage21", (bx, y0), (380, 220),
                 [("prompt", "Remove the background, and output a PNG image"), ("negative_prompt", ""), ("resolution", 0)],
                 what="asks for the product alone, transparent",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (cx, y0), (380, 300),
                [("seed", 1), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0), ("sampler_name", "euler"),
                 ("scheduler", "simple"), ("denoise", 1.0)], what="redraws it without the background (8 steps)")
    dec = g.node("VAEDecode", (cx, y0 + 340), (380, 60), [], what="latent → pixels with alpha")
    sw = g.node("ComfySwitchNode", (dx, y0), (340, 100), [("switch", False)], what="CUTOUT on = transparent, off = the finished shot")
    g.link(gets["QWEN_CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_IMAGE"], 0, enc, "images.image_1")
    g.link(gets["QWEN_VAE"], 0, enc, "vae")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    g.link(dec, 0, sw, "on_true")
    g.link(gets["FINISHED"], 0, sw, "on_false")
    g.link(gets["CUTOUT"], 0, sw, "switch", "BOOLEAN")
    note = flow_note(g, x, y, dx + 340 - x, """Only runs with **CUTOUT** on. **Qwen Image 2.1** makes images with real transparency (an alpha channel): given the shot (before the film look, so no grain on the edges) and the instruction *Remove the background*, it redraws the product alone on transparent, as in ComfyUI's template **Remove Background: Qwen Image 2.1** (here its 8-step Turbo).""")
    members = [note, *gets.values(), enc, ks, dec, sw, g.set_("RESULT", sw, 0, (dx, y0 + 140))]
    g.group(f"{title_num} Cutout (CUTOUT on)", members, G_FLOW)
    return members


PRODUCT = {
    "file": WORKFLOWS / "1-create/product/Product (FLUX 3 Klein).json",
    "prefix": "product/shot",
    "megapixels": 1.0,
    "multiple": 16,
    "aspect": "3:2 (Photo)",
    "helper": "Local",
    "loaders": flux3_loaders,
    "generate": partial(flux3_generate_step, reference=True),
    "generate_title": "Make the shot",
    "pickers": [("SETUP", SETUPS, 3), ("LIGHT", PRODUCT_LIGHT, 2)],
    "extra_rows": PRODUCT_ROWS,
    "extra_loaders": qwen21_loaders,
    "extra_steps": [(cutout_step, "RESULT")],
    "png": True,
    "finish": dict(finish="Product studio", defocus=0, crop=0),
    "prompt": "this perfume bottle standing on wet black volcanic rock, water splashing around it, luxury fragrance advert",
    "license": f"{FLUX3_LICENSE}; Qwen Research License (Qwen Image 2.1, CUTOUT only: research and non-commercial use); {FINISH_LICENSES}.",
    "start_note": f"""# Product · FLUX 3 Klein

Product photography without a studio: packshots, hero shots, lifestyle, splashes, flat lays, for e-commerce, ads and pitch decks. Give it **a photo of your product** and FLUX 3 puts that exact product (shape, colours, label) into any scene. **CUTOUT** saves it on a transparent background.

## Read it left to right
1. **CONTROL PANEL**: the prompt, **SETUP** and **LIGHT**, and **Your product** (MY PRODUCT, USE MY PRODUCT, CUTOUT).
2. **FINISH PANEL**: Product studio by default (crisp, no grain).
3. **① Prompt** → **② Make the shot** ({FLUX3_STEPS} steps, with your product) → **③ Upscale** → **④ Defocus** → **⑤ Film look** → **⑥ Cutout** (CUTOUT on) → **⑦ Result** (PNG, `output/product/`).

The example product is a bottle made with FLUX 3: load your own photo in **MY PRODUCT**.

## A good routine
1. Load your product, write the scene, pick SETUP and LIGHT, **Run**.
2. Several scenes for one product: change the PROMPT and SETUP, keep the rest.
3. For a layout: **CUTOUT** on.""",
    "prompt_note": """Write the **scene** around your product. Call it *this bottle*, *the product*, *the sneaker*: FLUX 3 knows which object you mean from MY PRODUCT.

- Name the surface and props: *wet black rock*, *travertine plinth*, *linen and dried flowers*.
- Text on the product comes from your photo; new text in quotes: a sign that reads **"NEW"**.""",
    "picker_note": """Each picker adds a sentence to your PROMPT:

- **SETUP**: white packshot, hero on plinth, lifestyle, splash, floating, macro detail, flat lay.
- **LIGHT**: softbox studio, dramatic hard light, dark rim light, window light, golden sunlight, neon gels.

Your own: add `SETUP · Name:: words` to **PROMPT LIBRARY** (bottom row).""",
    "size_note": """**3:2 (Photo)** by default; **1:1** for marketplaces and social, **3:4** for portrait ads, **16:9** for banners.

**megapixels**: **1.0**; **UPSCALE** for print.""",
    "built_note": f"""## How this was built

- **② Make the shot**: ComfyUI's **FLUX.3 [klein] image edit** idea (*Reference Multi Latent* shows the model a picture) on the fast distilled model ({FLUX3_STEPS} steps), so the product keeps its identity in a new scene.
- **⑥ Cutout**: ComfyUI's **Remove Background: Qwen Image 2.1** template, on the 8-step Turbo model. Qwen Image 2.1's VAE has an alpha channel, so the PNG is truly transparent.
- Saved with *Save Image (Advanced)* as PNG to keep the transparency.

**Try this**: SETUP White packshot + CUTOUT on; SETUP Splash + LIGHT Dark rim light; USE MY PRODUCT off to design a new product from the prompt.""",
    "next_note": """## Next →

- **Fix a detail** (a label, a reflection): **2-edit/edit**.
- **Other angles of the product**: **2-edit/angles**.
- **A turntable or a slow reveal**: **4-video/image-to-video**.

Results: `output/product/` (PNG).""",
}

# ============================================================================
# Anime & illustration (Anima Base v1)
# ============================================================================

ANIME_STYLES = [
    ("Anime film", "masterpiece, best quality, anime feature film still, cinematic composition, richly painted background, atmospheric light, detailed cel-shaded characters."),
    ("TV anime", "masterpiece, best quality, modern TV anime screenshot, clean line art, flat cel shading, bright colours."),
    ("Background art", "masterpiece, best quality, anime background art, hand-painted scenery, no characters, lush detail, soft atmospheric light."),
    ("Key visual", "masterpiece, best quality, anime key visual, dramatic poster composition, dynamic pose, glowing rim light, intricate detail."),
    ("Manga ink", "masterpiece, best quality, monochrome manga page panel, bold ink lines, screentone shading, dramatic speed lines."),
    ("90s retro", "masterpiece, best quality, 1990s retro anime, cel animation, film grain, muted warm palette, hand-drawn look."),
    ("Watercolour illustration", "masterpiece, best quality, watercolour illustration, soft washes, delicate line work, paper texture."),
    ("None", ""),
]
ANIME_HELPER = """You write prompts for Anima, an anime and illustration image model.

Rewrite the user's idea as one prompt in English, under 120 words:
1. Keep the style words the user gave (they start with "masterpiece, best quality"), at the start.
2. Then the subject: who, age, hair, eyes, clothing, expression, pose.
3. Then the action, the setting, the time of day, the light and colours, the framing and camera angle.
Use short comma-separated phrases mixed with brief sentences. Keep every name, colour and detail the user gave; invent only what is missing, in the same spirit. Never add text, signatures or watermarks.

The first line of the user message may be "TARGET CANVAS: W:H": compose for that shape and don't mention it.
Output only the prompt."""
ANIME_NEGATIVE = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia, watermark, signature, text"
QUALITIES = ["Fast (turbo, 8 steps)", "Best (30 steps)"]


def anima_generate_step(g, x, y, title="② Draw it"):
    """FINAL_PROMPT → IMAGE with Anima Base v1. QUALITY picks the model (turbo LoRA or base), the steps and the CFG,
    as the template's two modes do."""
    note = flow_note(g, x, y, 1500, """The diffusion loop with **QUALITY** choosing one of the template's two modes:

- **Fast**: the base model + the official **turbo LoRA**, **8 steps at CFG 1** (the negative prompt is ignored at CFG 1).
- **Best**: the base model alone, **30 steps at CFG 4**, with the negative prompt: richer light and composition, about 4× slower.

*Math Expression* nodes turn QUALITY into steps and CFG; the *If/Else Switch* picks the model.""")
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("FINAL_PROMPT", "MODEL_FAST", "MODEL_BEST", "CLIP", "VAE", "WIDTH", "HEIGHT", "SEED", "QUALITY"))}
    bx, cx, dx = x + 270, x + 690, x + 1110
    pos = g.node("CLIPTextEncode", (bx, y0), (380, 160), [("text", "")], what="reads the prompt")
    neg = g.node("CLIPTextEncode", (bx, y0 + 200), (380, 160), [("text", ANIME_NEGATIVE)], what="what to avoid (Best only)")
    latent = g.node("EmptyLatentImage", (bx, y0 + 400), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)],
                    what="the blank canvas at your size")
    is_best = g.node("ComfyMathExpression", (cx, y0), (380, 110), [("expression", "a == 1")], what="is QUALITY Best?", sockets=MATH1)
    steps = g.node("ComfyMathExpression", (cx, y0 + 150), (380, 110), [("expression", "30 if a == 1 else 8")], what="steps: 8 or 30", sockets=MATH1)
    cfg = g.node("ComfyMathExpression", (cx, y0 + 300), (380, 110), [("expression", "4.0 if a == 1 else 1.0")], what="CFG: 1 or 4", sockets=MATH1)
    model = g.node("ComfySwitchNode", (cx, y0 + 450), (380, 100), [("switch", False)], what="base or base + turbo LoRA")
    ks = g.node("KSampler", (dx, y0), (380, 300),
                [("seed", 42), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0), ("sampler_name", "euler"),
                 ("scheduler", "simple"), ("denoise", 1.0)], what="draws it")
    dec = g.node("VAEDecode", (dx, y0 + 340), (380, 60), [], what="latent → pixels")
    g.link(gets["CLIP"], 0, pos, "clip")
    g.link(gets["FINAL_PROMPT"], 0, pos, "text", "STRING")
    g.link(gets["CLIP"], 0, neg, "clip")
    g.link(gets["WIDTH"], 0, latent, "width", "INT")
    g.link(gets["HEIGHT"], 0, latent, "height", "INT")
    for m in (is_best, steps, cfg):
        g.link(gets["QUALITY"], 0, m, "values.a", "INT")
    g.link(gets["MODEL_BEST"], 0, model, "on_true")
    g.link(gets["MODEL_FAST"], 0, model, "on_false")
    g.link(is_best, 2, model, "switch", "BOOLEAN")
    g.link(model, 0, ks, "model")
    g.link(pos, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(steps, 1, ks, "steps", "INT")
    g.link(cfg, 0, ks, "cfg", "FLOAT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    members = [note, *gets.values(), pos, neg, latent, is_best, steps, cfg, model, ks, dec, g.set_("IMAGE", dec, 0, (dx, y0 + 440))]
    g.group(title, members, G_FLOW)
    return members


ANIME = {
    "file": WORKFLOWS / "1-create/anime/Anime and illustration (Anima v1).json",
    "prefix": "anime/image",
    "megapixels": 1.0,
    "multiple": 16,
    "aspect": "16:9 (Widescreen)",
    "helper": "Off",
    "helper_system": ANIME_HELPER,
    "loaders": anima_loaders,
    "generate": anima_generate_step,
    "generate_title": "Draw it",
    "pickers": [("STYLE", ANIME_STYLES, 0), ("SHOT", SHOTS, 0)],
    "finish": dict(finish="Anime glow", defocus=0, crop=0),
    "prompt": "a girl in a yellow raincoat stands on a rooftop at dusk above a dense futuristic city, wind in her hair, dramatic orange and violet clouds",
    "license": "CircleStone Labs Non-Commercial License (Anima: non-commercial use only; see the model card); Apache 2.0 (SeedVR2); Realistic Bokeh and ER VFX Nodepack (MIT).",
    "start_note": """# Anime & illustration · Anima v1

Anime and illustration: film stills, key visuals, character art, background art, manga panels, for animation pre-production, storyboards and posters. **Anima Base v1** (CircleStone Labs) is a dedicated anime model; **QUALITY** picks its fast turbo mode or the full model.

## Read it left to right
1. **CONTROL PANEL**: the prompt, **STYLE** and **SHOT**, **QUALITY**.
2. **FINISH PANEL**: Anime glow by default (soft bloom, no grain).
3. **① Prompt** → **② Draw it** → **③ Upscale** → **④ Defocus** (off) → **⑤ Film look** → **⑥ Result** (`output/anime/`).

The **PROMPT HELPER** is Off by default (Anima likes short, tag-like prompts); Local or Claude write one from an idea with anime-specific **HELPER INSTRUCTIONS**.""",
    "prompt_note": """Describe the **scene**: who (hair, eyes, clothes), doing what, where, the time of day. Short phrases separated by commas work well:

*a girl with silver hair and a red scarf, running along a beach at sunset, waves, seagulls*

**STYLE** adds the quality tags (*masterpiece, best quality*) and the medium. With the **PROMPT HELPER** on, an idea is enough.""",
    "picker_note": """Each picker adds words to your PROMPT:

- **STYLE**: anime film, TV anime, background art (no characters), key visual, manga ink, 90s retro, watercolour illustration.
- **SHOT**: the framing, from wide establishing to extreme close-up.

Your own: add `STYLE · Name:: words` to **PROMPT LIBRARY** (bottom row).""",
    "size_note": """**16:9** by default (a film frame). **2:3** or **9:16** for character art and posters, **1:1** for icons.

Anima was trained at about **1 megapixel**: keep **megapixels** at 1.0 and use **UPSCALE** for bigger.""",
    "built_note": """## How this was built

Started from ComfyUI's template **Anima Base v1: Text to Image**, unpacked:

- **Models**: *Load Diffusion Model* (Anima Base v1), *Load LoRA* (the official turbo LoRA), *Load CLIP* (Qwen 3 0.6B), *Load VAE* (Qwen Image VAE).
- **② Draw it**: the template's two modes (turbo 8 steps CFG 1, base 30 steps CFG 4, euler), picked by QUALITY.
- Added: the prompt helper with anime instructions, the pickers, SeedVR2, and the shared finish.

**Try this** (SEED fixed): QUALITY Fast vs Best; STYLE Anime film → Background art → Manga ink; FINISH Anime glow → 16mm documentary for a retro look.""",
    "next_note": """## Next →

- **Change something**: **2-edit/edit**.
- **A character turnaround**: **5-sheets/character-sheet**.
- **Make it move**: **4-video/image-to-video**.

Results: `output/anime/`.""",
}


ANIME["extra_rows"] = [("Fast or best", """**QUALITY**

- **Fast** (default): a few seconds, with the official turbo LoRA. For exploring.
- **Best**: about 4× slower, the full model at 30 steps: richer light, better composition and hands. For finals.

Tip: explore on Fast with SEED **fixed**, then switch to Best: the picture changes a little but keeps the idea.""", 380,
                        [("QUALITY", "CustomCombo", 110, combo(QUALITIES), "Fast (turbo) or Best", [("QUALITY", 1)])])]

# ============================================================================
# Ming-Image 0.2 Design
# ============================================================================

MING_REPO = "Comfy-Org/Ming-Image"


def ming_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "ming_image_0.2_design_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads Ming-Image 0.2 Design", models=hf(MING_REPO, "diffusion_models/ming_image_0.2_design_int8_convrot.safetensors", "diffusion_models"))
    attn = g.node("ModelAttentionBackend", (x, y + 140), (440, 80), [("attention", "comfy kitchen attention")], what="faster int8 attention")
    clip = g.node("CLIPLoader", (x, y + 270), (440, 110),
                  [("clip_name", "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  what="loads the text encoder (Ling mini 2.0, 19.5 GB)",
                  models=hf(MING_REPO, "text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 430), (440, 60), [("vae_name", "ming_image_vae_bf16.safetensors")],
                 what="loads the VAE (latent ↔ pixels)", models=hf(MING_REPO, "vae/ming_image_vae_bf16.safetensors", "vae"))
    g.link(unet, 0, attn, "model")
    return [unet, attn, clip, vae, g.set_("MODEL", attn, 0, (x + 470, y + 150)), g.set_("CLIP", clip, 0, (x + 470, y + 280)),
            g.set_("VAE", vae, 0, (x + 470, y + 440))]


def ming_generate_step(g, x, y, title="② Make the design"):
    note = flow_note(g, x, y, 1500, """The diffusion loop in its **custom sampling** form: the parts of a KSampler as separate nodes you can swap.

- *CLIP Text Encode* reads the brief; *ModelSamplingFlux* shifts the noise schedule by image size so big canvases keep a clean layout.
- *Random Noise* (the SEED), *Basic Guider* (prompt only, no negative), *KSamplerSelect* (euler) and *BasicScheduler* (12 steps) go into *SamplerCustomAdvanced*.
- *VAE Decode* turns the result into pixels.""")
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("FINAL_PROMPT", "MODEL", "CLIP", "VAE", "WIDTH", "HEIGHT", "SEED"))}
    bx, cx, dx = x + 270, x + 690, x + 1110
    enc = g.node("CLIPTextEncode", (bx, y0), (380, 160), [("text", "")], what="reads the brief")
    shift = g.node("ModelSamplingFlux", (bx, y0 + 200), (380, 160), [("max_shift", 1.15), ("base_shift", 0.5), ("width", 1536), ("height", 1536)],
                   what="noise schedule for this size")
    latent = g.node("EmptyLatentImage", (bx, y0 + 400), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)],
                    what="the blank canvas at your size")
    noise = g.node("RandomNoise", (cx, y0), (380, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    guider = g.node("BasicGuider", (cx, y0 + 130), (380, 70), [], what="follows the brief")
    sampler = g.node("KSamplerSelect", (cx, y0 + 240), (380, 60), [("sampler_name", "euler")], what="euler")
    sched = g.node("BasicScheduler", (cx, y0 + 340), (380, 130), [("scheduler", "simple"), ("steps", 12), ("denoise", 1.0)], what="12 steps")
    sca = g.node("SamplerCustomAdvanced", (dx, y0), (340, 140), [], what="draws it")
    dec = g.node("VAEDecode", (dx, y0 + 180), (340, 60), [], what="latent → pixels")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_PROMPT"], 0, enc, "text", "STRING")
    g.link(gets["MODEL"], 0, shift, "model")
    g.link(gets["WIDTH"], 0, shift, "width", "INT")
    g.link(gets["HEIGHT"], 0, shift, "height", "INT")
    g.link(gets["WIDTH"], 0, latent, "width", "INT")
    g.link(gets["HEIGHT"], 0, latent, "height", "INT")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    g.link(shift, 0, guider, "model")
    g.link(enc, 0, guider, "conditioning")
    g.link(shift, 0, sched, "model")
    g.link(noise, 0, sca, "noise")
    g.link(guider, 0, sca, "guider")
    g.link(sampler, 0, sca, "sampler")
    g.link(sched, 0, sca, "sigmas")
    g.link(latent, 0, sca, "latent_image")
    g.link(sca, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    members = [note, *gets.values(), enc, shift, latent, noise, guider, sampler, sched, sca, dec, g.set_("IMAGE", dec, 0, (dx, y0 + 280))]
    g.group(title, members, G_FLOW)
    return members


MING = {
    "file": WORKFLOWS / "1-create/ming/Design Image (Ming-Image 0.2).json",
    "prefix": "ming-image/design",
    "megapixels": 2.0,
    "multiple": 16,
    "aspect": "3:4 (Portrait Standard)",
    "helper": "Off",
    "loaders": ming_loaders,
    "generate": ming_generate_step,
    "generate_title": "Make the design",
    "finish": None,
    "prompt": "A minimalist poster for a jazz night, portrait layout, deep navy background with fine paper grain. "
              "Top: the headline \"BLUE HOUR SESSIONS\" in large cream condensed serif capitals, letter-spaced. "
              "Middle: a flat vector illustration of a saxophone player in silhouette, drawn with thick coral and mustard strokes, a big pale yellow moon behind him. "
              "Bottom: three lines of small cream sans-serif text: \"FRIDAY 12 DECEMBER\", \"DOORS 20:00 · LIVE FROM 21:00\", \"THE HARBOUR ROOM, LISBON\". "
              "Clean grid, generous margins, mid-century print style, crisp legible type, no gradients.",
    "license": "MIT (Ming-Image), FLUX.3 [klein] license (the Local prompt helper), Apache 2.0 (SeedVR2).",
    "start_note": """# Design Image · Ming-Image 0.2 Design

For **design work**: posters, flyers, social posts, UI screens, infographics, packaging, title cards, anything with **text and layout**. **Ming-Image 0.2 Design** (Ant Group, MIT license, fine for client work) is the best open model at exact text. About **20 seconds** per 2 MP design on the RTX 3090.

For photos use **film-still**, **architecture** or **product**; for illustration, **anime**.

## Read it left to right
1. **CONTROL PANEL** (blue): the only nodes you change (green).
2. **① Improve the prompt**: Off by default (the example is already a full brief). **Local** or **Claude** turn a rough idea into a brief, keeping every quoted text.
3. **② Make the design**: Ming draws it in 12 steps.
4. **③ Upscale**: only with **UPSCALE** on.
5. **④ Result**: saved to `output/ming-image/`.

The first run of a session takes longer: the 19.5 GB text model loads, then moves out of the GPU to make room for the image model.""",
    "prompt_note": """Ming reads a prompt like a **design brief**. Describe the layout **top to bottom**, one section per sentence:

- **Canvas**: format, background, overall style (*mid-century print, Swiss grid, flat vector*).
- **Each section**: where it is (*top, left column, footer*), what's in it, colours.
- **Every text** in quotes, exactly as it should appear: **"SUMMER SALE -40%"**.

Only an idea? Set the **PROMPT HELPER** to **Local** or **Claude**.

**Transparent background** (logos, stickers): start with `RGBA, 4-channel, transparent background`.""",
    "size_note": """**aspect_ratio** is the shape: square for social, portrait for posters, widescreen for banners and web pages.

**megapixels**: **2.0** (default) keeps text crisp; **4.0** is Ming's best but about twice as slow; **1.0** is a quick draft.""",
    "built_note": """## How this was built

Started from ComfyUI's template **Ming Image 0.1 Design: Text to Image**, upgraded to the 0.2 files and unpacked:

- **Models**: *Load Diffusion Model* → *Model Attention Backend* (comfy kitchen int8 attention), *Load CLIP* (Ling mini 2.0), *Load VAE*.
- **② Make the design**: custom sampling: Random Noise, Basic Guider, KSamplerSelect (euler), BasicScheduler (12 steps) → SamplerCustomAdvanced.
- **① Improve the prompt**: FLUX 3's prompt upsampler (or Claude) instead of the template's 16 GB enhancer: it keeps quoted text word for word.

**Try this**: steps 12 → 20 in *BasicScheduler*; aspect 9:16 for a phone poster.""",
    "next_note": """## Next →

- **Fix or replace a detail** in the design: **2-edit/edit** (paint only that area).
- **Photos for inside the design**: **1-create/product** or **1-create/film-still**.
- **Bigger for print**: switch UPSCALE on here.

Results are saved to `output/ming-image/`.""",
}


def build():
    return [(spec["file"], image_workflow(spec)) for spec in (FILM_STILL, ARCHITECTURE, PRODUCT, ANIME, MING)]
