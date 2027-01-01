"""The parts of the seven image models of 1-create/cinematic: loaders and drawing loop, each on its newest open model at the highest
quality the RTX 3090 (24 GB) can run. They were one workflow each (1-create/models) until 2026-12-31; nothing here is built by itself any more:

- FLUX 3 Image Klein (bf16, the distilled checkpoint BFL serves on its API), 15 steps
- Qwen Image 2.1 (bf16, the full model), 40 steps at 2048 px, Qwen's own prompt enhancer
- MOSS-Image SFT (bf16), 50 steps, CFG 3, layer-skip guidance (the model card's reference settings)
- MiniMax H3 Image (int8), native 16 megapixels, MiniMax's official 27B prompt enhancer
- Krea 2 Turbo (bf16), 8 steps up to 2048 px
- Ideogram 4.6 Dev (bf16), its Magic Prompt LoRA as the prompt helper
- LTX-2.5 (a video model): a short shot at 1920 x 1088 with its 2x latent upscaler, one frame kept

Each has nine ready-made cinematic prompts (people, animals, places) written for that model (SAMPLE), the prompt
helper (Off / Local = the model's own prompt enhancer / Qwen = Qwen 3.5 9B with house instructions), SeedVR2 7B fp16 (not on MiniMax: 16 MP already) and
the shared lens and film finish.
"""
from functools import partial

from blocks import (FILM_LOOKS, FLUX3_SAMPLER, FLUX3_STEPS, G_FLOW, LENSES, MATH1, SHOTS, UPSAMPLER_SYSTEM, flow_note, helper_loader, helper_text, ltx_loaders,
                    textgen)
from wf import USER, WORKFLOWS, hf

ROOT = WORKFLOWS / "1-create/models"
SEEDVR2_FP16 = "seedvr2_7b_fp16.safetensors"
FINISH_LICENSES = ("Depth Pro 2 (Apple sample-code and research licences), Realistic Bokeh and ER VFX Nodepack (MIT), "
                   "Apache 2.0 (SeedVR2)")
NONE = len(SHOTS) - 1, len(LENSES) - 1, len(FILM_LOOKS) - 1
PICKERS = [("SHOT", SHOTS, NONE[0]), ("LENS", LENSES, NONE[1]), ("LOOK", FILM_LOOKS, NONE[2])]
FINISH = dict(finish="Spherical 35mm", defocus=0, crop=0)

PICKER_NOTE = """Each picker adds a sentence of film language to the prompt; all are **None** by default, because the ready-made prompts already describe the shot.

- **SHOT**: the framing, from wide establishing to extreme close-up.
- **LENS**: anamorphic 40mm, spherical 35, portrait 85, wide 18, telephoto 200, vintage.
- **LOOK**: film stock and grade: 500T night, 250D day, teal and orange, bleach bypass, neon noir…

Your own: add `LOOK · Name:: words` to **PROMPT LIBRARY** (bottom row) and type the Name into LOOK's empty option."""

SEED_TIP = "\n\n**Tip:** SEED **fixed** and change only SAMPLE: the same seed across models (each workflow here) is a fair comparison."


def sample_note(model, style):
    return f"""**SAMPLE** is a ready-made prompt written for **{model}**: three people, three animals, three places, all cinematic. {style}

**My prompt** uses your **MY PROMPT** instead; set **PROMPT HELPER** to **Local** so {model}'s own prompt writer turns your idea into the long caption it was trained on. Begin with the kind of picture (*Cinematic film still:*), or the helper picks a style itself.

The prompts are in **SAMPLES** (bottom row), one per line: edit them, or add your own as `SAMPLE · Name:: prompt` and type the Name into SAMPLE's empty option."""


def helper_note(local):
    return f"""**PROMPT HELPER** turns a short idea into the long, precise caption the model was trained on.

- **Off** (default): the prompt goes as written. The ready-made prompts are already full captions; rewriting them again only adds noise.
- **Local** (free, private): {local}
- **Qwen** (free, private): **Qwen 3.5 9B**, a general language model on this GPU, told by **HELPER INSTRUCTIONS** (bottom row), written for this model. No sign-in.

The prompt the model gets is in **② → Preview as Text**."""


def upscale_note(native):
    return f"""**UPSCALE** (on): **SeedVR2 7B** at full precision makes the image bigger and adds real detail (skin, fur, fabric). {native}

**UPSCALE BY**: **2** doubles each side. Off while exploring is much faster; on for the final."""


# ============================================================================
# Shared pieces
# ============================================================================

def gen_step(names, note, body):
    """A Make-the-image step: the Gets of names on the left, body(g, x, y0, gets) → (nodes, decode node) to their
    right, Set IMAGE under the decode node, the note across the top."""
    def step(g, x, y, title):
        y0 = y + 270
        gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
        nodes, out = body(g, x + 270, y0, gets)
        ox, oy = out["pos"][0] / g.spread, out["pos"][1] / g.spread + out["size"][1] + 50
        members = [*gets.values(), *nodes, g.set_("IMAGE", out, 0, (ox, oy))]
        members.insert(0, flow_note(g, x, y, g.right(members) - x, note))
        g.group(title, members, G_FLOW)
        return members
    step.names, step.body, step.note = names, body, note     # specs/cinematic.py puts the same body in a block
    return step


def ksampler(g, pos, steps, cfg, sampler, what):
    return g.node("KSampler", pos, (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", steps), ("cfg", cfg),
                                                 ("sampler_name", sampler), ("scheduler", "simple"), ("denoise", 1.0)], what=what)


def loaders(g, x, y, items, sets):
    """items: [(type, widgets, what, repo, path, directory)] stacked down; sets: [(Set name, item index, slot)]."""
    nodes, cy = [], y
    for type_, widgets, what, repo, path, directory in items:
        h = 110 if type_ in ("CLIPLoader", "LoraLoader") else 90 if type_ == "UNETLoader" else 60
        nodes.append(g.node(type_, (x, cy), (440, h), widgets, what=what, models=hf(repo, path, directory) if repo else None))
        cy += h + 50
    made = []
    for i, (name, idx, slot) in enumerate(sets):
        made.append(g.set_(name, nodes[idx], slot, (x + 470, y + i * 50)))
    return nodes, made


def textgen_local(what, **params):
    """Local = a Generate Text on HELPER_CLIP told by HELPER INSTRUCTIONS (the model's own prompt enhancer and system prompt)."""
    def local(g, x, y, gets, text, canvas):
        n = textgen(g, (x, y), (420, 460), what, **params)
        g.link(gets["HELPER_CLIP"], 0, n, "clip")
        g.link(canvas, 0, n, "prompt", "STRING")
        g.link(gets["HELPER_INSTRUCTIONS"], 0, n, "system_prompt")
        return [n], n
    return local


# ============================================================================
# FLUX 3 Image Klein (bf16)
# ============================================================================

F3 = "black-forest-labs/flux-3-image-klein-comfy"
F3_UPSAMPLER = "qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors"


def flux3_loaders(g, x, y):
    nodes, sets = loaders(g, x, y, [
        ("UNETLoader", [("unet_name", "flux3-image-klein-bf16.safetensors"), ("weight_dtype", "default")],
         "loads FLUX 3 Image Klein at full precision (bf16)", F3, "diffusion_models/flux3-image-klein-bf16.safetensors", "diffusion_models"),
        ("CLIPLoader", [("clip_name", "qwen3vl_4b_bf16.safetensors"), ("type", "flux3"), ("device", "default")],
         "loads the text encoder (Qwen3-VL 4B, bf16)", F3, "text_encoders/qwen3vl_4b_bf16.safetensors", "text_encoders"),
        ("VAELoader", [("vae_name", "flux2-vae.safetensors")], "loads the VAE (latent ↔ pixels)", F3, "vae/flux2-vae.safetensors", "vae"),
    ], [("MODEL", 0, 0), ("CLIP", 1, 0), ("VAE", 2, 0)])
    return nodes + sets


def simple_body(latent_type, steps, cfg, sampler, negative=None, slg=False, model="MODEL"):
    """CLIP Text Encode → KSampler → VAE Decode, as in the FLUX 3 / Krea 2 / MOSS templates."""
    def body(g, x, y0, gets):
        enc = g.node("CLIPTextEncode", (x, y0), (380, 160), [("text", "")], what="reads the prompt")
        g.link(gets["CLIP"], 0, enc, "clip")
        g.link(gets["FINAL_PROMPT"], 0, enc, "text", "STRING")
        if negative is None:
            neg = g.node("ConditioningZeroOut", (x, y0 + 200), (380, 60), [], what="empty negative (CFG 1 ignores it)")
            g.link(enc, 0, neg, "conditioning")
        else:
            neg = g.node("CLIPTextEncode", (x, y0 + 200), (380, 160), [("text", negative)], what="the negative prompt")
            g.link(gets["CLIP"], 0, neg, "clip")
        latent = g.node(latent_type, (x, y0 + 400), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)],
                        what="the blank canvas at your size")
        g.link(gets["WIDTH"], 0, latent, "width", "INT")
        g.link(gets["HEIGHT"], 0, latent, "height", "INT")
        nodes = [enc, neg, latent]
        m = gets[model]
        cx = x + 420
        if slg:
            skip = g.node("SkipLayerGuidanceDiTSimple", (cx, y0), (380, 180),
                          [("double_layers", ""), ("single_layers", "22"), ("start_percent", 0.0), ("end_percent", 1.0)],
                          what="skips layer 22 in the negative pass (the reference setting)")
            g.link(m, 0, skip, "model")
            nodes.append(skip)
            m, cx = skip, cx + 420
        ks = ksampler(g, (cx, y0), steps, cfg, sampler, f"draws it in {steps} steps")
        dec = g.node("VAEDecode", (cx, y0 + 340), (380, 60), [], what="latent → pixels")
        g.link(m, 0, ks, "model")
        g.link(enc, 0, ks, "positive")
        g.link(neg, 0, ks, "negative")
        g.link(latent, 0, ks, "latent_image")
        g.link(gets["SEED"], 0, ks, "seed", "INT")
        g.link(ks, 0, dec, "samples")
        g.link(gets["VAE"], 0, dec, "vae")
        return nodes + [ks, dec], dec
    return body


T2I_NAMES = ("FINAL_PROMPT", "MODEL", "CLIP", "VAE", "WIDTH", "HEIGHT", "SEED")

FLUX_SAMPLES = [
    ("Candlelit singer", '''A cinematic close-up photograph of a singer in her fifties performing in a tiny candlelit tavern, eyes closed mid-phrase, a black shawl around her shoulders, one hand pressed to her chest. Warm candlelight from below-left carves her face, the guitarist behind her falls into soft darkness, smoke hangs in the air. Shot on an 85mm lens at T1.5, very shallow depth of field, Kodak Vision3 500T film grain, deep shadows, a gentle halation around the flames.'''),
    ("Old fisherman", '''A weathered fisherman in his seventies mends an orange net on the deck of a wooden boat at dawn in a misty harbour, salt-white stubble, deep wrinkles, a grey wool cap. Cold blue morning light comes off the sea, the first warm sun catches the side of his face, gulls blur in the background. Medium shot on a 50mm lens, natural documentary realism, fine 35mm film grain, muted teal and amber palette.'''),
    ("Dancer in rain", '''A dancer in a crimson dress spins alone in the middle of an empty rain-soaked plaza at night, her skirt flaring in a perfect arc, water droplets frozen in the air around her, a single sodium streetlamp backlighting the spray. Wide low-angle shot on an anamorphic 40mm lens, oval bokeh, a horizontal blue streak flare from the lamp, wet cobblestones mirroring the red dress, cinematic 2.39:1 composition.'''),
    ("Wolf in blizzard", '''A grey wolf stands on a snowy ridge in a blizzard at blue hour and looks straight into the lens with pale amber eyes, snow caught in its thick fur, its breath steaming. Telephoto 200mm compression, the pine forest behind dissolving into swirling snow, a cold steel-blue palette with one warm rim of last light along its back, wildlife photography with every hair in focus.'''),
    ("Barn owl", '''A barn owl glides silently through a beam of moonlight inside a ruined stone chapel, wings fully spread, every feather sharp, dust motes drifting in the shaft of light from a broken gothic window. Dark fantasy mood, deep blacks, cool silver highlights, frozen at 1/2000 s on a 70mm lens.'''),
    ("Wild horses", '''A herd of wild horses gallops through shallow water across a salt marsh at golden hour, spray flying from their hooves, manes streaming, the low sun behind them turning the water into molten gold. Low wide angle at water level, backlit droplets and dust, power and motion, epic cinematic scale.'''),
        ("Cliff monastery", '''A monastery carved into a sheer cliff face above a sea of clouds at dawn, hundreds of small windows glowing with candlelight, a lone pilgrim in a dark red cloak climbing the endless stairway cut into the rock, long pale banners snapping in the wind. Wide establishing shot on a 35mm lens, cold blue shadows with the first gold sun on the summit, haze between the peaks, Kodak 250D film look.'''),
    ("Desert monolith", '''A colossal brutalist monolith rises from rolling sand dunes under a hazy amber sky, a caravan of tiny cloaked figures and camels approaching its base for scale, the wind lifting veils of sand off the dune crests. Science-fiction epic, extreme wide shot, atmospheric perspective, sand and concrete tones with one cold blue light glowing from a doorway.'''),
    ("Glacier cave", '''Inside a vast glacier ice cave, sunlight filters through the translucent ceiling in deep turquoise and sapphire, a lone explorer in a red jacket stands small at the cave mouth, a meltwater stream glints on the floor. Wide 18mm lens, deep focus, awe-inspiring scale, crisp detail in the ice.'''),
]

FLUX = {
    "file": ROOT / "flux-3-klein/Cinematic (FLUX 3 Klein bf16).json",
    "prefix": "models/flux-3-klein/image",
    "megapixels": 2.0, "multiple": 16, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": flux3_loaders,
    "helper_loader": partial(helper_loader, name=F3_UPSAMPLER),
    "helper_system": UPSAMPLER_SYSTEM,
    "generate": gen_step(T2I_NAMES, """FLUX 3 Image Klein's diffusion loop, as in ComfyUI's template **FLUX.3 [klein] distilled: Text to Image**:

- *CLIP Text Encode* reads the prompt (Qwen3-VL 4B, bf16); the negative is zeroed: the distilled model runs at **CFG 1**.
- *Empty Flux 2 Latent* is the blank canvas; *KSampler* draws it in **15 steps** (er_sde, simple), the template's own values; *VAE Decode* makes pixels.""",
                         simple_body("EmptyFlux2LatentImage", FLUX3_STEPS, 1.0, FLUX3_SAMPLER)),
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": FINISH,
    "samples": FLUX_SAMPLES,
    "sample_note": sample_note("FLUX 3 Klein", "Written as BFL's own captions are: subject, place, light, then the lens and film stock, in plain sentences."),
    "helper_note": helper_note("**FLUX 3's own prompt upsampler** (Qwen 3.5 9B, bf16) with BFL's system prompt, on this GPU."),
    "local_note": "*Generate Text* runs **FLUX 3's own prompt upsampler** (Qwen 3.5 9B, bf16) with BFL's system prompt (**HELPER INSTRUCTIONS**)",
    "upscale_on": True, "seedvr2": SEEDVR2_FP16,
    "upscale_note": upscale_note("2 MP from FLUX becomes about 8 MP (3840 × 2160 at 16:9)."),
    "prompt": "Cinematic film still: an old lighthouse keeper climbing the spiral stairs with a lantern during a storm",
    "license": "FLUX.3 [klein] license (Black Forest Labs; check the model card before commercial use); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is set to **My prompt**: write the moment (who, doing what, where) and set the **PROMPT HELPER** to **Local**.

FLUX 3 has no negative prompt: describe what you want. Text in the frame goes in quotes: a sign that reads **"HOTEL"**.""",
    "size_note": """**16:9** at **2 MP** by default (1920 × 1088): FLUX 3 Klein stays sharp and coherent up to about 4 MP; above that, use **UPSCALE**.

**21:9** for a cinema frame, **2:3** or **9:16** for portraits and posters.""",
    "start_note": """# Cinematic · FLUX 3 Image Klein (bf16)

The newest open FLUX: **FLUX 3 Image Klein**, the **distilled checkpoint at full precision** (the one Black Forest Labs serves on its own API), with its bf16 text encoder and its own bf16 prompt upsampler. Then **SeedVR2 7B fp16** upscales and the lens and film finish goes on top.

## Read it left to right
1. **CONTROL PANEL**: pick a ready-made **SAMPLE** (or **My prompt**), the pickers, the size, the seed.
2. **FINISH PANEL**: the lens and film look (Spherical 35mm by default).
3. **① Pick the prompt** → **② Improve the prompt** → **③ Make the image** (15 steps) → **④ Upscale** → **⑤ Defocus** (off) → **⑥ Film look** → **⑦ Result** (`output/models/flux-3-klein/`).

## A good routine
1. Run the SAMPLEs with UPSCALE **off** to explore (about 20 s each).
2. Like one? SEED **fixed**, UPSCALE **on**, Run again for the final.

The same SAMPLE names exist in every model workflow here only by theme; each model's prompts are written for that model.""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **FLUX.3 [klein] distilled: Text to Image**, with the bf16 files instead of int8, 15 steps er_sde/simple at CFG 1 (the template's own values, the same as every other FLUX 3 workflow here).
- **②**: the template's prompt upsampler and system prompt, in bf16.
- **④–⑥**: SeedVR2 7B fp16, Depth Pro 2 + Realistic Bokeh, ER VFX lens, glow, flare, grain.""",
    "next_note": """## Next →

- Compare the same idea in the other model workflows in **1-create/models/**.
- **Change something**: **2-edit/edit**. **Make it move**: **4-video/image-to-video**.

Results: `output/models/flux-3-klein/`.""",
}

# ============================================================================
# Qwen Image 2.1 (bf16, full model)
# ============================================================================

QW = "Comfy-Org/Qwen-Image-2.1"


def qwen_loaders(g, x, y):
    nodes, sets = loaders(g, x, y, [
        ("UNETLoader", [("unet_name", "qwen_image_2.1_bf16.safetensors"), ("weight_dtype", "default")],
         "loads Qwen Image 2.1 at full precision (bf16, the full model)", QW, "diffusion_models/qwen_image_2.1_bf16.safetensors", "diffusion_models"),
        ("QwenImage21Cache", [("device", "auto"), ("dtype", "default")], "speeds up Qwen Image 2.1 (lossless)", None, None, None),
        ("CLIPLoader", [("clip_name", "qwen3vl_8b_bf16.safetensors"), ("type", "qwen_image"), ("device", "default")],
         "loads the text encoder (Qwen3-VL 8B, bf16)", QW, "text_encoders/qwen3vl_8b_bf16.safetensors", "text_encoders"),
        ("VAELoader", [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")], "loads the VAE", QW, "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"),
        ("CLIPLoader", [("clip_name", "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors"), ("type", "stable_diffusion"), ("device", "default")],
         "loads Qwen Image 2.1's own prompt enhancer (Local helper)", QW, "text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", "text_encoders"),
    ], [("MODEL", 1, 0), ("CLIP", 2, 0), ("VAE", 3, 0), ("HELPER_CLIP", 4, 0)])
    g.link(nodes[0], 0, nodes[1], "model")
    return nodes + sets


def qwen_body(g, x, y0, gets):
    enc = g.node("TextEncodeQwenImage21", (x, y0), (380, 240), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 what="reads the prompt (and the empty negative)",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "vae", "type": "VAE", "shape": 7}])
    latent = g.node("EmptyLatentImage", (x, y0 + 280), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="the blank canvas at your size")
    ks = ksampler(g, (x + 420, y0), 40, 1.0, "euler", "draws it in 40 steps")
    dec = g.node("VAEDecode", (x + 420, y0 + 340), (380, 60), [], what="latent → pixels")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_PROMPT"], 0, enc, "prompt", "STRING")
    g.link(gets["WIDTH"], 0, latent, "width", "INT")
    g.link(gets["HEIGHT"], 0, latent, "height", "INT")
    g.link(gets["MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    rgb = g.node("SplitImageWithAlpha", (x + 420, y0 + 450), (380, 60), [], what="drops the transparency layer (the depth model refuses it)")
    g.link(dec, 0, rgb, "image")
    return [enc, latent, ks, dec, rgb], rgb


QWEN_SAMPLES = [
        ("Clockmaker", '''Cinematic portrait of an elderly clockmaker in his late seventies at his workbench late at night, a brass loupe in one eye, tweezers lifting a tiny gear, hundreds of antique clocks covering the walls behind him, pendulums frozen mid-swing. A single green-shaded lamp lights his hands and the side of his face, the rest of the workshop falls into warm darkness, dust in the lamplight. 85mm lens, shallow depth of field, every engraved dial and wrinkle in crisp detail, rich amber and bottle-green palette, fine film grain.'''),
    ("Boxer", '''Low-key cinematic photograph of a young female boxer in her twenties resting on the ropes of an old boxing gym between rounds, sweat running down her temples, short braided hair, a split lip, red gloves hanging at her sides, eyes fixed on an opponent out of frame with quiet fury. A single hard overhead light cuts through thick haze and leaves the empty bleachers in near darkness, a thin rim light traces her shoulders. 50mm lens at eye level, deep blacks, a desaturated green-grey grade with the red gloves as the only strong colour, fine grain.'''),
    ("Wok fire", '''Cinematic medium shot of a street cook at a busy night market tossing noodles in a flaming wok, the fire leaping up and lighting his face orange, steam and smoke billowing into the cold blue night, strings of paper lanterns blurred into bokeh behind him, a red neon sign reading "夜市" glowing above the stall. 35mm lens, wet ground reflecting the lights, Kodak Vision3 500T night look with teal shadows and warm practical lights.'''),
    ("Snow leopard", '''Wildlife photograph of a snow leopard crouched on a rocky Himalayan ledge at dawn, pale grey fur thick with black rosettes, its long tail curled around its paws, ice-blue eyes locked on something far below. Snow blows across the frame, distant jagged peaks glow pink in the first light while the valley is still in blue shadow. 400mm telephoto, shallow depth of field, every whisker and snowflake crisp, a cool palette with the warm edge of sunrise.'''),
    ("Elephants", '''Cinematic wide shot of a family of African elephants crossing a dry riverbed at sunset in a cloud of red dust, a calf walking close beside its mother's legs, the low sun behind them turning the dust into glowing amber haze and outlining their ears and tusks with light. Long-lens compression, silhouettes layered in the haze, gold and burnt-orange palette, an epic sense of scale.'''),
    ("Koi pond", '''Top-down photograph of orange, white and black koi gliding through a dark pond in an old moss garden, a few red maple leaves floating on the surface, gentle ripples catching soft overcast light, the fish softly blurred by motion under the water while the leaves stay sharp. Calm painterly composition, deep green-black water, rich saturated colour.'''),
        ("Canyon city", '''Night cityscape of a vertical city carved into the walls of a deep, narrow canyon in heavy rain, thousands of warm windows stacked up both cliff faces, rope bridges and hanging walkways strung across the gap, waterfalls of rainwater pouring from the ledges, a tiny airship with a searchlight drifting through the mist. Wide shot from the canyon floor looking up, wet stone glistening, cool blue rain against warm amber windows, every window and walkway in sharp detail.'''),
    ("Forest cathedral", '''Interior of an abandoned gothic cathedral reclaimed by a forest, birch trees growing out of the cracked stone floor, ivy hanging from the pointed arches, morning fog drifting through the nave and god rays falling from the broken rose window onto a carpet of ferns. Wide symmetrical composition, deep focus, soft green and stone-grey palette with warm shafts of light.'''),
    ("Stilt city", '''Aerial view at dusk of a futuristic harbour city built on stilts above a calm sea, terraced towers with hanging gardens, thousands of warm lights reflected in the water, small boats leaving glowing wakes between the pillars, a storm front with distant lightning on the horizon. Drone shot at 45 degrees, matte-painting detail, teal and amber palette.'''),
]

QWEN = {
    "file": ROOT / "qwen-image-2.1/Cinematic (Qwen Image 2.1 bf16).json",
    "prefix": "models/qwen-image-2.1/image",
    "megapixels": 4.0, "multiple": 32, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": qwen_loaders, "helper_loader": None,
    "helper_system": helper_text("qwen21_pe"),
    "local": textgen_local("Local: Qwen Image 2.1's own prompt enhancer", max_length=4096, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                           repetition_penalty=1.0, presence_penalty=1.5, mtp="auto"),
    "local_note": "*Generate Text* runs **Qwen Image 2.1's own prompt enhancer** (Qwen 3.5 9B) with Qwen's system prompt (**HELPER INSTRUCTIONS**)",
    "generate": gen_step(T2I_NAMES, """Qwen Image 2.1's diffusion loop, as in ComfyUI's template **Qwen Image 2.1: Text to Image** but on the **full bf16 model** at Qwen's reference settings:

- *Text Encode Qwen Image 2.1* reads the prompt with Qwen3-VL 8B (bf16) and gives the positive and an empty negative.
- *KSampler* draws it in **40 steps** (euler, CFG 1), the count on Qwen's model card, at its native **2048 px**; *Qwen Image 2.1 Cache* (in the models row) makes the steps faster without changing them.""",
                         qwen_body),
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": FINISH,
    "samples": QWEN_SAMPLES,
    "sample_note": sample_note("Qwen Image 2.1", "Written the way Qwen's prompt enhancer writes: one long paragraph describing the finished picture, with exact text in quotes (it renders Chinese too)."),
    "helper_note": helper_note("**Qwen Image 2.1's own prompt enhancer** (Qwen 3.5 9B) with Qwen's official system prompt, on this GPU."),
    "upscale_on": True, "seedvr2": SEEDVR2_FP16,
    "upscale_note": upscale_note("Qwen already draws 4 MP (2720 × 1536 at 16:9); 2× makes about 16 MP for print, and takes a few minutes."),
    "prompt": "Cinematic film still: a beekeeper in a white veil lifting a frame of honeycomb in a lavender field at sunrise",
    "license": "Qwen Research License (Qwen Image 2.1: research and non-commercial use only); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is **My prompt**. With the **PROMPT HELPER** on **Local**, a line is enough: Qwen's enhancer writes the full paragraph.

Qwen renders text well, in English and Chinese: put it in quotes, a sign that reads **"OPEN ALL NIGHT"**.""",
    "size_note": """**4 MP** by default: Qwen Image 2.1's native size (2048 × 2048 at 1:1, 2720 × 1536 at 16:9). 1–2 MP is about 3× faster for exploring.""",
    "start_note": """# Cinematic · Qwen Image 2.1 (bf16)

The newest Qwen image model, **Qwen Image 2.1**: the **full model at full precision** (not the 8-step Turbo), at its native **2048 px** and the **40 steps** of Qwen's model card. **Local** prompt help is Qwen's own prompt enhancer. Then SeedVR2 7B fp16 and the lens and film finish.

## Read it left to right
1. **CONTROL PANEL**: a ready-made **SAMPLE** or **My prompt**, the pickers, size, seed.
2. **① Pick the prompt** → **② Improve the prompt** → **③ Make the image** (40 steps) → **④ Upscale** → **⑤ Defocus** → **⑥ Film look** → **⑦ Result** (`output/models/qwen-image-2.1/`).

About 5 minutes per image with the upscale on the RTX 3090 (2 without); the first run also loads the 17 GB text encoder.

**Licence: research and non-commercial use only.**""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **Qwen Image 2.1: Text to Image**, with the bf16 model and text encoder, 40 steps (Qwen's model card) at 2048 px.
- **②**: the template's prompt enhancer (Qwen 3.5 9B PE) and its system prompt.
- **④–⑥**: SeedVR2 7B fp16 and the shared finish.""",
    "next_note": """## Next →

- Same idea, other models: **1-create/models/**.
- **Edit it with Qwen**: **2-edit/edit**.

Results: `output/models/qwen-image-2.1/`.""",
}

# ============================================================================
# MOSS-Image SFT (bf16)
# ============================================================================

MO = "Comfy-Org/MOSS-Image"


def moss_loaders(g, x, y):
    nodes, sets = loaders(g, x, y, [
        ("UNETLoader", [("unet_name", "moss_image_sft_bf16.safetensors"), ("weight_dtype", "default")],
         "loads MOSS-Image SFT at full precision (bf16)", MO, "diffusion_models/moss_image_sft_bf16.safetensors", "diffusion_models"),
        ("CLIPLoader", [("clip_name", "qwen3.5_9b_bf16.safetensors"), ("type", "moss_image"), ("device", "default")],
         "loads the text encoder (Qwen 3.5 9B, bf16), also the Local helper", MO, "text_encoders/qwen3.5_9b_bf16.safetensors", "text_encoders"),
        ("VAELoader", [("vae_name", "flux2-vae.safetensors")], "loads the full FLUX 2 VAE", MO, "vae/flux2-vae.safetensors", "vae"),
    ], [("CLIP", 1, 0), ("HELPER_CLIP", 1, 0), ("VAE", 2, 0)])
    # Your own LoRA: bypassed, not on a switch, because ComfyUI refuses to run a workflow that names a missing file, used or not
    y2 = g.bottom(nodes) + 60
    lora = g.node("LoraLoaderModelOnly", (x, y2), (440, 110), [("lora_name", MOSS_LORA), ("strength_model", 1.0)], mode=4, style=USER,
                  title="Load LoRA (Model) - YOUR LORA: off, select it and press Ctrl+B to turn it on")
    g.link(nodes[0], 0, lora, "model")
    made = g.set_("MODEL", lora, 0, (x + 470, y2 + 10))
    g.named["MODEL"] = (nodes[0], 0, "MODEL")       # what the API prompt gets while it's bypassed
    return nodes + [lora] + sets + [made]


MOSS_LORA = "moss/ada_adareyne_moss.safetensors"        # what Lesson 10 trains

MOSS_SAMPLES = [
        ("Night ferryman", '''Cinematic film still of a weary ferryman in his fifties standing on a wooden dock at night, rain dripping from the brim of his oilskin hat, a hand on the rope of a small lantern-lit boat. Above the ticket booth behind him a glowing red sign reads "LAST CROSSING". Fog over black water, the sign's red light on the wet planks, 50mm lens, shallow depth of field, Kodak 500T night look with soft halation.'''),
    ("Ballroom", '''Cinematic photograph of an elderly couple dancing in a dim, faded ballroom, her silver hair pinned up and a black lace dress swirling, his white shirt and braces, cheeks touching, eyes closed. Warm chandeliers blur into golden bokeh, a few seated dancers watch from the shadows, dust floats in the light. Medium shot on a 50mm lens at f/1.4, rich amber and burgundy palette, gentle film grain, tender and nostalgic.'''),
    ("Film poster", '''Cinematic movie poster of a lone lighthouse keeper in a yellow oilskin coat standing on black rocks as a giant wave rises behind the lighthouse at night, lightning splitting a bruised purple sky. At the top the title "THE LAST KEEPER" in large white condensed serif capitals with wide letter spacing; at the bottom the line "IN CINEMAS THIS WINTER" in small white sans-serif capitals. Dramatic low angle, high contrast, cold blue and storm-violet palette with the warm lighthouse beam cutting through the rain.'''),
    ("Golden eagle", '''Wildlife photograph of a golden eagle landing on a snowy pine branch, wings spread wide and talons forward, snow bursting off the branch, its golden nape feathers ruffled by the wind. Dark forest background, frozen at 1/4000 s, 600mm telephoto, a cold palette with warm feather tones.'''),
    ("Cat in the rain", '''Cinematic still of a ginger cat sitting on the windowsill of an old apartment, watching rain stream down the glass, the warm glow of a passing lantern blurred in the street below, a cup of coffee steaming beside it. Soft window light on the cat's face, the room in warm shadow, 35mm lens, shallow depth of field, a cosy melancholic mood.'''),
    ("Humpback whales", '''Underwater photograph of a humpback whale and her calf gliding through clear blue ocean, sunbeams streaming down from the surface in shimmering rays, a school of small silver fish catching the light. Wide angle from below, an immense sense of scale, deep sapphire palette.'''),
    ("Tea house", '''Cinematic still of a wooden mountain tea house in a bamboo forest at dawn, paper lanterns glowing under the eaves, a stone path wet with dew leading to the door, mist drifting through the bamboo, a hanging wooden sign with the characters "云茶" carved in black. Wide 28mm lens, soft green and warm lantern palette, tranquil.'''),
    ("Mars outpost", '''Concept art of a human outpost on Mars at sunset, white inflatable domes and solar arrays at the foot of a red canyon, a rover leaving tracks in the dust, a small pale-blue sun setting in a butterscotch sky, two astronauts walking for scale. Wide establishing shot, photoreal detail, dusty atmospheric haze.'''),
        ("Drowned plaza", '''Cinematic photograph of a vast marble plaza flooded at blue hour, the shallow water a perfect mirror of a domed palace and its rows of glowing lamp posts, a lone figure in a long coat wading through the middle, ripples spreading behind her. Wide symmetrical framing, 24mm lens, deep focus, cool blue dusk against warm lamplight, soft mist on the water.'''),
]

MOSS = {
    "file": ROOT / "moss-image/Cinematic (MOSS-Image bf16).json",
    "prefix": "models/moss-image/image",
    "megapixels": 2.0, "multiple": 16, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": moss_loaders, "helper_loader": None,
    "helper_system": helper_text("moss_pe"),
    "local": textgen_local("Local: MOSS-Image's prompt writer (its own text encoder)", max_length=4096, temperature=0.7, top_k=64, top_p=0.95,
                           min_p=0.05, repetition_penalty=1.0, presence_penalty=0.0, mtp="auto"),
    "local_note": "*Generate Text* runs **MOSS-Image's own text encoder** (Qwen 3.5 9B, bf16) as a writer, with the system prompt of ComfyUI's MOSS template (**HELPER INSTRUCTIONS**)",
    "generate": gen_step(T2I_NAMES, """MOSS-Image's diffusion loop at the **reference settings of its model card** (ComfyUI's template uses a faster 25 steps):

- *CLIP Text Encode* reads the prompt and an empty negative; *Skip Layer Guidance DiT Simple* skips layer 22 in the negative pass, as MOSS's own pipeline does.
- *KSampler* draws it in **50 steps at CFG 3** (euler; the shift of 5 is built into the model); *VAE Decode* uses the full FLUX 2 VAE.""",
                         simple_body("EmptyFlux2LatentImage", 50, 3.0, "euler", negative="", slg=True)),
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": FINISH,
    "samples": MOSS_SAMPLES,
    "sample_note": sample_note("MOSS-Image", "Each opens with the medium and the subject, as MOSS's prompt guide asks; it is strong at exact text, so two of them carry a title or a sign."),
    "helper_note": helper_note("MOSS-Image's own text encoder (Qwen 3.5 9B, bf16) writes the caption with the system prompt from ComfyUI's MOSS template."),
    "upscale_on": True, "seedvr2": SEEDVR2_FP16,
    "upscale_note": upscale_note("2 MP from MOSS becomes about 8 MP."),
    "prompt": "Cinematic film still: a street musician playing cello under a bridge at night, a hat full of coins at his feet",
    "license": "Apache 2.0 (MOSS-Image: fine for commercial work); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is **My prompt**. Start with the medium and the subject (*Cinematic film still of …*), or set the **PROMPT HELPER** to **Local**.

Exact text in double quotes: a sign that reads **"HOTEL LUZ"**.""",
    "size_note": """**2 MP** by default: MOSS recommends 1, 1.5 or 2 MP and works from 0.25 to 4 MP.""",
    "start_note": """# Cinematic · MOSS-Image (bf16)

**MOSS-Image** (OpenMOSS, **Apache 2.0**: free for client work), the SFT model at **full precision**, at the **reference settings of its model card**: 50 steps, CFG 3, layer-skip guidance. Strong at text and layout. Then SeedVR2 7B fp16 and the lens and film finish.

## Read it left to right
1. **CONTROL PANEL**: a ready-made **SAMPLE** or **My prompt**, pickers, size, seed.
2. **① Pick the prompt** → **② Improve the prompt** → **③ Make the image** (50 steps) → **④ Upscale** → **⑤ Defocus** → **⑥ Film look** → **⑦ Result** (`output/models/moss-image/`).

About 4 minutes per image with the upscale on the RTX 3090: 50 steps, and CFG runs the model twice per step.""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **MOSS-Image: Text to Image**, with the bf16 model, text encoder and full VAE, and the model card's settings (50 steps, CFG 3, layer 22 skipped in the negative pass) instead of the template's 25 steps.
- **②**: the template's system prompt, on MOSS's own text encoder.""",
    "next_note": """## Next →

- Same idea, other models: **1-create/models/**.
- Posters and layouts with exact text: **1-create/ming**. Draw where each thing goes: **1-create/moss-layout**.
- **Your own LoRA** (a person, a product, a style): train it in **0-tutorials/10**, then turn on **YOUR LORA** in the models row at the bottom (select it, Ctrl+B), pick your file and put its trigger word in **MY PROMPT**, with **SAMPLE** on **My prompt** and the helper **Off**.

Results: `output/models/moss-image/`.""",
}

# ============================================================================
# MiniMax H3 Image (int8, 16 MP)
# ============================================================================

MI = "Comfy-Org/MiniMax-H3-Image"


def minimax_loaders(g, x, y):
    nodes, sets = loaders(g, x, y, [
        ("UNETLoader", [("unet_name", "minimax_h3_image_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
         "loads MiniMax H3 Image (20B, int8)", MI, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "diffusion_models"),
        ("CLIPLoader", [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
         "loads the text encoder (Qwen3-VL 32B, int8)", MI, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"),
        ("VAELoader", [("vae_name", "minimax_h3_image_vae_fp16.safetensors")], "loads the VAE", MI, "vae/minimax_h3_image_vae_fp16.safetensors", "vae"),
        ("CLIPLoader", [("clip_name", "qwen3.8_27b_minimax_h3_image_pe_w4a8_gptq.safetensors"), ("type", "minimax"), ("device", "default")],
         "loads MiniMax's official prompt enhancer (27B, Local helper)", MI, "text_encoders/qwen3.8_27b_minimax_h3_image_pe_w4a8_gptq.safetensors", "text_encoders"),
    ], [("MODEL", 0, 0), ("CLIP", 1, 0), ("VAE", 2, 0), ("HELPER_CLIP", 3, 0)])
    return nodes + sets


def minimax_local(g, x, y, gets, text, canvas):
    """MiniMax's T2I prompt expansion: the task prompt with the request in it, its system prompt, thinking on, a JSON
    answer whose expanded_caption is the prompt (ComfyUI's template, on the official 27B enhancer)."""
    task, system = g.get("PE_TASK", (x, y)), g.get("PE_SYSTEM", (x, y + 50))
    rep = g.node("StringReplace", (x + 260, y), (380, 180), [("string", ""), ("find", "{input text}"), ("replace", "")],
                 what="puts your request into the task prompt")
    gen = textgen(g, (x + 260, y + 220), (380, 460), "Local: MiniMax's prompt enhancer (thinks, then answers in JSON)", max_length=8192,
                  temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, thinking=True, mtp="auto")
    js = g.node("JsonExtractString", (x + 260, y + 720), (380, 110), [("json_string", ""), ("key", "expanded_caption")], what="takes the caption")
    g.link(task, 0, rep, "string", "STRING")
    g.link(canvas, 0, rep, "replace", "STRING")
    g.link(gets["HELPER_CLIP"], 0, gen, "clip")
    g.link(rep, 0, gen, "prompt", "STRING")
    g.link(system, 0, gen, "system_prompt")
    g.link(gen, 0, js, "json_string", "STRING")
    return [task, system, rep, gen, js], js


def minimax_body(g, x, y0, gets):
    cond = g.node("MiniMaxH3ImageConditioning", (x, y0), (380, 200), [("prompt", ""), ("width", 4096), ("height", 4096)],
                  what="reads the prompt and makes the canvas at your size",
                  sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7},
                           {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"}])
    zero = g.node("ConditioningZeroOut", (x, y0 + 240), (380, 60), [], what="empty negative (never read at CFG 1)")
    ks = ksampler(g, (x + 420, y0), 6, 1.0, "euler", "draws it in 6 steps")
    dec = g.node("VAEDecode", (x + 420, y0 + 340), (380, 60), [], what="latent → pixels (in tiles)")
    g.link(gets["CLIP"], 0, cond, "clip")
    g.link(gets["VAE"], 0, cond, "vae")
    g.link(gets["FINAL_PROMPT"], 0, cond, "prompt", "STRING")
    g.link(gets["WIDTH"], 0, cond, "width", "INT")
    g.link(gets["HEIGHT"], 0, cond, "height", "INT")
    g.link(cond, 0, zero, "conditioning")
    g.link(gets["MODEL"], 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(cond, 1, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    return [cond, zero, ks, dec], dec


MINIMAX_SAMPLES = [
    ("Sea captain", '''Cinematic film still of a retired sea captain in his eighties standing at the window of his cottage on a wild northern coast during a storm, a thick white beard, deep weathered wrinkles, pale blue eyes reflecting the grey sea, a navy wool peacoat with tarnished brass buttons, one hand resting on a brass telescope on the windowsill. Rain streams down the old glass in rivulets, the sea outside is white with foam, and the room is lit by the warm glow of an oil lamp to his left that picks out every hair of his beard and the weave of the wool. Medium close-up on an 85mm lens at f/2, the window frame in soft focus, Kodak Vision3 500T, rich contrast between the cold blue storm light and the warm lamp light, fine film grain, every pore, scar and droplet rendered in sharp detail.'''),
        ("Glassblower", '''Cinematic portrait of a glassblower in her sixties turning a glowing orb of molten glass on a long pipe at dawn in a dusty stone workshop, silver hair tied back, sweat on her temples, her face lit orange by the furnace mouth. Pale blue morning light from a high window cuts through the heat haze, tools and finished glass catch the light on shelves behind her. 85mm lens, shallow depth of field, every strand of hair and fleck of soot sharp, warm fire against cool daylight.'''),
    ("Lone knight", '''Cinematic wide shot of a lone knight in dark weathered armour standing in a field of tall silver pampas grass on a windswept hill at dusk, his hand on the hilt of his katana, a tattered crimson cloth tied at his waist streaming in the wind. A huge pale moon rises behind him over distant mountains, seeds drift through the air and the grass bends in waves. Low angle, 35mm anamorphic lens, muted indigo and silver palette with the crimson accent, every scratch on the armour and every blade of grass visible.'''),
    ("Old lion", '''Wildlife portrait of an old male lion lying on a granite outcrop in the Serengeti at golden hour, his heavy dark mane full of dust and grass seeds, scars across his nose, half-closed amber eyes looking past the camera. Behind him the savannah stretches to a line of acacia trees under towering storm clouds lit orange by the low sun. 400mm telephoto, shallow depth of field, every whisker, hair and crack in the rock in razor-sharp detail, warm gold and slate palette.'''),
    ("Hummingbird", '''Macro photograph of a ruby-throated hummingbird hovering in front of a red trumpet flower in a misty cloud forest, wings frozen mid-beat, iridescent green and crimson feathers catching a soft beam of light, a droplet of nectar on its needle-thin beak. Deep green foliage melts into creamy bokeh with glowing water droplets, a 1/8000 s flash freeze, extreme detail in every feather.'''),
    ("Polar bear", '''Polar bear standing on a broken ice floe in the Arctic under the midnight sun, wet cream-white fur, water dripping from its paws, its breath visible, looking across a field of floating ice toward a distant glacier wall. The low golden sun sits on the horizon in a pastel pink and blue sky, mirror-calm dark water reflects the bear. Wide 35mm lens close to the ice, a vast and lonely scale.'''),
        ("Mesa city", '''Panoramic view at golden hour of a city of white towers built across a chain of flat-topped mesas in an endless red desert, slender bridges spanning the gaps between them, airships moored at the highest spires, long shadows stretching across the canyon floor far below. Extreme wide shot, atmospheric haze layering the distant mesas, warm gold and terracotta palette with cool violet shadows, every window, bridge cable and airship rope in crisp detail.'''),
    ("Jungle temple", '''Ancient stone temple swallowed by the jungle in Cambodia at dawn, giant strangler fig roots pouring over carved faces and doorways, moss and ferns on every stone, morning mist hanging between the trees, a single shaft of sunlight falling on a carved stone face, a monk in a saffron robe walking along the path for scale. Wide 24mm lens, deep focus, emerald and stone palette, intricate carvings in sharp detail.'''),
    ("Space habitat", '''Interior of a vast rotating space habitat, a green cylindrical world curving up and over the viewer, forests, lakes and small white towns on the inner surface, a central light spine glowing like a sun, clouds forming in the middle of the cylinder, tiny trains and boats in the distance. Matte painting, hyper-detailed, awe-inspiring scale, soft atmospheric haze.'''),
]

MINIMAX = {
    "file": ROOT / "minimax-h3-image/Cinematic (MiniMax H3 Image 16 MP).json",
    "prefix": "models/minimax-h3-image/image",
    "megapixels": 16.0, "multiple": 32, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": minimax_loaders, "helper_loader": None, "upscale": False,
    "helper_system": helper_text("dense_caption_helper"),
    "extra_texts": [("PE_TASK", helper_text("minimax_h3_pe_task"), "PE TASK: MiniMax's official task prompt for the Local enhancer"),
                    ("PE_SYSTEM", helper_text("minimax_h3_pe_system"), "PE SYSTEM: MiniMax's official system prompt for the Local enhancer")],
    "local": minimax_local,
    "local_note": "**MiniMax's official prompt enhancer** (27B, fine-tuned from Qwen 3.8) puts your request into MiniMax's task prompt (**PE TASK**), thinks, and answers in JSON; *Extract String* takes the caption",
    "generate": gen_step(T2I_NAMES, """MiniMax H3 Image's diffusion loop, as in ComfyUI's template **MiniMax-H3-Image: Text to Image**:

- *MiniMax H3 Image Conditioning* reads the prompt with Qwen3-VL 32B and makes the canvas at your size (**16 MP** native).
- *KSampler* draws it in **6 steps, CFG 1** (euler, simple): fixed by the CFG-distilled checkpoint. *VAE Decode* works in tiles at this size.""",
                         minimax_body),
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": dict(finish="Spherical 35mm", defocus=0, crop=0),
    "samples": MINIMAX_SAMPLES,
    "sample_note": sample_note("MiniMax H3 Image", "Long and dense, like MiniMax's prompt enhancer writes, with the small textures that show at 16 megapixels."),
    "helper_note": helper_note("**MiniMax's official prompt enhancer** (27B) with MiniMax's own task and system prompts: it thinks first, so allow a minute or two."),
    "prompt": "Cinematic film still: a lighthouse keeper's daughter reading by lamplight while a storm hits the windows",
    "license": "MiniMax H3 Image Community License (free under 1 million USD annual revenue and when you don't offer it as a hosted service; otherwise MiniMax's written permission); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is **My prompt**. With the **PROMPT HELPER** on **Local**, MiniMax's own 27B enhancer writes the long caption.

Text in the image goes in double quotes.""",
    "size_note": """**16 MP** by default: MiniMax H3 Image's native size (5472 × 3072 at 16:9, 4096 × 4096 at 1:1). The model works from about 4 to 20 MP; **4 MP** is much faster for exploring. No upscale step: the image is already print size.""",
    "start_note": """# Cinematic · MiniMax H3 Image (16 MP)

**MiniMax H3 Image**, MiniMax's open image model (there is no H4 yet), drawing **natively at 16 megapixels**, with its Qwen3-VL 32B text encoder and **MiniMax's official 27B prompt enhancer** for the Local helper. The bf16 model is 40 GB, so this is the int8 build (21 GB), the one ComfyUI's template uses. No upscale is needed; the lens and film finish goes on top.

## Read it left to right
1. **CONTROL PANEL**: a ready-made **SAMPLE** or **My prompt**, pickers, size, seed.
2. **① Pick the prompt** → **② Improve the prompt** → **③ Make the image** (6 steps) → **④ Defocus** → **⑤ Film look** → **⑥ Result** (`output/models/minimax-h3-image/`).

A 16 MP image takes about a minute on the RTX 3090 (the first run also loads the 27 GB text encoder).""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **MiniMax-H3-Image: Text to Image** (int8, 6 steps, CFG 1, 16 MP).
- **②**: the template's prompt expansion (task prompt + system prompt + JSON), on the **official 27B enhancer** the model card recommends instead of the template's 9B.""",
    "next_note": """## Next →

- Same idea, other models: **1-create/models/**.
- Edit it: MiniMax's own **Image Edit** template, or **2-edit/edit**.

Results: `output/models/minimax-h3-image/`.""",
}

# ============================================================================
# Krea 2 Turbo (bf16)
# ============================================================================

KR = "Comfy-Org/Krea-2"


def krea_loaders(g, x, y):
    nodes, sets = loaders(g, x, y, [
        ("UNETLoader", [("unet_name", "krea2_turbo_bf16.safetensors"), ("weight_dtype", "default")],
         "loads Krea 2 Turbo at full precision (bf16)", KR, "diffusion_models/krea2_turbo_bf16.safetensors", "diffusion_models"),
        ("CLIPLoader", [("clip_name", "qwen3vl_4b_bf16.safetensors"), ("type", "krea2"), ("device", "default")],
         "loads the text encoder (Qwen3-VL 4B, bf16), also the Local helper", KR, "text_encoders/qwen3vl_4b_bf16.safetensors", "text_encoders"),
        ("VAELoader", [("vae_name", "qwen_image_vae.safetensors")], "loads the VAE", KR, "vae/qwen_image_vae.safetensors", "vae"),
    ], [("MODEL", 0, 0), ("CLIP", 1, 0), ("HELPER_CLIP", 1, 0), ("VAE", 2, 0)])
    return nodes + sets


KREA_SAMPLES = [
    ("Sunflower portrait", '''Medium-format film portrait of a young woman with freckles and copper hair standing in a sunflower field at dusk, wind lifting strands across her face, a loose cream linen shirt, looking calmly into the lens. Soft warm backlight haloing her hair, faded pastel tones, visible Kodak Portra 400 grain, shallow depth of field, intimate and dreamy fine-art photography.'''),
    ("Jazz trumpeter", '''Moody black-and-white photograph of an old jazz trumpeter playing in a smoky basement club, eyes closed, cheeks puffed, sweat glistening on his forehead, the brass bell catching a single spotlight, smoke curling through the beam, the band dissolving into darkness behind him. High-contrast monochrome, deep blacks, Tri-X 400 grain, 1950s jazz record cover aesthetic.'''),
    ("Astronaut chair", '''Surreal cinematic photograph of an astronaut in a worn white spacesuit sitting alone in a green velvet armchair in the middle of a vast salt flat at blue hour, a pink and violet sky, a thin crescent moon, the visor reflecting the horizon. Symmetrical composition, wide 35mm lens, soft pastel palette, quiet melancholy, fine-art editorial.'''),
    ("Fox in fog", '''Fine-art wildlife photograph of a red fox sitting in a misty birch forest at dawn, its orange coat the only warm colour in a world of pale grey trunks and white fog, head turned over its shoulder toward the camera. Minimalist composition with generous negative space, soft diffused light, muted palette, painterly atmosphere.'''),
    ("Heron at sunrise", '''Elegant photograph of a grey heron standing motionless in a still lake at sunrise, its reflection perfect in the glassy water, thin mist rolling across the surface, distant reeds in silhouette. Soft gold and lavender light, the minimalism of a Japanese ink painting, calm and poetic, long lens.'''),
    ("Tiger in water", '''Cinematic close-up of a Bengal tiger wading through shallow jungle water toward the camera, droplets falling from its whiskers, intense amber eyes, sunlight piercing the canopy in hazy shafts behind it. Low angle at water level, rich greens and oranges, crisp detail, powerful and majestic.'''),
    ("Cliff house", '''A lonely white house on top of a dramatic sea cliff at dusk, a single warm window glowing, waves crashing far below in white spray, clouds racing across an indigo sky. Wide landscape photograph, moody and romantic, a cinematic grade of cool blues with one warm light.'''),
    ("Neon alley", '''Rain-soaked back alley in a dense future city at night, narrow and crowded with glowing signs in pink and cyan, steam rising from a ramen shop vent, a lone figure under a transparent umbrella walking away, puddles mirroring the neon. Cinematic 35mm, shallow depth of field, a neo-noir mood, rich saturated colours, film grain. Absolutely no readable text.'''),
    ("Alpine lake", '''Crystal-clear alpine lake at first light surrounded by jagged snow-capped peaks, a small wooden rowing boat moored at a weathered dock in the foreground, low mist on the water, the peaks glowing pink in the alpenglow. Large-format landscape photography, deep focus, pristine detail, serene.'''),
]

KREA = {
    "file": ROOT / "krea-2/Cinematic (Krea 2 Turbo bf16).json",
    "prefix": "models/krea-2/image",
    "megapixels": 2.0, "multiple": 16, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": krea_loaders, "helper_loader": None,
    "helper_system": helper_text("krea2_pe"),
    "local": textgen_local("Local: Krea 2's prompt writer (its own text encoder)", max_length=512, temperature=0.7, top_k=64, top_p=0.95,
                           min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0, mtp="auto"),
    "local_note": "*Generate Text* runs **Krea 2's own text encoder** (Qwen3-VL 4B, bf16) as a writer, with the system prompt of ComfyUI's Krea 2 template (**HELPER INSTRUCTIONS**)",
    "generate": gen_step(T2I_NAMES, """Krea 2 Turbo's diffusion loop, as in ComfyUI's template **Krea 2 Turbo: Text to Image**, at full precision:

- *CLIP Text Encode* reads the prompt (Qwen3-VL 4B, bf16); the negative is zeroed (CFG 1).
- *KSampler* draws it in **8 steps** (euler, simple): Turbo is distilled from Krea's fully post-trained model. *VAE Decode* makes pixels.""",
                         simple_body("EmptyLatentImage", 8, 1.0, "euler")),
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": FINISH,
    "samples": KREA_SAMPLES,
    "sample_note": sample_note("Krea 2", "Krea is the most aesthetic of the set: these lean on art direction, film stocks and fine-art composition."),
    "helper_note": helper_note("Krea 2's own text encoder (Qwen3-VL 4B, bf16) writes the prompt with the system prompt from ComfyUI's Krea 2 template."),
    "upscale_on": True, "seedvr2": SEEDVR2_FP16,
    "upscale_note": upscale_note("2 MP from Krea becomes about 8 MP."),
    "prompt": "Cinematic film still: a lonely diner at 3 a.m., a waitress pouring coffee for a man in a hat",
    "license": "Krea 2 Community License (check it before commercial use: free only under a revenue cap); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is **My prompt**. Krea reads art direction well: the medium (*medium-format film portrait*, *black-and-white photograph*), the mood, the palette.

With the **PROMPT HELPER** on **Local**, a line is enough.""",
    "size_note": """**2 MP** by default (1920 × 1088 at 16:9). Krea 2 Turbo works from 1 to 4 MP (2048 × 2048); 4 MP is about 4× slower.

The bf16 model is 26 GB: a little of it sits in system RAM on the 24 GB card, which costs some speed but no quality.""",
    "start_note": """# Cinematic · Krea 2 Turbo (bf16)

**Krea 2**, Krea's open image model, as **Turbo at full precision**: Krea recommends Turbo for final images (it is distilled from the fully post-trained model; *Raw* is for training). 8 steps, up to 2048 px. Then SeedVR2 7B fp16 and the lens and film finish.

## Read it left to right
1. **CONTROL PANEL**: a ready-made **SAMPLE** or **My prompt**, pickers, size, seed.
2. **① Pick the prompt** → **② Improve the prompt** → **③ Make the image** (8 steps) → **④ Upscale** → **⑤ Defocus** → **⑥ Film look** → **⑦ Result** (`output/models/krea-2/`).

Turbo varies little between seeds: to get a different picture, change the prompt rather than the seed.""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **Krea 2 Turbo: Text to Image**, with the bf16 model and text encoder instead of fp8.
- **②**: the template's prompt refiner and its system prompt, on Krea's own text encoder.""",
    "next_note": """## Next →

- Same idea, other models: **1-create/models/**.
- Krea 2's style LoRAs (dark brush, retro anime, watercolour…) are in ComfyUI's **Krea 2** templates.

Results: `output/models/krea-2/`.""",
}

# ============================================================================
# Ideogram 4.6 Dev (bf16)
# ============================================================================

ID = "ideogram-ai/Ideogram-4.6-dev-Comfy"


def ideogram_loaders(g, x, y):
    nodes, sets = loaders(g, x, y, [
        ("UNETLoader", [("unet_name", "ideogram_4.6_bf16.safetensors"), ("weight_dtype", "default")],
         "loads Ideogram 4.6 Dev at full precision (bf16)", ID, "diffusion_models/ideogram_4.6_bf16.safetensors", "diffusion_models"),
        ("CLIPLoader", [("clip_name", "qwen3vl_8b_bf16.safetensors"), ("type", "ideogram4"), ("device", "default")],
         "loads the text encoder (Qwen3-VL 8B, bf16)", "Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_8b_bf16.safetensors", "text_encoders"),
        ("VAELoader", [("vae_name", "flux2-vae.safetensors")], "loads the VAE (FLUX 2)", ID, "vae/flux2-vae.safetensors", "vae"),
        ("LoraLoader", [("lora_name", "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"), ("strength_model", 0.0), ("strength_clip", 1.0)],
         "Magic Prompt LoRA on the text encoder only (Local helper)", ID, "loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors", "loras"),
    ], [("MODEL", 0, 0), ("CLIP", 1, 0), ("VAE", 2, 0), ("HELPER_CLIP", 3, 1)])
    g.link(nodes[0], 0, nodes[3], "model")
    g.link(nodes[1], 0, nodes[3], "clip")
    return nodes + sets


def ideogram_local(g, x, y, gets, text, canvas):
    """Ideogram 4.6 Magic Prompt: the text encoder with the magic prompt LoRA rewrites the prompt into a caption,
    composed for the canvas shape (its own width/height inputs)."""
    n = g.node("Ideogram46MagicPrompt", (x, y), (420, 380),
               [("prompt", ""), ("seed", 42), ("control_after_generate", "fixed"), ("max_length", 8192), ("temperature", 0.7), ("top_k", 20), ("top_p", 0.8)],
               what="Local: Ideogram's Magic Prompt writes the caption")
    g.link(gets["HELPER_CLIP"], 0, n, "clip")
    g.link(text, 0, n, "prompt", "STRING")
    g.link(gets["WIDTH"], 0, n, "width", "INT")
    g.link(gets["HEIGHT"], 0, n, "height", "INT")
    return [n], n


def ideogram_body(g, x, y0, gets):
    enc = g.node("CLIPTextEncode", (x, y0), (380, 160), [("text", "")], what="reads the caption (no LoRA)")
    latent = g.node("EmptyFlux2LatentImage", (x, y0 + 200), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="the blank canvas at your size")
    sched = g.node("Ideogram4Scheduler", (x, y0 + 370), (380, 210), [("steps", 12), ("width", 1024), ("height", 1024), ("mu", 1.25), ("std", 2.25), ("alpha", 0.25)],
                   what="Ideogram 4.6's 12-step schedule for this size")
    cx = x + 420
    noise = g.node("RandomNoise", (cx, y0), (380, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    guider = g.node("BasicGuider", (cx, y0 + 130), (380, 70), [], what="follows the caption")
    sampler = g.node("KSamplerSelect", (cx, y0 + 240), (380, 60), [("sampler_name", "euler")], what="euler")
    sca = g.node("SamplerCustomAdvanced", (cx, y0 + 340), (380, 140), [], what="draws it")
    dec = g.node("VAEDecode", (cx, y0 + 520), (380, 60), [], what="latent → pixels")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_PROMPT"], 0, enc, "text", "STRING")
    for n in (latent, sched):
        g.link(gets["WIDTH"], 0, n, "width", "INT")
        g.link(gets["HEIGHT"], 0, n, "height", "INT")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    g.link(gets["MODEL"], 0, guider, "model")
    g.link(enc, 0, guider, "conditioning")
    for a, b in ((noise, "noise"), (guider, "guider"), (sampler, "sampler"), (sched, "sigmas"), (latent, "latent_image")):
        g.link(a, 0, sca, b)
    g.link(sca, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    return [enc, latent, sched, noise, guider, sampler, sca, dec], dec


IDEOGRAM_SAMPLES = [
        ("Title card", '''Cinematic film still. A woman in an ochre expedition coat with a leather satchel stands in the left third of the frame on the crest of a dune at dusk, looking toward a colossal stone monolith on the horizon, wind lifting sand off the ridge. A single cold blue light glows from the monolith's doorway. Extreme wide shot, 40mm anamorphic lens, warm amber sky fading to violet, film grain. Across the lower third, the title "THE CARTOGRAPHER" in elegant white serif capitals with wide letter spacing, and below it "every map ends somewhere" in small white italic.'''),
    ("Ballerina", '''Cinematic photograph. A ballerina in a white tutu stands on pointe in the centre of an abandoned theatre stage, arms raised, head tilted up, a single beam of light falling on her through dusty air from a hole in the roof. Rows of empty red velvet seats fade into darkness, peeling gold ornaments on the balconies. Wide symmetrical framing, 35mm lens, deep shadows, a warm spotlight against cold blue ambient light, fine grain.'''),
    ("Blacksmith", '''Cinematic photograph. Close medium shot of a blacksmith in a leather apron hammering a glowing orange blade on an anvil, sparks exploding outward, his forearms smeared with soot, his face lit from below by the forge. A dark workshop with tools hanging on the wall, smoke in the air. 50mm lens, shallow depth of field, fiery orange against deep blue-black shadows.'''),
    ("Raven", '''Dark fantasy photograph. A large raven perches on a weathered gravestone in the right third of the frame, wings half open, beak parted, glossy black feathers with a purple sheen. Fog fills an old churchyard with leaning crosses and a bare tree, a full moon glows through the clouds. Low angle, 85mm lens, silver moonlight, desaturated cold palette.'''),
    ("Red deer", '''Wildlife photograph. A red deer stag stands in the centre of a frosty moor at sunrise, head raised, breath steaming, huge antlers silhouetted against a pale gold sky, frost sparkling on the heather around its legs. Long telephoto lens, shallow depth of field, soft mist in the valley, gold and lavender palette.'''),
    ("Octopus", '''Underwater photograph. A giant Pacific octopus spreads its red arms across the floor of a kelp forest, one eye looking at the camera, every sucker in detail, shafts of green sunlight piercing the water from above, small fish drifting past. Wide-angle lens, deep emerald palette, crisp detail.'''),
        ("Travel poster", '''Vintage travel poster. Two airships drift between floating islands covered in pine forest, waterfalls pouring off their edges into a sea of clouds under a warm afternoon sky. Flat screen-printed style with bold shapes, a limited palette of mustard, terracotta, teal and cream, subtle paper texture. At the top the words "THE SKY ISLES" in large cream Art Deco capitals; at the bottom "DAILY AIRSHIP SERVICE" in smaller teal capitals.'''),
    ("Lighthouse storm", '''Cinematic photograph. A red-and-white lighthouse stands on black rocks in the left third of the frame as a huge wave explodes against it in white spray, its beam cutting through heavy rain at dusk. A dark churning sea, bruised purple clouds, long-lens compression, cold blue palette with the warm lighthouse beam.'''),
    ("Floating islands", '''Matte painting. Floating islands drift above a sea of clouds at sunrise, each covered in pine forest, waterfalls pouring off their edges into mist, a small wooden airship sailing between them, birds flying in formation. Epic wide shot, soft atmospheric perspective, pastel gold and blue palette, highly detailed.'''),
]

IDEOGRAM = {
    "file": ROOT / "ideogram-4.6/Cinematic (Ideogram 4.6 bf16).json",
    "prefix": "models/ideogram-4.6/image",
    "megapixels": 2.0, "multiple": 32, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": ideogram_loaders, "helper_loader": None,
    "helper_system": helper_text("ideogram_helper"),
    "local": ideogram_local,
    "local_note": "**Ideogram 4.6 Magic Prompt** (the text encoder with Ideogram's magic prompt LoRA) rewrites your words into the caption Ideogram was trained on, composed for the canvas shape",
    "generate": gen_step(T2I_NAMES, """Ideogram 4.6's diffusion loop, as in ComfyUI's template **Ideogram 4.6: Text to Image**, at full precision:

- *CLIP Text Encode* reads the caption with Qwen3-VL 8B **without** the LoRA (the LoRA is only for writing).
- *Ideogram 4 Scheduler* gives Ideogram 4.6's **12-step** schedule, shifted for the image size; *Random Noise*, *Basic Guider* and *KSamplerSelect* (euler) go into *SamplerCustomAdvanced*; *VAE Decode* (FLUX 2 VAE) makes pixels.""",
                         ideogram_body),
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": FINISH,
    "samples": IDEOGRAM_SAMPLES,
    "sample_note": sample_note("Ideogram 4.6", "Literal captions that start with the kind of image and place things in the frame; Ideogram's typography is the best here, so two of them carry a title."),
    "helper_note": helper_note("**Ideogram 4.6 Magic Prompt**: the text encoder with Ideogram's magic prompt LoRA writes the caption, composed for your canvas."),
    "upscale_on": True, "seedvr2": SEEDVR2_FP16,
    "upscale_note": upscale_note("2 MP from Ideogram becomes about 8 MP; switch it off for posters where crisp type matters more than detail."),
    "prompt": "Film poster: a jazz festival poster with a saxophone player silhouetted against a huge orange moon, title BLUE HOUR",
    "license": "Ideogram 4.6 Non-Commercial License (non-commercial use only); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is **My prompt**. Start with the kind of image (*Cinematic film still.*, *Film poster.*), say where things are in the frame, and put every text in double quotes.

With the **PROMPT HELPER** on **Local**, Magic Prompt writes the caption.""",
    "size_note": """**2 MP** by default, the template's size; 4 MP still keeps type crisp but is slower.""",
    "start_note": """# Cinematic · Ideogram 4.6 Dev (bf16)

**Ideogram 4.6 Dev**, Ideogram's open image model (9.3B), at **full precision**, with its bf16 Qwen3-VL 8B text encoder and the **Magic Prompt** LoRA as the Local helper. The best typography of the set: titles, posters, signs. Then SeedVR2 7B fp16 and the lens and film finish.

## Read it left to right
1. **CONTROL PANEL**: a ready-made **SAMPLE** or **My prompt**, pickers, size, seed.
2. **① Pick the prompt** → **② Improve the prompt** → **③ Make the image** (12 steps) → **④ Upscale** → **⑤ Defocus** → **⑥ Film look** → **⑦ Result** (`output/models/ideogram-4.6/`).

**Licence: non-commercial use only.**""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **Ideogram 4.6: Text to Image** (12 steps, Ideogram 4 Scheduler mu 1.25, std 2.25, alpha 0.25), with the bf16 model and text encoder instead of int8.
- **②**: the template's Magic Prompt (LoRA on the text encoder only), as the Local helper.""",
    "next_note": """## Next →

- Same idea, other models: **1-create/models/**.
- Edits with Ideogram: ComfyUI's **Ideogram 4.6: Image Edit** template.

Results: `output/models/ideogram-4.6/`.""",
}

# ============================================================================
# LTX-2.5: a still from a short shot
# ============================================================================

LTX_FRAMES = 25     # 8n + 1: about one second at 24 fps


def ltx_body(g, x, y0, gets):
    c1, c2, c3, c4, c5 = (x + 400 * i for i in range(5))
    half_w = g.node("ComfyMathExpression", (c1, y0), (360, 110), [("expression", "a / 2")], what="half width (pass 1)", sockets=MATH1)
    half_h = g.node("ComfyMathExpression", (c1, y0 + 150), (360, 110), [("expression", "a / 2")], what="half height", sockets=MATH1)
    fps = g.node("PrimitiveFloat", (c1, y0 + 300), (360, 80), [("value", 24.0)], what="24 fps")
    pos = g.node("CLIPTextEncode", (c1, y0 + 420), (360, 120), [("text", "")], what="reads the prompt")
    neg = g.node("CLIPTextEncode", (c1, y0 + 580), (360, 120), [("text", "pc game, console game, video game, cartoon, childish, ugly")], what="what to avoid")
    cond = g.node("LTXVConditioning", (c1, y0 + 740), (360, 100), [("frame_rate", 24.0)], what="24 fps")
    g.link(gets["WIDTH"], 0, half_w, "values.a", "INT")
    g.link(gets["HEIGHT"], 0, half_h, "values.a", "INT")
    g.link(gets["LTX_CLIP"], 0, pos, "clip")
    g.link(gets["FINAL_PROMPT"], 0, pos, "text", "STRING")
    g.link(gets["LTX_CLIP"], 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")

    empty = g.node("EmptyLTXVLatentVideo", (c2, y0), (360, 150), [("width", 768), ("height", 512), ("length", LTX_FRAMES), ("batch_size", 1)],
                   what=f"{LTX_FRAMES} empty frames, half size")
    aud = g.node("LTXVEmptyLatentAudio", (c2, y0 + 190), (360, 130), [("frames_number", LTX_FRAMES), ("batch_size", 1)], what="empty sound track")
    cat1 = g.node("LTXVConcatAVLatent", (c2, y0 + 360), (360, 70), [], what="video + sound together")
    guide1 = g.node("LTXVDualCFGGuider", (c2, y0 + 470), (360, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)], what="follows the prompt")
    noise1 = g.node("RandomNoise", (c2, y0 + 640), (360, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    g.link(half_w, 1, empty, "width", "INT")
    g.link(half_h, 1, empty, "height", "INT")
    g.link(gets["LTX_AVAE"], 0, aud, "audio_vae")
    g.link(fps, 0, aud, "frame_rate")
    g.link(empty, 0, cat1, "video_latent")
    g.link(aud, 0, cat1, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, guide1, "model")
    g.link(cond, 0, guide1, "positive")
    g.link(cond, 1, guide1, "negative")
    g.link(gets["SEED"], 0, noise1, "noise_seed", "INT")

    samp1 = g.node("KSamplerSelect", (c3, y0), (360, 60), [("sampler_name", "euler_ancestral")], what="euler ancestral")
    sig1 = g.node("ManualSigmas", (c3, y0 + 100), (360, 100), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], what="pass 1: 8 steps")
    sca1 = g.node("SamplerCustomAdvanced", (c3, y0 + 240), (360, 140), [], what="pass 1, half size")
    sep1 = g.node("LTXVSeparateAVLatent", (c3, y0 + 420), (360, 70), [], what="video and sound apart")
    ups = g.node("LTXVLatentUpsampler", (c3, y0 + 530), (360, 100), [], what="2× bigger, in latent space")
    for a, b in ((noise1, "noise"), (guide1, "guider"), (samp1, "sampler"), (sig1, "sigmas"), (cat1, "latent_image")):
        g.link(a, 0, sca1, b)
    g.link(sca1, 0, sep1, "av_latent")
    g.link(sep1, 0, ups, "samples")
    g.link(gets["LTX_UPSCALER"], 0, ups, "upscale_model")
    g.link(gets["LTX_VVAE"], 0, ups, "vae")

    cat2 = g.node("LTXVConcatAVLatent", (c4, y0), (360, 70), [], what="video + sound together")
    guide2 = g.node("LTXVDualCFGGuider", (c4, y0 + 110), (360, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)], what="follows the prompt")
    noise2 = g.node("RandomNoise", (c4, y0 + 280), (360, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="refine noise")
    samp2 = g.node("KSamplerSelect", (c4, y0 + 410), (360, 60), [("sampler_name", "euler_ancestral")], what="euler ancestral")
    sig2 = g.node("ManualSigmas", (c4, y0 + 510), (360, 100), [("sigmas", "0.85, 0.7250, 0.4219, 0.0")], what="pass 2: 3 refine steps")
    sca2 = g.node("SamplerCustomAdvanced", (c4, y0 + 650), (360, 140), [], what="pass 2, full size")
    g.link(ups, 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, guide2, "model")
    g.link(cond, 0, guide2, "positive")
    g.link(cond, 1, guide2, "negative")
    for a, b in ((noise2, "noise"), (guide2, "guider"), (samp2, "sampler"), (sig2, "sigmas"), (cat2, "latent_image")):
        g.link(a, 0, sca2, b)

    sep2 = g.node("LTXVSeparateAVLatent", (c5, y0), (360, 70), [], what="video and sound apart")
    vdec = g.node("VAEDecodeTiled", (c5, y0 + 110), (360, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 16)],
                  what="the frames (tiled)")
    sheet = g.node("PreviewImage", (c5, y0 + 300), (360, 300), [], what="every frame of the shot: pick one for FRAME")
    pick = g.node("ImageFromBatch", (c5, y0 + 640), (360, 110), [("batch_index", 12), ("length", 1)], what="keeps frame FRAME")
    g.link(sca2, 0, sep2, "av_latent")
    g.link(sep2, 0, vdec, "samples")
    g.link(gets["LTX_VVAE"], 0, vdec, "vae")
    g.link(vdec, 0, sheet, "images")
    g.link(vdec, 0, pick, "image")
    g.link(gets["FRAME"], 0, pick, "batch_index", "INT")
    return [half_w, half_h, fps, pos, neg, cond, empty, aud, cat1, guide1, noise1, samp1, sig1, sca1, sep1, ups,
            cat2, guide2, noise2, samp2, sig2, sca2, sep2, vdec, sheet, pick], pick


def ltx_still_loaders(g, x, y):
    return ltx_loaders(g, x, y)


LTX_SAMPLES = [
    ("Window smoker", '''A cinematic medium close-up of a woman in her thirties in a 1960s apartment, leaning by an open window at dusk and smoking a cigarette, her dark hair pinned up, a pale green dress, eyes looking out over the rooftops. Smoke drifts slowly out of the window and the sheer curtain stirs in the breeze. The camera is locked off, 50mm lens, shallow depth of field. Warm last light on her face, the city cool blue behind her, soft film grain. Distant church bells and swallows.'''),
    ("Old fisherman", '''A static cinematic close-up of an old fisherman with a white beard and a grey wool cap on a wooden boat at dawn, looking toward the horizon, blinking slowly as the wind moves his beard, the boat rocking gently. The camera is locked off on a tripod, 85mm lens, the sea behind him a soft blue blur. Cold dawn light with a warm edge of sunrise on his face, fine grain. Waves lapping against the hull, gulls in the distance.'''),
        ("Rain stranger", '''A cinematic static wide shot of a stranger in a long coat and wide-brimmed hat standing under a single lantern in a narrow rain-soaked alley at night, lighting a match, the small flame glowing on his face. Heavy rain falls through the cone of light and ripples spread across the puddles. Locked-off camera, 35mm anamorphic lens, oval bokeh, red lantern reflections on the wet stones, teal and amber night grade. Rain hiss and distant thunder.'''),
    ("Wolf in snow", '''A cinematic close-up of a grey wolf standing still in a snowstorm at blue hour, looking into the lens, snowflakes settling on its thick fur, its breath steaming slowly. The camera is locked off, 200mm telephoto, the pine forest behind dissolving into swirling snow. Cold blue palette with a faint warm rim light along its back. The wind howls softly.'''),
    ("Snowy owl", '''A static close-up of a snowy owl perched on a frosted fence post in a winter field at dawn, slowly turning its head toward the camera, yellow eyes blinking, white feathers stirring in the breeze. Locked-off camera, 300mm lens, a creamy background of snow and fog, soft pink dawn light. Quiet wind.'''),
    ("Black horse", '''A cinematic medium shot of a black horse standing in a misty meadow at sunrise, its mane moving gently in the wind, breath steaming, one ear flicking. The camera is locked off, 85mm lens, golden backlight glowing through the mist and outlining the horse. Warm amber and soft green palette, fine grain. Birdsong and a soft snort.'''),
        ("Lantern bridge", '''A static wide shot of a long rope bridge across a misty gorge at blue hour, a line of travellers carrying paper lanterns crossing slowly, the lanterns swaying, mist drifting up from the river far below. Locked-off camera, 28mm lens, deep focus, warm glowing lanterns against cold blue mist, Kodak 500T look. Wind and creaking ropes.'''),
    ("Desert caravan", '''A cinematic extreme wide shot of a camel caravan crossing the crest of a giant sand dune at sunset, tiny silhouettes against a glowing orange sky, the wind lifting a thin veil of sand off the ridge. The camera holds still on a tripod, long-lens compression, layered dunes fading into haze. Warm gold and deep shadow palette. Wind across the sand.'''),
    ("Redwood stream", '''A static shot of a mossy stream in an ancient redwood forest in the morning, sunbeams falling through mist between the giant trunks, water flowing gently over smooth stones, ferns swaying slightly. Locked-off camera, 24mm lens, deep focus, emerald and gold palette. Running water and birdsong.'''),
]

LTX = {
    "file": ROOT / "ltx-2.5-still/Cinematic still (LTX-2.5).json",
    "prefix": "models/ltx-2.5-still/still",
    "megapixels": 2.0, "multiple": 64, "aspect": "16:9 (Widescreen)", "helper": "Off",
    "loaders": ltx_still_loaders,
    "helper_loader": partial(helper_loader, name=F3_UPSAMPLER),
    "helper_system": helper_text("ltx_still_helper"),
    "local_note": "*Generate Text* runs FLUX 3's prompt upsampler (Qwen 3.5 9B, bf16), told by **HELPER INSTRUCTIONS** to write an LTX shot that holds still like a film frame",
    "generate": gen_step(("FINAL_PROMPT", "WIDTH", "HEIGHT", "SEED", "FRAME", "LTX_MODEL", "LTX_CLIP", "LTX_VVAE", "LTX_AVAE", "LTX_UPSCALER"),
                         f"""**LTX-2.5** is a video model, so it renders a short **shot** ({LTX_FRAMES} frames, about a second) and one frame is kept: real motion, light and lens behaviour, frozen. The recipe of ComfyUI's template **LTX-2.5: Text to Video**:

- Pass 1: **8 steps** at half size (video and sound together, as the model needs). *LTX Latent Upsampler* doubles it **in latent space**; pass 2: **3 refine steps** at full size (up to 1920 × 1088).
- *VAE Decode (Tiled)* makes the frames; *Preview Image* shows them all; *Image From Batch* keeps frame **FRAME**.""",
                         ltx_body),
    "generate_title": "Shoot the shot, keep a frame",
    "extra_rows": [("Which frame", f"""**FRAME** picks the frame of the shot to keep, from **0** (the first) to **{LTX_FRAMES - 1}** (the last). **12**, the middle, is the default.

All frames show in **③ → Preview Image**: click through them, then type the number of the best one here and Run again (SEED **fixed**: only the end re-runs).""", 300,
                    [("FRAME", "PrimitiveInt", 100, [("value", 12), ("control_after_generate", "fixed")], f"which frame to keep, 0 … {LTX_FRAMES - 1}", None)])],
    "pickers": PICKERS, "picker_note": PICKER_NOTE, "finish": FINISH,
    "samples": LTX_SAMPLES,
    "sample_note": sample_note("LTX-2.5", "Written as shots that hold still: a locked-off camera, only small motion (breath, smoke, rain), the light and a line of sound."),
    "helper_note": helper_note("FLUX 3's prompt upsampler (Qwen 3.5 9B, bf16) with instructions for an LTX shot that holds still like a photograph."),
    "upscale_on": True, "seedvr2": SEEDVR2_FP16,
    "upscale_note": upscale_note("The 1920 × 1088 frame becomes 3840 × 2176 (4K) and loses the softness of video."),
    "prompt": "Cinematic shot: a boxer sitting in the corner between rounds, sweat dripping, trainer whispering in his ear",
    "license": "LTX-2 Community License (Lightricks; check the model card before commercial use: free below a revenue threshold); " + FINISH_LICENSES + ".",
    "prompt_note": """**MY PROMPT** is used when **SAMPLE** is **My prompt**. Describe a **held moment**, not action: who, where, a little motion (breath, smoke, wind), a still camera, the light.

With the **PROMPT HELPER** on **Local**, a line is enough.""",
    "size_note": """**2 MP at 16:9** by default: 1920 × 1088, the most LTX-2.5 renders well. Pass 1 runs at half that (960 × 544). Sizes are multiples of 64 so both passes fit the model.""",
    "start_note": f"""# Cinematic still · LTX-2.5

**LTX-2.5** makes video, not images, so this workflow **shoots a one-second shot and keeps one frame**: a still with the motion, light and lens of a real camera. It uses LTX-2.5's own two-pass recipe up to **1920 × 1088**, then **SeedVR2 7B fp16** to 4K and the lens and film finish.

## Read it left to right
1. **CONTROL PANEL**: a ready-made **SAMPLE** or **My prompt**, **FRAME**, pickers, size, seed.
2. **① Pick the prompt** → **② Improve the prompt** → **③ Shoot the shot, keep a frame** → **④ Upscale** → **⑤ Defocus** → **⑥ Film look** → **⑦ Result** (`output/models/ltx-2.5-still/`).

## A good routine
1. Run; look at all {LTX_FRAMES} frames in **③ → Preview Image**.
2. SEED **fixed**, set **FRAME** to the best one, Run: only the end runs again.""",
    "built_note": """## How this was built

- **③**: ComfyUI's template **LTX-2.5: Text to Video** (distilled int8, the template's own model): 8 + 3 steps with the 2× latent upscaler, cut to 25 frames at 2 MP, plus *Image From Batch*.
- **②**: FLUX 3's prompt upsampler with still-shot instructions (`tools/wf/prompts/ltx_still_helper.txt`).""",
    "next_note": """## Next →

- The full clip with sound: **4-video/image-to-video** (start from this still).
- Same idea, other models: **1-create/models/**.

Results: `output/models/ltx-2.5-still/`.""",
}


def build():
    return []       # these live in 1-create/cinematic now (specs/cinematic.py), one block each
