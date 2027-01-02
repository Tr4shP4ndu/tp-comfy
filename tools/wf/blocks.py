"""Shared house blocks: the loaders, the prompt helper (Off / Local / Qwen) with prompt pickers, the SeedVR2 upscaler,
the lens and film finish (Depth Pro 2 → Realistic Bokeh → ER VFX lens, glow, flare, grain → cinema crop), the control
panel, and the left → right image layout used by 1-create.

Layout (layout units, before Graph.spread):
    START HERE | CONTROL PANEL | FINISH PANEL | ① Prompt | ② Make | ③ Upscale | ④ Defocus | ⑤ Film look | … | Result | Next →
    ─────────────── below: models loaded once, the long texts and libraries (nothing to change) ───────────────
"""
import json
from pathlib import Path

import wf
from wf import G_HOOD, G_RESULT, G_STEP, SAVE_AS, Graph, hf, size_table

HERE = Path(__file__).resolve().parent

G_PANEL = G_STEP        # the control panel: blue
G_FLOW = "#2e6b6b"      # the steps ① ② ③: teal
GAP = 260               # between groups, left → right and top → bottom
NUM = "①②③④⑤⑥⑦⑧⑨"

FLUX3_REPO = "black-forest-labs/flux-3-image-klein-comfy"
FLUX3_UNET = "flux3-image-klein-bf16.safetensors"
FLUX3_CLIP = "qwen3vl_4b_bf16.safetensors"
FLUX3_VAE = "flux2-vae.safetensors"
FLUX3_STEPS, FLUX3_SAMPLER = 15, "er_sde"
UPSAMPLER = "qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors"
# The system prompt of the official FLUX 3 Klein templates' prompt upsampler (ComfyUI workflow templates)
UPSAMPLER_SYSTEM = (HERE / "prompts" / "flux3_upsampler.txt").read_text().strip()
HELPER_MODES = ["Off", "Local", "Qwen"]
# PROMPT HELPER = Qwen: the general Qwen 3.5 9B (bf16; the same file as MOSS-Image's text encoder), told by HELPER INSTRUCTIONS.
# Everything runs on the GPU: no API nodes, so ComfyUI never asks for a comfy.org sign-in.
QWEN_HELPER, QWEN_HELPER_REPO = "qwen3.5_9b_bf16.safetensors", "Comfy-Org/MOSS-Image"

ANIMA_REPO = "circlestone-labs/Anima"
QWEN21_REPO = "Comfy-Org/Qwen-Image-2.1"
QWEN21_TURBO_LORA = "qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"  # Turbo = the full model + this LoRA

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def str_sockets(n):
    """StringFormat's autogrow inputs: n used ones (a, b, …) and the empty one after them."""
    return ([{"name": f"values.{c}", "type": "*", "shape": 7, "label": c} for c in LETTERS[:n]]
            + [{"name": f"values.{LETTERS[n]}", "type": "*", "label": LETTERS[n]}])


def math_sockets(n):
    """Math Expression's autogrow inputs: n used ones and the empty one after them."""
    return ([{"name": f"values.{c}", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": c} for c in LETTERS[:n]]
            + [{"name": f"values.{LETTERS[n]}", "type": "FLOAT,INT,BOOLEAN", "label": LETTERS[n]}])


STR1, STR3, MATH1 = str_sockets(1), str_sockets(3), math_sockets(1)


def combo(choices, default=0):
    """CustomCombo widgets: the choice, its index, the options and one empty option to type a new one into."""
    return ([("choice", choices[default]), ("index", default)] + [(f"option{i + 1}", c) for i, c in enumerate(choices)]
            + [(f"option{len(choices) + 1}", "")])


def defaults(type_, **over):
    """Every widget of a node in order with the server's defaults, overridden by keyword (for nodes with many widgets)."""
    out = []
    for section in ("required", "optional"):
        for name, spec in wf.OBJECT_INFO[type_]["input"].get(section, {}).items():
            t, opts = spec[0], (spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {})
            if opts.get("forceInput"):
                continue
            if isinstance(t, list):
                val = opts.get("default", t[0])
            elif t in ("INT", "FLOAT", "STRING", "BOOLEAN"):
                val = opts.get("default", {"INT": 0, "FLOAT": 0.0, "STRING": "", "BOOLEAN": False}[t])
            elif t == "COMBO":
                val = opts.get("default", (opts.get("options") or [None])[0])
            else:
                continue
            out.append((name, over.pop(name, val)))
    assert not over, f"{type_} has no widgets {list(over)}"
    return out


def flow_note(g, x, y, w, text, h=220, title="What happens here"):
    return g.note((x, y), (w, h), text, title=title)


# ============================================================================
# Loaders (the row below): each ends in named Sets the steps read
# ============================================================================

def flux3_loaders(g, x, y):
    """FLUX 3 Klein: Set MODEL, CLIP, VAE."""
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", FLUX3_UNET), ("weight_dtype", "default")],
                  what="loads FLUX 3 Klein, the model that draws", models=hf(FLUX3_REPO, f"diffusion_models/{FLUX3_UNET}", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 140), (440, 110), [("clip_name", FLUX3_CLIP), ("type", "flux3"), ("device", "default")],
                  what="loads the text encoder that reads your prompt", models=hf(FLUX3_REPO, f"text_encoders/{FLUX3_CLIP}", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 300), (440, 60), [("vae_name", FLUX3_VAE)],
                 what="loads the VAE (latent ↔ pixels)", models=hf(FLUX3_REPO, f"vae/{FLUX3_VAE}", "vae"))
    sets = [g.set_("MODEL", unet, 0, (x + 470, y + 10)), g.set_("CLIP", clip, 0, (x + 470, y + 150)), g.set_("VAE", vae, 0, (x + 470, y + 310))]
    return [unet, clip, vae] + sets


def anima_loaders(g, x, y):
    """Anima Base v1 (+ its turbo LoRA): Set MODEL_BEST, MODEL_FAST, CLIP, VAE."""
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "anima-base-v1.0.safetensors"), ("weight_dtype", "default")],
                  what="loads Anima Base v1, the anime model",
                  models=hf(ANIMA_REPO, "split_files/diffusion_models/anima-base-v1.0.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (x, y + 140), (440, 110), [("lora_name", "anima-turbo-lora-v0.2.safetensors"), ("strength_model", 1.0)],
                  what="adds the turbo LoRA (QUALITY Fast: 8 steps)",
                  models=hf("circlestone-labs/Anima-Official-LoRAs", "anima-turbo-lora-v0.2.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, y + 300), (440, 110), [("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default")],
                  what="loads the text encoder (Qwen 3 0.6B)", models=hf(ANIMA_REPO, "split_files/text_encoders/qwen_3_06b_base.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 460), (440, 60), [("vae_name", "qwen_image_vae.safetensors")],
                 what="loads the VAE (latent ↔ pixels)", models=hf(ANIMA_REPO, "split_files/vae/qwen_image_vae.safetensors", "vae"))
    g.link(unet, 0, lora, "model")
    return [unet, lora, clip, vae, g.set_("MODEL_BEST", unet, 0, (x + 470, y + 10)), g.set_("MODEL_FAST", lora, 0, (x + 470, y + 150)),
            g.set_("CLIP", clip, 0, (x + 470, y + 310)), g.set_("VAE", vae, 0, (x + 470, y + 470))]


QWEN21_FULL = "qwen_image_2.1_bf16.safetensors"


def qwen21_loaders(g, x, y, why="CUTOUT on only", full=False):
    """Qwen Image 2.1 (bf16). full=False adds the official Turbo LoRA (8 steps, native transparency): the same picture
    as the separate 14 GB Turbo model (tested: 2/255 apart), from one model file. full=True: the full model alone
    (25 steps, the most faithful edits). Set QWEN_MODEL, QWEN_CLIP, QWEN_VAE."""
    label = "Qwen Image 2.1" if full else "Qwen Image 2.1 (Turbo with the LoRA below)"
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", QWEN21_FULL), ("weight_dtype", "default")],
                  what=f"loads {label} ({why})", models=hf(QWEN21_REPO, f"diffusion_models/{QWEN21_FULL}", "diffusion_models"))
    nodes, src, dy = [unet], unet, 140
    if not full:
        lora = g.node("LoraLoaderModelOnly", (x, y + dy), (440, 90), [("lora_name", QWEN21_TURBO_LORA), ("strength_model", 1.0)],
                      what="adds the Turbo LoRA (8 steps)", models=hf(QWEN21_REPO, f"loras/{QWEN21_TURBO_LORA}", "loras"))
        g.link(unet, 0, lora, "model")
        nodes, src, dy = nodes + [lora], lora, dy + 140
    cache = g.node("QwenImage21Cache", (x, y + dy), (440, 90), [("device", "auto"), ("dtype", "default")], what="speeds up Qwen Image 2.1")
    clip = g.node("CLIPLoader", (x, y + dy + 140), (440, 110), [("clip_name", "qwen3vl_8b_bf16.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  what="loads Qwen Image 2.1's text encoder (Qwen3-VL 8B)",
                  models=hf(QWEN21_REPO, "text_encoders/qwen3vl_8b_bf16.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + dy + 300), (440, 60), [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")],
                 what="loads Qwen Image 2.1's VAE (it has an alpha channel)", models=hf(QWEN21_REPO, "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"))
    g.link(src, 0, cache, "model")
    return nodes + [cache, clip, vae, g.set_("QWEN_MODEL", cache, 0, (x + 470, y + dy + 10)), g.set_("QWEN_CLIP", clip, 0, (x + 470, y + dy + 150)),
                    g.set_("QWEN_VAE", vae, 0, (x + 470, y + dy + 310))]


def helper_loader(g, x, y, name=UPSAMPLER):
    """The local prompt helper: FLUX 3's prompt upsampler (Qwen 3.5 9B). Set HELPER_CLIP."""
    clip = g.node("CLIPLoader", (x, y), (440, 110), [("clip_name", name), ("type", "flux3"), ("device", "default")],
                  what="loads the prompt helper (Qwen 3.5 9B, Local mode only)", models=hf(FLUX3_REPO, f"text_encoders/{name}", "text_encoders"))
    return [clip, g.set_("HELPER_CLIP", clip, 0, (x + 470, y + 10))] + qwen_loader(g, x, y + 170)


def qwen_loader(g, x, y):
    """PROMPT HELPER = Qwen: the general Qwen 3.5 9B (bf16). Set QWEN_HELPER_CLIP."""
    clip = g.node("CLIPLoader", (x, y), (440, 110), [("clip_name", QWEN_HELPER), ("type", "stable_diffusion"), ("device", "default")],
                  what="loads Qwen 3.5 9B (bf16), the Qwen helper", models=hf(QWEN_HELPER_REPO, f"text_encoders/{QWEN_HELPER}", "text_encoders"))
    return [clip, g.set_("QWEN_HELPER_CLIP", clip, 0, (x + 470, y + 10))]


def qwen_writer(g, pos, size, what, image=False):
    """Generate Text on Qwen 3.5 9B with Qwen's recommended non-thinking settings (temperature 0.7, top-p 0.8, top-k 20,
    presence penalty 1.5)."""
    return textgen(g, pos, size, what, max_length=4096, temperature=0.7, top_k=20, top_p=0.8, min_p=0.0, repetition_penalty=1.0,
                   presence_penalty=1.5, mtp="auto", image=image)


def seedvr2_loaders(g, x, y, name="seedvr2_7b_fp16.safetensors"):
    """SeedVR2 7B, the upscaler: Set SEEDVR2_MODEL, SEEDVR2_VAE."""
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", name), ("weight_dtype", "default")],
                  what="loads SeedVR2 7B, the upscaler (UPSCALE on only)",
                  models=hf("Comfy-Org/SeedVR2", f"diffusion_models/{name}", "diffusion_models"))
    vae = g.node("VAELoader", (x, y + 140), (440, 60), [("vae_name", "seedvr2_ema_vae_fp16.safetensors")],
                 what="loads SeedVR2's VAE", models=hf("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae"))
    return [unet, vae, g.set_("SEEDVR2_MODEL", unet, 0, (x + 470, y + 10)), g.set_("SEEDVR2_VAE", vae, 0, (x + 470, y + 150))]


def depth_loader(g, x, y):
    """Depth Pro 2 (Apple) and BiRefNet, for the defocus: Set DEPTH_MODEL, SUBJECT_MODEL. Depth Pro 2's node pack
    downloads its weights on first use."""
    m = g.node("DepthPro2Loader", (x, y), (440, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
               what="loads Depth Pro 2, how far away everything is (DEFOCUS only)")
    b = g.node("LoadBackgroundRemovalModel", (x, y + 180), (440, 60), [("bg_removal_name", "birefnet_v2_dis5k_bf16.safetensors")],
               what="loads BiRefNet v2, finds the main subject (FOCUS Main subject)",
               models=hf("Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal"))
    return [m, b, g.set_("DEPTH_MODEL", m, 0, (x + 470, y + 10)), g.set_("SUBJECT_MODEL", b, 0, (x + 470, y + 190))]


# ============================================================================
# Picker libraries shared by several stages: `KEY · Name:: words` lines in PROMPT LIBRARY
# ============================================================================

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

CAMERA_MOVES = [
    ("Slow push-in", "The camera slowly pushes in towards the subject, steady and smooth, the background drifting out of focus."),
    ("Dolly out", "The camera slowly dollies back, revealing more of the place around the subject."),
    ("Tracking", "The camera tracks alongside the subject at walking pace, keeping them framed."),
    ("Orbit", "The camera slowly orbits around the subject, the background sliding past behind them."),
    ("Pan", "The camera pans slowly across the scene, following the action."),
    ("Tilt-up reveal", "The camera starts low and tilts up, revealing the scene."),
    ("Crane up", "The camera cranes up and away, rising above the scene."),
    ("Handheld", "Handheld camera, subtle natural shake and breathing, documentary feel."),
    ("Locked-off", "Static locked-off camera on a tripod; only the scene moves."),
    ("Drone flyover", "Aerial drone shot gliding forward over the scene."),
    ("None", ""),
]


def library_text(pickers):
    """PROMPT LIBRARY text from [(KEY, [(name, words)], default)]."""
    return "\n".join(f"{k.replace('_', ' ')} · {name}:: {words}" for k, opts, _ in pickers for name, words in opts)


def picker_rows(title, note, pickers):
    return [(title, note, max(420, 170 * len(pickers)),
             [(k, "CustomCombo", 110, combo([n for n, _ in opts], d), "adds its words to the prompt", None) for k, opts, d in pickers])]


def helper_text(name):
    """The helper instructions in prompts/<name>.txt."""
    return (HERE / "prompts" / f"{name}.txt").read_text().strip()


def helper_row(example, default="Local"):
    """The control-panel row of the prompt helper. example: what to type, and what the helper does with it."""
    return ("Let it write the prompt", f"""**PROMPT HELPER** turns a short idea into the precise prompt this model understands. {example}

- **Off**: your words go to the model as typed.
- **Local** (free, private): a Qwen 3.5 9B language model on this GPU (FLUX 3's prompt upsampler), about 5 seconds.
- **Qwen** (free, private): **Qwen 3.5 9B**, a general language model on this GPU, told by **HELPER INSTRUCTIONS** (bottom row). It follows the instructions closely and also reads any picture the helper sees. No sign-in.

What it's told is **HELPER INSTRUCTIONS** (bottom row): edit it to change its style. Its result shows in **① → Preview as Text**; to keep it exactly, paste it into the prompt and set the helper **Off**.""", 640,
            [("PROMPT_HELPER", "CustomCombo", 110, combo(HELPER_MODES, HELPER_MODES.index(default)), "Off, Local or Qwen (both free, on this GPU)", [("PROMPT_HELPER", 1)])])


# ============================================================================
# ① Improve the prompt: PROMPT (+ pickers) → Off / Local / Qwen → FINAL_PROMPT
# ============================================================================

def textgen(g, pos, size, what, max_length=3584, temperature=1.0, top_k=1, top_p=0.95, min_p=0.0, repetition_penalty=1.05,
            presence_penalty=1.5, seed=0, thinking=False, mtp="off", image=False):
    """Generate Text (TextGenerateV2): a language model loaded as a CLIP writes text. The defaults are FLUX 3's prompt
    upsampler settings from ComfyUI's FLUX 3 Klein template; the system prompt is a socket (link system_prompt).
    image=True: a picture goes into images.image1 (the frontend then adds images.image2, so the sockets must list it)."""
    return g.node("TextGenerateV2", pos, size,
                  [("prompt", ""), ("max_length", max_length), ("sampling_mode", "on"), ("sampling_mode.temperature", temperature),
                   ("sampling_mode.top_k", top_k), ("sampling_mode.top_p", top_p), ("sampling_mode.min_p", min_p),
                   ("sampling_mode.repetition_penalty", repetition_penalty), ("sampling_mode.presence_penalty", presence_penalty),
                   ("sampling_mode.seed", seed), ("thinking", thinking), ("use_default_template", True), ("mtp", mtp)], what=what,
                  sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}]
                  + ([{"name": "images.image2", "type": "IMAGE", "shape": 7, "label": "image2"}] if image else [])
                  + [{"name": "videos.video1", "type": "IMAGE", "shape": 7, "label": "video1"},
                     {"name": "audios.audio1", "type": "AUDIO", "shape": 7, "label": "audio1"},
                     {"name": "system_prompt", "type": "STRING", "shape": 7}, {"name": "model_state", "type": "MODEL_STATE", "shape": 7}])


LOCAL_NOTE = "*Generate Text* runs a 9B language model (Qwen 3.5, FLUX 3's prompt upsampler) on this GPU, told what to write by **HELPER INSTRUCTIONS** (bottom row)"


def prompt_step(g, x, y, pickers=(), title="① Improve the prompt", image=None, canvas=True, prompt="PROMPT", out="FINAL_PROMPT", what_for="the image",
                stack=None, stack_when=None, local=None, local_note=LOCAL_NOTE, instructions="HELPER_INSTRUCTIONS", off=None, lead=None, note=None):
    """Reads PROMPT, PROMPT_HELPER, WIDTH, HEIGHT, HELPER_CLIP, HELPER_INSTRUCTIONS (+ each picker and PROMPT_LIBRARY);
    sets FINAL_PROMPT. Each picker (SHOT, LENS, LOOK, …) adds the words of its line in PROMPT LIBRARY (`KEY · Name:: words`).
    The switches are lazy: with the helper Off neither language model runs, and only the picked one runs otherwise.
    image: a Set name whose picture the helper also sees (the start frame, the image to edit, the references).
    canvas=False leaves out the TARGET CANVAS line (WIDTH/HEIGHT are not read). prompt/out rename PROMPT/FINAL_PROMPT.
    stack=(top, bottom): two Set names stacked into one picture for the helper to see (instead of image); with
    stack_when (a BOOLEAN Set) the helper sees the stack only when it is on, else just image.
    local(g, x, y, gets, text, canvas) → (nodes, node whose output 0 is the rewritten prompt): a model's own prompt
    enhancer in place of the default Generate Text (text: the prompt without the canvas line; canvas: with it);
    local_note describes it in the step's note.
    instructions: the Set with what the helper is told. off: a Set whose text is used with the helper Off (instead of prompt).
    lead=(Set name, "… {a} … {b}"): one value told to the helper before the prompt ({b}), in place of the canvas line.
    note replaces the step's note."""
    labels = ", ".join(f"**{k.replace('_', ' ')}**" for k in pickers)
    y0 = y + 270
    canvas = canvas and not lead
    names = ([prompt, "PROMPT_HELPER"] + ([off] if off else []) + ([lead[0]] if lead else []) + (["WIDTH", "HEIGHT"] if canvas else []) + ([image] if image else [])
             + [n for n in (stack or ()) if n != image] + ([stack_when] if stack_when else [])
             + ["HELPER_CLIP", "QWEN_HELPER_CLIP", instructions]
             + list(pickers) + (["PROMPT_LIBRARY"] if pickers else []))
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
    members = list(gets.values())

    bx = x + 270
    text_src = gets[prompt]
    by = y0
    if pickers:
        words = []
        for k in pickers:
            # the name is escaped first: a name with brackets, like "Attack (strike)", is otherwise read as a regex group and
            # never matches its line (the preset's words were silently left out)
            esc = g.node("RegexReplace", (bx, by), (340, 250), [("string", ""), ("regex_pattern", r"[\\^$.|?*+()\[\]{}]"), ("replace", r"\\\g<0>"),
                                                              ("case_insensitive", True), ("multiline", False), ("dotall", False), ("count", 0)],
                         what=f"the {k.replace('_', ' ')} name, brackets escaped")
            fmt = g.node("StringFormat", (bx + 370, by), (340, 130), [("f_string", f"^{k.replace('_', ' ')} · {{a}}::[ \\t]*(.*)$")],
                         what=f"finds the {k.replace('_', ' ')} line", sockets=STR1)
            rx = g.node("RegexExtract", (bx + 370, by + 170), (340, 230),
                        [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", True), ("multiline", True),
                         ("dotall", False), ("group_index", 1)], what=f"takes its words")
            g.link(gets[k], 0, esc, "string", "STRING")
            g.link(esc, 0, fmt, "values.a")
            g.link(gets["PROMPT_LIBRARY"], 0, rx, "string", "STRING")
            g.link(fmt, 0, rx, "regex_pattern", "STRING")
            members += [esc, fmt, rx]
            words.append(rx)
            by += 450
        join = g.node("StringFormat", (bx, by), (340, 150), [("f_string", " ".join("{%s}" % c for c in LETTERS[:len(words) + 1]))],
                      what="your prompt + the picked words", sockets=str_sockets(len(words) + 1))
        g.link(gets[prompt], 0, join, "values.a")
        for i, rx in enumerate(words):
            g.link(rx, 0, join, f"values.{LETTERS[i + 1]}")
        members.append(join)
        text_src = join
        cx_canvas = bx + 370
    else:
        cx_canvas = bx
    if canvas:
        canvas = g.node("StringFormat", (cx_canvas, by), (340, 150), [("f_string", "TARGET CANVAS: {a}:{b}\n\n{c}")],
                        what="tells the helper the canvas shape", sockets=STR3)
        g.link(gets["WIDTH"], 0, canvas, "values.a")
        g.link(gets["HEIGHT"], 0, canvas, "values.b")
        g.link(text_src, 0, canvas, "values.c")
        members.append(canvas)
    elif lead:
        canvas = g.node("StringFormat", (cx_canvas, by), (340, 150), [("f_string", lead[1])], what=f"tells the helper the {lead[0].lower()}", sockets=str_sockets(2))
        g.link(gets[lead[0]], 0, canvas, "values.a")
        g.link(text_src, 0, canvas, "values.b")
        members.append(canvas)
    else:
        canvas = text_src

    cx = bx + (750 if pickers else (380 if (canvas is not text_src or stack) else 0))
    custom = local is not None
    has_image = bool(image or stack)
    if custom:
        local_nodes, local = local(g, cx, y0, gets, text_src, canvas)
        members += local_nodes
        cy, lx = g.bottom(local_nodes) + 60, g.right(local_nodes) + 40
    else:
        local = textgen(g, (cx, y0), (420, 460), "Local: rewrites the prompt on this GPU", image=has_image)
        g.link(gets["HELPER_CLIP"], 0, local, "clip")
        g.link(canvas, 0, local, "prompt", "STRING")
        g.link(gets[instructions], 0, local, "system_prompt")
        members.append(local)
        cy, lx = y0 + 500, cx + 460
    qwen = qwen_writer(g, (cx, cy), (420, 460), "Qwen: Qwen 3.5 9B rewrites the prompt on this GPU", image=has_image)
    g.link(gets["QWEN_HELPER_CLIP"], 0, qwen, "clip")
    g.link(canvas, 0, qwen, "prompt", "STRING")
    g.link(gets[instructions], 0, qwen, "system_prompt")
    seen = gets[image] if image else None
    if stack:
        seen = g.node("ImageStitch", (bx, by + 200), (340, 170), [("direction", "down"), ("match_image_size", True), ("spacing_width", 16),
                                                                    ("spacing_color", "white")], what="what the helper sees")
        g.link(gets[stack[0]], 0, seen, "image1")
        g.link(gets[stack[1]], 0, seen, "image2")
        members.append(seen)
        if stack_when:
            pick_img = g.node("ComfySwitchNode", (bx, by + 410), (340, 100), [("switch", False)], what=f"{stack_when.replace('_', ' ')} on = both pictures")
            g.link(seen, 0, pick_img, "on_true")
            g.link(gets[image], 0, pick_img, "on_false")
            g.link(gets[stack_when], 0, pick_img, "switch", "BOOLEAN")
            members.append(pick_img)
            seen = pick_img
    if seen is not None:
        if not custom:  # the default Generate Text looks at the picture too
            g.link(seen, 0, local, "images.image1")
        g.link(seen, 0, qwen, "images.image1")
    members.append(qwen)

    dx = lx
    is_off = g.node("ComfyMathExpression", (dx, y0), (360, 110), [("expression", "a == 0")], what="is the helper Off?", sockets=MATH1)
    is_qwen = g.node("ComfyMathExpression", (dx, y0 + 150), (360, 110), [("expression", "a == 2")], what="is it Qwen?", sockets=MATH1)
    pick = g.node("ComfySwitchNode", (dx, y0 + 300), (360, 100), [("switch", False)], what="Qwen or Local")
    final = g.node("ComfySwitchNode", (dx, y0 + 440), (360, 100), [("switch", True)], what="Off = your words as typed")
    shown = g.node("PreviewAny", (dx, y0 + 580), (360, 380), [], what="the prompt the model gets")
    g.link(gets["PROMPT_HELPER"], 0, is_off, "values.a", "INT")
    g.link(gets["PROMPT_HELPER"], 0, is_qwen, "values.a", "INT")
    g.link(local, 0, pick, "on_false")
    g.link(qwen, 0, pick, "on_true")
    g.link(is_qwen, 2, pick, "switch", "BOOLEAN")
    g.link(pick, 0, final, "on_false")
    g.link(gets[off] if off else text_src, 0, final, "on_true")
    g.link(is_off, 2, final, "switch", "BOOLEAN")
    g.link(final, 0, shown, "source")
    members += [is_off, is_qwen, pick, final, shown, g.set_(out, final, 0, (dx, y0 + 1000))]

    pk = prompt.replace("_", " ")
    picked = f"Your **{pk}** plus the words of {labels} (from **PROMPT LIBRARY**, bottom row)" if pickers else f"Your **{pk}**"
    looked = (f"{image.replace('_', ' ').lower()} (and the {stack[1].replace('_', ' ').lower()} below it when {stack_when.replace('_', ' ')} is on)"
              if stack_when else image.replace('_', ' ').lower() if image else
              f"the {stack[0].replace('_', ' ').lower()} and the {stack[1].replace('_', ' ').lower()} (stacked)" if stack else "")
    sees = f" The helper also **looks at {looked}**, so a short idea is enough: it describes what it sees." if looked else ""
    shape = "\n- *Format Text* tells the helper the canvas shape (TARGET CANVAS), so it composes for wide or tall." if canvas is not text_src else ""
    note = flow_note(g, x, y, dx + 360 - x, note or f"""{picked} is turned into the text the model gets for {what_for}.{sees}

- **PROMPT HELPER = Off**: it goes as typed. **Local** (free): {local_note}. **Qwen** (free): *Qwen 3.5 9B* on this GPU does the same with **HELPER INSTRUCTIONS**.{shape}
- The two *If/Else Switch* nodes pick the path; the other paths **don't run**. **Preview as Text** shows what the model got.""")
    members.insert(0, note)
    g.group(title, members, G_FLOW)
    return members


# ============================================================================
# ② Make the image (FLUX 3 Klein): FINAL_PROMPT → IMAGE
# ============================================================================

def flux3_generate_step(g, x, y, title="② Make the image", reference=False):
    """FINAL_PROMPT → IMAGE. reference=True adds MY PRODUCT: FLUX 3 sees the picture and puts that exact object in the
    new shot (Reference Multi Latent, as in ComfyUI's FLUX 3 Klein image-edit template), only with USE MY PRODUCT on."""
    W = 1500 if reference else 1080
    ref_line = ("\n- **USE MY PRODUCT** on: *Reference Multi Latent* shows FLUX 3 your photo, so the product keeps its shape, colours and label. "
                "The *If/Else Switch* nodes pick with or without it; off, the photo isn't even loaded." if reference else "")
    note = flow_note(g, x, y, W, f"""The diffusion loop, left to right:

- *CLIP Text Encode* turns the prompt into **conditioning** (instructions). The negative is zeroed: FLUX 3 Klein runs at CFG 1.
- *Empty Flux 2 Latent* is the blank canvas of noise at your size.
- *KSampler* removes the noise in **{FLUX3_STEPS} steps**, guided by the prompt; *VAE Decode* turns the result into pixels.{ref_line}""")
    y0 = y + 270
    names = ("FINAL_PROMPT", "MODEL", "CLIP", "VAE", "WIDTH", "HEIGHT", "SEED") + (("MY_PRODUCT", "USE_MY_PRODUCT") if reference else ())
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
    bx = x + 270
    enc = g.node("CLIPTextEncode", (bx, y0), (380, 160), [("text", "")], what="reads the prompt")
    zero = g.node("ConditioningZeroOut", (bx, y0 + 200), (380, 60), [], what="empty negative prompt")
    latent = g.node("EmptyFlux2LatentImage", (bx, y0 + 300), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)],
                    what="the blank canvas at your size")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_PROMPT"], 0, enc, "text", "STRING")
    g.link(enc, 0, zero, "conditioning")
    g.link(gets["WIDTH"], 0, latent, "width", "INT")
    g.link(gets["HEIGHT"], 0, latent, "height", "INT")
    extra = []
    pos, neg = (enc, 0), (zero, 0)
    cx = bx + 420
    if reference:
        ref = g.node("ReferenceMultiLatent", (cx, y0), (380, 160), [("resolution", "resize"), ("resolution.megapixels", 1.0)],
                     what="shows FLUX 3 your product",
                     sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                              {"name": "vae", "type": "VAE", "shape": 7}, {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"},
                              {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
        sw_pos = g.node("ComfySwitchNode", (cx, y0 + 200), (380, 100), [("switch", True)], what="USE MY PRODUCT: with or without (prompt)")
        sw_neg = g.node("ComfySwitchNode", (cx, y0 + 340), (380, 100), [("switch", True)], what="USE MY PRODUCT: with or without (negative)")
        g.link(enc, 0, ref, "positive")
        g.link(zero, 0, ref, "negative")
        g.link(gets["VAE"], 0, ref, "vae")
        g.link(gets["MY_PRODUCT"], 0, ref, "images.image0")
        g.link(ref, 0, sw_pos, "on_true")
        g.link(enc, 0, sw_pos, "on_false")
        g.link(ref, 1, sw_neg, "on_true")
        g.link(zero, 0, sw_neg, "on_false")
        g.link(gets["USE_MY_PRODUCT"], 0, sw_pos, "switch", "BOOLEAN")
        g.link(gets["USE_MY_PRODUCT"], 0, sw_neg, "switch", "BOOLEAN")
        extra = [ref, sw_pos, sw_neg]
        pos, neg = (sw_pos, 0), (sw_neg, 0)
        cx += 420
    ks = g.node("KSampler", (cx, y0), (380, 300),
                [("seed", 42), ("control_after_generate", "fixed"), ("steps", FLUX3_STEPS), ("cfg", 1.0), ("sampler_name", FLUX3_SAMPLER),
                 ("scheduler", "simple"), ("denoise", 1.0)], what=f"draws it in {FLUX3_STEPS} steps")
    dec = g.node("VAEDecode", (cx, y0 + 340), (380, 60), [], what="latent → pixels")
    g.link(gets["MODEL"], 0, ks, "model")
    g.link(pos[0], pos[1], ks, "positive")
    g.link(neg[0], neg[1], ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    members = [note, *gets.values(), enc, zero, latent, *extra, ks, dec, g.set_("IMAGE", dec, 0, (cx, y0 + 440))]
    g.group(title, members, G_FLOW)
    return members


# ============================================================================
# ③ Upscale (SeedVR2 7B): IMAGE → FINAL_IMAGE
# ============================================================================

def upscale_step(g, x, y, title="③ Upscale (UPSCALE on)", intro=None):
    W = 1480
    note = flow_note(g, x, y, W, intro or """Only runs with **UPSCALE** on (the switch is lazy: off, nothing here runs and the image passes straight through).

**SeedVR2 7B** redraws the enlarged image in one step and adds real detail (skin, hair, fabric, small text), the same way ComfyUI's SeedVR2 template does it: *Resize* → *Pre-Process* → *VAE Encode (Tiled)* → *Apply SeedVR2 Conditioning* → *KSampler* (1 step) → *VAE Decode (Tiled)* → *Post-Process* (matches the original colours).""")
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("IMAGE", "UPSCALE_BY", "UPSCALE", "SEEDVR2_MODEL", "SEEDVR2_VAE"))}
    bx, cx, dx = x + 270, x + 690, x + 1110
    resize = g.node("ResizeImageMaskNode", (bx, y0), (380, 130),
                    [("resize_type", "scale by multiplier"), ("resize_type.multiplier", 2.0), ("scale_method", "lanczos")], what="enlarges by UPSCALE BY")
    pre = g.node("SeedVR2Preprocess", (bx, y0 + 170), (380, 60), [])
    enc = g.node("VAEEncodeTiled", (bx, y0 + 270), (380, 150),
                 [("tile_size", 512), ("overlap", 128), ("temporal_size", 4096), ("temporal_overlap", 8)], what="pixels → latent, in tiles")
    cond = g.node("SeedVR2Conditioning", (bx, y0 + 460), (380, 70), [])
    ks = g.node("KSampler", (cx, y0), (380, 300),
                [("seed", 42), ("control_after_generate", "fixed"), ("steps", 1), ("cfg", 1.0), ("sampler_name", "euler"),
                 ("scheduler", "simple"), ("denoise", 1.0)], what="SeedVR2 redraws the detail in 1 step")
    dec = g.node("VAEDecodeTiled", (cx, y0 + 340), (380, 150),
                 [("tile_size", 512), ("overlap", 128), ("temporal_size", 4096), ("temporal_overlap", 8)], what="latent → pixels, in tiles")
    post = g.node("SeedVR2PostProcessing", (cx, y0 + 530), (380, 90), [("color_correction_method", "lab")], what="matches the original colours")
    sw = g.node("ComfySwitchNode", (dx, y0), (340, 100), [("switch", False)], what="UPSCALE on = upscaled, off = as made")
    g.link(gets["IMAGE"], 0, resize, "input")
    g.link(gets["UPSCALE_BY"], 0, resize, "resize_type.multiplier", "FLOAT")
    g.link(resize, 0, pre, "resized_images")
    g.link(pre, 0, enc, "pixels")
    g.link(gets["SEEDVR2_VAE"], 0, enc, "vae")
    g.link(gets["SEEDVR2_MODEL"], 0, cond, "model")
    g.link(enc, 0, cond, "vae_conditioning")
    g.link(gets["SEEDVR2_MODEL"], 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(cond, 1, ks, "negative")
    g.link(enc, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(gets["SEEDVR2_VAE"], 0, dec, "vae")
    g.link(dec, 0, post, "images")
    g.link(resize, 0, post, "original_resized_images")
    g.link(gets["IMAGE"], 0, sw, "on_false")
    g.link(post, 0, sw, "on_true")
    g.link(gets["UPSCALE"], 0, sw, "switch", "BOOLEAN")
    members = [note, *gets.values(), resize, pre, enc, cond, ks, dec, post, sw, g.set_("FINAL_IMAGE", sw, 0, (dx, y0 + 140))]
    g.group(title, members, G_FLOW)
    return members


# ============================================================================
# The lens and film finish: ④ Defocus (depth → bokeh) and ⑤ Film look (lens, glow, flare, grain, crop)
# ============================================================================

# Each preset is four lines of PROMPT-free settings for the ER VFX nodes (their JSON keys). The flare line has no
# position: FLARE X / FLARE Y place it. Grain amounts are multiplied by the stock's own gain (500T × 1.25, 16mm × 1.8).
FINISHES = [
    ("Off", None),
    ("Clean digital", dict(
        lens={"distortion": -0.02, "chromatic_aberration": 0.0015, "vignette": 0.12, "vignette_softness": 0.6, "sharpen": 0.1},
        glow={"threshold": 0.85, "size": 0.8, "gain": 0.25, "blend": 1, "mix": 0.35},
        flare={"intensity": 0.6, "core": 0.7, "core_radius": 0.9, "scale": 0.9, "hue": 215, "sat": 0.15, "ghosts": 0.15, "streak": 0.12,
               "streak_hue": 220, "streak_width": 0.9, "rays": 0.2, "ray_count": 12},
        grain={"amount": 0.04, "film_preset": "35mm fine (50D)"})),
    ("Anamorphic 35mm", dict(
        lens={"distortion": -0.05, "chromatic_aberration": 0.004, "vignette": 0.35, "vignette_softness": 0.5, "corner_softness": 0.25,
              "diffusion": 0.06, "halation": 0.2},
        glow={"threshold": 0.78, "size": 1.0, "aspect": 3.0, "gain": 0.6, "tint_hue": 30, "tint_sat": 0.15, "blend": 1, "mix": 0.5},
        flare={"intensity": 1.0, "core": 0.8, "core_radius": 0.8, "scale": 1.0, "hue": 210, "sat": 0.25, "ghosts": 0.15, "streak": 0.9,
               "streak_hue": 215, "streak_width": 1.6, "rays": 0.05, "ray_count": 4},
        grain={"amount": 0.09, "film_preset": "35mm high speed (500T)"})),
    ("Spherical 35mm", dict(
        lens={"distortion": -0.02, "chromatic_aberration": 0.002, "vignette": 0.22, "vignette_softness": 0.6, "corner_softness": 0.1,
              "halation": 0.15},
        glow={"threshold": 0.8, "size": 1.2, "gain": 0.4, "tint_hue": 35, "tint_sat": 0.1, "blend": 1, "mix": 0.45},
        flare={"intensity": 0.8, "core": 1.0, "core_radius": 1.0, "scale": 1.0, "hue": 38, "sat": 0.35, "ghosts": 0.5, "streak": 0.1,
               "streak_hue": 40, "streak_width": 1.0, "rays": 0.2, "ray_count": 6},
        grain={"amount": 0.08, "film_preset": "35mm (250D)"})),
    ("Vintage lens", dict(
        lens={"distortion": 0.06, "distortion_fine": 0.03, "chromatic_aberration": 0.007, "vignette": 0.35, "vignette_softness": 0.55,
              "corner_softness": 0.3, "diffusion": 0.15, "halation": 0.15, "glow": 0.1, "glow_threshold": 0.8, "glow_size": 4},
        glow={"threshold": 0.7, "size": 2.0, "gain": 0.5, "tint_hue": 38, "tint_sat": 0.25, "blend": 1, "mix": 0.5},
        flare={"intensity": 0.9, "core": 1.0, "core_radius": 1.3, "scale": 1.2, "hue": 38, "sat": 0.45, "ghosts": 0.8, "streak": 0.05,
               "streak_hue": 40, "streak_width": 1.0, "rays": 0.15, "ray_count": 6},
        grain={"amount": 0.1, "film_preset": "35mm (250D)"})),
    ("16mm documentary", dict(
        lens={"distortion": 0.05, "chromatic_aberration": 0.006, "vignette": 0.4, "vignette_softness": 0.5, "corner_softness": 0.25,
              "halation": 0.3, "diffusion": 0.08},
        glow={"threshold": 0.8, "size": 1.0, "gain": 0.3, "tint_hue": 30, "tint_sat": 0.2, "blend": 1, "mix": 0.4},
        flare={"intensity": 1.0, "core": 0.5, "core_radius": 1.0, "scale": 1.1, "hue": 30, "sat": 0.5, "ghosts": 1.0, "streak": 0.0,
               "streak_hue": 40, "streak_width": 1.0, "rays": 0.1, "ray_count": 5},
        grain={"amount": 0.08, "film_preset": "16mm"})),
    ("Product studio", dict(
        lens={"chromatic_aberration": 0.001, "vignette": 0.08, "vignette_softness": 0.7, "sharpen": 0.25},
        glow={"threshold": 0.9, "size": 0.6, "gain": 0.2, "blend": 1, "mix": 0.3},
        flare={"intensity": 0.6, "core": 0.7, "core_radius": 0.9, "scale": 0.9, "hue": 215, "sat": 0.15, "ghosts": 0.15, "streak": 0.12,
               "streak_hue": 220, "streak_width": 0.9, "rays": 0.2, "ray_count": 12},
        grain={"amount": 0.0})),
    ("Anime glow", dict(
        lens={"vignette": 0.15, "vignette_softness": 0.6, "diffusion": 0.12},
        glow={"threshold": 0.68, "size": 2.0, "gain": 0.7, "tint_hue": 40, "tint_sat": 0.1, "blend": 1, "mix": 0.55},
        flare={"intensity": 1.1, "core": 1.2, "core_radius": 0.6, "scale": 1.0, "hue": 195, "sat": 0.4, "ghosts": 0.1, "streak": 1.0,
               "streak_hue": 190, "streak_width": 0.6, "rays": 0.15, "ray_count": 4},
        grain={"amount": 0.0})),
]
FINISH_NAMES = [n for n, _ in FINISHES]
DEFOCUS_MODES = ["Off", "Round bokeh (spherical lens)", "Oval bokeh (anamorphic lens)"]
FOCUS_MODES = ["Main subject (auto)", "Point (FOCUS X / Y)"]
CROPS = ["Off (keep the frame)", "2.39:1 scope", "1.85:1 flat", "2:1"]
FINISH_LICENSES_NOTE = ("Depth Pro 2 (Apple sample-code and research licences), BiRefNet v2 (Meta DINOv3 licence), Realistic Bokeh and ER VFX Nodepack (MIT).")


# Realistic Bokeh's lens. depth_invert: Depth Pro 2 gives near = bright, the node wants near = dark. Without it the node takes
# the background for the foreground and smears it over the subject's edges (seen 2026-12-31). 0.5 to 100 m puts F STOP 1.4 to 5.6
# inside the blur range instead of always at the cap; 24 depth layers keep the falloff smooth.
BOKEH = dict(focus_mode="mask", depth_invert=True, near_distance_m=0.5, far_distance_m=100.0, focus_range=0.25, focus_transition=0.2, focal_length_mm=40.0,
             max_blur_px=64, quality_layers=24, anamorphic_ratio=1.6, catseye=True, highlight_bloom=True, bloom_threshold=0.6)


def finish_library(grain=None):
    """grain: a lighter amount for every finish that has more (the look stays the same)."""
    lines = []
    for name, parts in FINISHES:
        if parts:
            if grain:
                parts = {**parts, "grain": {**parts["grain"], "amount": min(grain, parts["grain"]["amount"])}}
            lines += [f"{name} · lens:: {json.dumps(parts['lens'])}", f"{name} · glow:: {json.dumps(parts['glow'])}",
                      f"{name} · flare:: {json.dumps(parts['flare'])[1:-1]}", f"{name} · grain:: {json.dumps(parts['grain'])}"]
    return "\n".join(lines)


FINISH_NOTE = """**FINISH** is the lens and film character, added **after** the image is made, so changing it doesn't redraw anything:

- **Off**: clean, as made.
- **Clean digital**: modern prime, a touch of vignette, very fine grain.
- **Anamorphic 35mm**: barrel distortion, soft corners, halation, wide glow and **blue streak flares**, 500T grain.
- **Spherical 35mm**: classic film lens, warm glow, 250D grain.
- **Vintage lens**: soft corners, Pro-Mist bloom, colour fringes, warm ghosts.
- **16mm documentary**: heavy grain, halation, strong vignette.
- **Product studio**: crisp and clean, no grain.
- **Anime glow**: soft bloom on the lights, no grain.

Each preset is four lines in **FINISH LIBRARY** (bottom row): copy one, rename it, change the numbers, then type the name into the empty option at the end of FINISH.

**CINEMA CROP** trims the top and bottom to a cinema shape at the very end (2.39:1 is anamorphic "scope")."""

DEFOCUS_NOTE = """**DEFOCUS** blurs what's in front of and behind the subject, like a real lens. *Depth Pro 2* measures how far away everything is; *Realistic Bokeh* blurs by distance.

- **Off**: everything as made.
- **Round bokeh**: a normal (spherical) lens: round discs of light.
- **Oval bokeh**: an anamorphic lens: tall oval discs, the cinema look.

**F STOP**: like a lens: **1.4** very shallow, **2.8** cinematic, **5.6** subtle.

**FOCUS**: what stays sharp. **Main subject** (default): BiRefNet finds the subject (a person, a product, a car) and the lens focuses on it, wherever it is in the frame. **Point**: the spot at **FOCUS X / FOCUS Y**, from the top-left (0, 0) to the bottom-right (1, 1): focus on the background lamp, a hand, a sign."""

FLARE_NOTE = """**FLARES** on: a lens flare in the FINISH's style (a long blue streak for Anamorphic 35mm, warm ghosts for Vintage).

**FLARE X / FLARE Y**: where the light is (a lamp, a headlight, the sun), from the top-left (0, 0) to the bottom-right (1, 1).

Flares look best on night shots and backlight, with the light inside the frame."""


QUALITY = ["Draft (quick)", "Final (full detail)"]
QUALITY_NOTE = """**QUALITY**: start on *Draft* until you like the picture. Then keep the **SEED**, pick *Final* and Run again: the **same picture**, redrawn by MiniMax H3 at 16 megapixels with real detail. The draft is remembered, so only the redraw runs.

**FINAL CHANGE**: how far it may go. 0.45 keeps the picture; lower for a face that must not move, from 0.6 it adds things.

**FINAL DETAIL**: how crisp. 0.5 mixes half the draft back in and looks like a photo; 1 is hard and over-sharp, 0.3 is soft."""


def quality_rows(default=1, change=0.45):
    return [("QUALITY", "CustomCombo", 110, combo(QUALITY, default), "a quick draft, or the same picture in full detail", [("QUALITY", 1)]),
            ("FINAL_CHANGE", "PrimitiveFloat", 90, [("value", change)], "how far the final may go", None),
            ("FINAL_DETAIL", "PrimitiveFloat", 90, [("value", 0.5)], "0.3 soft, 0.5 natural, 1 hard", None)]


MINIMAX_IMAGE = "Comfy-Org/MiniMax-H3-Image"


def final_loaders(g, x, y):
    """MiniMax H3 Image, which makes the Final of every picture. Set FINAL_MODEL, FINAL_CLIP, FINAL_VAE."""
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "minimax_h3_image_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 Image (QUALITY Final only)", models=hf(MINIMAX_IMAGE, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 140), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads its text encoder (Qwen3-VL 32B)", models=hf(MINIMAX_IMAGE, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 300), (440, 60), [("vae_name", "minimax_h3_image_vae_fp16.safetensors")], what="loads its VAE",
                 models=hf(MINIMAX_IMAGE, "vae/minimax_h3_image_vae_fp16.safetensors", "vae"))
    return [unet, clip, vae, g.set_("FINAL_MODEL", unet, 0, (x + 470, y + 10)), g.set_("FINAL_CLIP", clip, 0, (x + 470, y + 150)), g.set_("FINAL_VAE", vae, 0, (x + 470, y + 310))]


def redraw_nodes(g, x, y, image, prompt, change, detail, seed=None, megapixels=16.0):
    """MiniMax H3 Image redraws `image` at `megapixels`, keeping the picture, and is mixed with the plain enlargement
    (detail: 1 = all redraw, which looks over-sharpened). prompt: (node, slot) or a text. Returns (nodes, picture)."""
    m, c, v = (g.get(k, (x, y + k_i * 50)) for k_i, k in enumerate(("FINAL_MODEL", "FINAL_CLIP", "FINAL_VAE")))
    x2, x3 = x + 260, x + 660
    big = g.node("ImageScaleToTotalPixels", (x2, y), (360, 130), [("upscale_method", "lanczos"), ("megapixels", megapixels), ("resolution_steps", 32)], what=f"enlarges it to {megapixels:g} megapixels")
    size = g.node("GetImageSize", (x2, y + 170), (360, 100), [], what="the final size")
    enc = g.node("VAEEncodeTiled", (x2, y + 310), (360, 150), [("tile_size", 1024), ("overlap", 128), ("temporal_size", 64), ("temporal_overlap", 8)], what="pixels → latent, in tiles")
    cond = g.node("MiniMaxH3ImageConditioning", (x2, y + 500), (360, 200), [("prompt", prompt if isinstance(prompt, str) else ""), ("width", 4096), ("height", 4096)],
                  what="reads the prompt", sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}])
    zero = g.node("ConditioningZeroOut", (x3, y), (360, 60), [], what="empty negative (CFG 1 ignores it)")
    ks = g.node("KSampler", (x3, y + 100), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 6), ("cfg", 1.0), ("sampler_name", "euler"),
                                                       ("scheduler", "simple"), ("denoise", 0.45)], what="MiniMax redraws it with real detail")
    dec = g.node("VAEDecode", (x3, y + 440), (360, 60), [], what="latent → pixels")
    mix = g.node("ImageBlend", (x3, y + 540), (360, 120), [("blend_factor", 0.5), ("blend_mode", "normal")], what="mixes it with the draft, so it isn't over-sharp")
    for a, n, b, k, *t in ((big, 0, mix, "image1"), (dec, 0, mix, "image2"), (detail[0], detail[1], mix, "blend_factor", "FLOAT"), (image[0], image[1], big, "image"), (big, 0, size, "image"), (big, 0, enc, "pixels"), (v, 0, enc, "vae"), (c, 0, cond, "clip"), (v, 0, cond, "vae"),
                           (size, 0, cond, "width", "INT"), (size, 1, cond, "height", "INT"), (cond, 0, zero, "conditioning"), (m, 0, ks, "model"), (cond, 0, ks, "positive"),
                           (zero, 0, ks, "negative"), (enc, 0, ks, "latent_image"), (change[0], change[1], ks, "denoise", "FLOAT"), (ks, 0, dec, "samples"), (v, 0, dec, "vae")):
        g.link(a, n, b, k, *t)
    if not isinstance(prompt, str):
        g.link(*prompt, cond, "prompt", "STRING")
    if seed:
        g.link(*seed, ks, "seed", "INT")
    return [m, c, v, big, size, enc, cond, zero, ks, dec, mix], mix


def final_step(src, out, prompt="FINAL_PROMPT"):
    """A step: the draft in Set `src` → Set `out`, redrawn by MiniMax when QUALITY is on Final (lazy: a Draft skips it)."""
    def step(g, x, y, num):
        y0 = y + 270
        gets = [g.get(k, (x, y0 + i * 50)) for i, k in enumerate((src, prompt, "SEED", "FINAL_CHANGE", "QUALITY", "FINAL_DETAIL"))]
        nodes, img = redraw_nodes(g, x + 270, y0, (gets[0], 0), (gets[1], 0), (gets[3], 0), (gets[5], 0), (gets[2], 0))
        x4 = x + 1330
        is_final = g.node("ComfyMathExpression", (x4, y0), (360, 110), [("expression", "a == 1")], what="is QUALITY on Final?", sockets=MATH1)
        sw = g.node("ComfySwitchNode", (x4, y0 + 150), (360, 100), [("switch", False)], what="QUALITY: the draft, or the final")
        draft = g.node("PreviewImage", (x4, y0 + 290), (360, 300), [], what="the draft")
        for a, n, b, k, *t in ((gets[4], 0, is_final, "values.a"), (gets[0], 0, sw, "on_false"), (img, 0, sw, "on_true"), (is_final, 2, sw, "switch", "BOOLEAN"), (gets[0], 0, draft, "images")):
            g.link(a, n, b, k, *t)
        note = flow_note(g, x, y, 1690, "**Only with QUALITY on Final.** *MiniMax H3 Image* redraws the draft at **16 megapixels** with the same prompt: it keeps the picture and turns soft, melted little things into real ones. An upscaler can't do that: it sharpens the mistakes too. **FINAL CHANGE** says how far it may go; **FINAL DETAIL** how much of the redraw you see: all of it looks over-sharpened.")
        members = [note, *gets, *nodes, is_final, sw, draft, g.set_(out, sw, 0, (x4, y0 + 640))]
        g.group(f"{num} Final (QUALITY)", members, G_FLOW)
        return members
    return step


def finish_rows(finish="Off", defocus=0, crop=0, flares=False, f_stop=2.8, focus=(0.5, 0.4), flare_at=(0.25, 0.45)):
    """The control-panel rows of the lens and film finish."""
    return [("Lens and film finish", FINISH_NOTE, 760,
             [("FINISH", "CustomCombo", 110, combo(FINISH_NAMES, FINISH_NAMES.index(finish)), "the lens and film look",
               [("FINISH", 0), ("FINISH_INDEX", 1)]),
              ("CINEMA_CROP", "CustomCombo", 110, combo(CROPS, crop), "crop to a cinema shape", [("CINEMA_CROP", 1)])]),
            ("Focus and bokeh", DEFOCUS_NOTE, 760,
             [("DEFOCUS", "CustomCombo", 110, combo(DEFOCUS_MODES, defocus), "background blur from depth", [("DEFOCUS", 1)]),
              ("F_STOP", "PrimitiveFloat", 90, [("value", f_stop)], "lower = blurrier background", None),
              ("FOCUS", "CustomCombo", 110, combo(FOCUS_MODES), "the main subject, or a point", [("FOCUS", 1)]),
              ("FOCUS_X", "PrimitiveFloat", 90, [("value", focus[0])], "the point, 0 left … 1 right", None),
              ("FOCUS_Y", "PrimitiveFloat", 90, [("value", focus[1])], "0 top … 1 bottom", None)]),
            ("Lens flare", FLARE_NOTE, 380,
             [("FLARES", "PrimitiveBoolean", 70, [("value", flares)], "on = a flare from the light", None),
              ("FLARE_X", "PrimitiveFloat", 90, [("value", flare_at[0])], "where the light is, 0 left … 1 right", None),
              ("FLARE_Y", "PrimitiveFloat", 90, [("value", flare_at[1])], "0 top … 1 bottom", None)])]


def defocus_step(g, x, y, src="FINAL_IMAGE", video=False, title="④ Defocus (DEFOCUS on)", free_first=False):
    """src → DEFOCUSED. Depth Pro 2 depth, a focus mask (the main subject from BiRefNet, or a point), then Realistic
    Bokeh round or anamorphic focused on the mask. Lazy: with DEFOCUS Off none of it runs. video=True uses Depth Pro 2's
    video node (steady depth across frames); the focus is one distance for the whole clip. free_first=True unloads every
    model before the depth (after a big video model, Depth Pro 2 would not fit next to it); it runs only with DEFOCUS on."""
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate((src, "DEFOCUS", "F_STOP", "FOCUS", "FOCUS_X", "FOCUS_Y", "DEPTH_MODEL", "SUBJECT_MODEL"))}
    c1, c2, c3, c4, c5 = x + 270, x + 690, x + 1110, x + 1550, x + 1990
    img, free = gets[src], []
    if free_first:
        x, c1, c2, c3, c4, c5 = x, c1 + 420, c2 + 420, c3 + 420, c4 + 420, c5 + 420
        free = [g.node("VRAM_Debug", (x + 270, y0), (380, 200), [("empty_cache", True), ("gc_collect", True), ("unload_all_models", True)],
                       what="frees the GPU for the depth model")]
        g.link(gets[src], 0, free[0], "image_pass")
        img = free[0]
    IMG = 1 if free_first else 0
    # the depth
    if video:
        depth = g.node("DepthPro2Video", (c1, y0), (380, 260),
                       defaults("DepthPro2Video", window=16, overlap=4, estimate_focal_length=True, mode="buffered"),
                       what="how far away everything is, steady across frames")
        g.link(img, IMG, depth, "images")
    else:
        depth = g.node("DepthPro2Estimate", (c1, y0), (380, 200), defaults("DepthPro2Estimate", estimate_focal_length=True),
                       what="how far away everything is")
        g.link(img, IMG, depth, "image")
    g.link(gets["DEPTH_MODEL"], 0, depth, "model")
    is_off = g.node("ComfyMathExpression", (c1, y0 + 320), (380, 110), [("expression", "a == 0")], what="is DEFOCUS Off?", sockets=MATH1)
    is_oval = g.node("ComfyMathExpression", (c1, y0 + 470), (380, 110), [("expression", "a == 2")], what="is it oval (anamorphic)?", sockets=MATH1)
    is_point = g.node("ComfyMathExpression", (c1, y0 + 620), (380, 110), [("expression", "a == 1")], what="FOCUS on a point?", sockets=MATH1)
    g.link(gets["DEFOCUS"], 0, is_off, "values.a", "INT")
    g.link(gets["DEFOCUS"], 0, is_oval, "values.a", "INT")
    g.link(gets["FOCUS"], 0, is_point, "values.a", "INT")
    subject = g.node("RemoveBackground", (c1, y0 + 770), (380, 80), [], what="the main subject, as a mask")
    g.link(gets["SUBJECT_MODEL"], 0, subject, "bg_removal_model")
    g.link(img, IMG, subject, "image")

    # the point, as a small square mask, repeated for every frame
    size = g.node("GetImageSize", (c2, y0), (380, 100), [], what="width, height, frames")
    dot = g.node("ComfyMathExpression", (c2, y0 + 140), (380, 110), [("expression", "max(8, round(a / 40))")], what="the point's size",
                 sockets=math_sockets(1))
    px = g.node("ComfyMathExpression", (c2, y0 + 290), (380, 130), [("expression", "max(0, round(a * b - c / 2))")], what="the point, x in pixels",
                sockets=math_sockets(3))
    py = g.node("ComfyMathExpression", (c2, y0 + 460), (380, 130), [("expression", "max(0, round(a * b - c / 2))")], what="the point, y in pixels",
                sockets=math_sockets(3))
    blank = g.node("SolidMask", (c2, y0 + 630), (380, 130), [("value", 0.0), ("width", 512), ("height", 512)], what="an empty mask")
    spot = g.node("SolidMask", (c2, y0 + 800), (380, 130), [("value", 1.0), ("width", 16), ("height", 16)], what="the point")
    place = g.node("MaskComposite", (c2, y0 + 970), (380, 170), [("x", 0), ("y", 0), ("operation", "add")], what="puts the point in place")
    as_img = g.node("MaskToImage", (c2, y0 + 1180), (380, 60), [], what="mask → image (to repeat it)")
    rep = g.node("RepeatImageBatch", (c2, y0 + 1280), (380, 90), [("amount", 1)], what="one per frame")
    back = g.node("ImageToMask", (c2, y0 + 1410), (380, 90), [("channel", "red")], what="image → mask")
    g.link(img, IMG, size, "image")
    g.link(size, 0, dot, "values.a")
    for m, frac, dim in ((px, "FOCUS_X", 0), (py, "FOCUS_Y", 1)):
        g.link(gets[frac], 0, m, "values.a")
        g.link(size, dim, m, "values.b")
        g.link(dot, 1, m, "values.c")
    g.link(size, 0, blank, "width", "INT")
    g.link(size, 1, blank, "height", "INT")
    g.link(dot, 1, spot, "width", "INT")
    g.link(dot, 1, spot, "height", "INT")
    g.link(blank, 0, place, "destination")
    g.link(spot, 0, place, "source")
    g.link(px, 1, place, "x", "INT")
    g.link(py, 1, place, "y", "INT")
    g.link(place, 0, as_img, "mask")
    g.link(as_img, 0, rep, "image")
    g.link(size, 2, rep, "amount", "INT")
    g.link(rep, 0, back, "image")
    focus_sw = g.node("ComfySwitchNode", (c3, y0), (400, 100), [("switch", False)], what="FOCUS: the subject or the point")
    g.link(back, 0, focus_sw, "on_true")
    g.link(subject, 0, focus_sw, "on_false")
    g.link(is_point, 2, focus_sw, "switch", "BOOLEAN")

    # the lens blur, round or oval
    bok = {}
    for cx, by, shape, what in ((c3, y0 + 140, "disk", "round bokeh (spherical lens)"), (c4, y0, "anamorphic", "oval bokeh (anamorphic lens)")):
        b = g.node("RealisticBokehDOF", (cx, by), (400, 1150),
                   defaults("RealisticBokehDOF", bokeh_shape=shape, f_stop=2.8, **BOKEH),
                   what=what, sockets=[{"name": "image", "type": "IMAGE"}, {"name": "depth_map", "type": "IMAGE"},
                                       {"name": "focus_mask", "type": "MASK", "shape": 7}])
        g.link(img, IMG, b, "image")
        g.link(depth, 0, b, "depth_map")
        g.link(focus_sw, 0, b, "focus_mask")
        g.link(gets["F_STOP"], 0, b, "f_stop", "FLOAT")
        bok[shape] = b
    shape_sw = g.node("ComfySwitchNode", (c5, y0), (360, 100), [("switch", False)], what="round or oval")
    on_sw = g.node("ComfySwitchNode", (c5, y0 + 140), (360, 100), [("switch", True)], what="DEFOCUS Off = as it was")
    g.link(bok["disk"], 0, shape_sw, "on_false")
    g.link(bok["anamorphic"], 0, shape_sw, "on_true")
    g.link(is_oval, 2, shape_sw, "switch", "BOOLEAN")
    g.link(shape_sw, 0, on_sw, "on_false")
    g.link(gets[src], 0, on_sw, "on_true")
    g.link(is_off, 2, on_sw, "switch", "BOOLEAN")
    clip = " For a clip the focus is one distance for the whole shot (the subject's typical distance)." if video else ""
    freed = ("\n- *VRAM Debug* first **unloads the models used so far** (the image or video model and the prompt helper) so Depth Pro 2 fits on the card; the next run loads them again (slower start)."
             if free_first else "")
    note = flow_note(g, x, y, c5 + 360 - x, f"""Only runs with **DEFOCUS** on (the switches are lazy: off, nothing here runs).{freed}

- *Depth Pro 2* makes a **depth map**: near is bright, far is dark.
- **FOCUS**: *Remove Background* (BiRefNet) finds the **main subject** as a mask; or the masks in the second column draw a small square at **FOCUS X / Y**. The bokeh focuses at the distance under that mask.{clip}
- *Realistic Bokeh* blurs each pixel by how far it is from the focus distance, like a real lens at **F STOP**. Bright lights become discs (**bokeh**): round, or tall ovals for anamorphic, squeezed at the edges (*cat's eye*).""")
    members = [note, *gets.values(), *free, depth, is_off, is_oval, is_point, subject, size, dot, px, py, blank, spot, place, as_img, rep, back,
               focus_sw, bok["disk"], bok["anamorphic"], shape_sw, on_sw, g.set_("DEFOCUSED", on_sw, 0, (c5, y0 + 280))]
    g.group(title, members, G_FLOW)
    return members


def film_step(g, x, y, src="DEFOCUSED", title="⑤ Film look: lens, glow, flare, grain, crop"):
    """src → FINISHED. The FINISH preset's four lines (FINISH LIBRARY) drive ER Lens Effects → ER Glow → ER Lens Flare
    (FLARES on) → ER Regrain; FINISH Off passes the image through untouched. CINEMA CROP trims it last."""
    y0 = y + 270
    names = (src, "FINISH", "FINISH_INDEX", "FINISH_LIBRARY", "FLARES", "FLARE_X", "FLARE_Y", "CINEMA_CROP")
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
    bx = x + 270
    parts = {}
    members = []
    for i, part in enumerate(("lens", "glow", "flare", "grain")):
        ry = y0 + i * 280
        fmt = g.node("StringFormat", (bx, ry), (340, 130), [("f_string", "^{a} · " + part + "::[ \\t]*(.*)$")],
                     what=f"finds the FINISH's {part} line", sockets=STR1)
        rx = g.node("RegexExtract", (bx + 370, ry), (340, 230),
                    [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", True), ("multiline", True),
                     ("dotall", False), ("group_index", 1)], what=f"its {part} settings")
        g.link(gets["FINISH"], 0, fmt, "values.a")
        g.link(gets["FINISH_LIBRARY"], 0, rx, "string", "STRING")
        g.link(fmt, 0, rx, "regex_pattern", "STRING")
        parts[part] = rx
        members += [fmt, rx]
    flare_json = g.node("StringFormat", (bx, y0 + 4 * 280), (340, 150), [("f_string", '[{{"x": {a}, "y": {b}, {c}}}]')],
                        what="puts the flare at FLARE X / Y", sockets=STR3)
    g.link(gets["FLARE_X"], 0, flare_json, "values.a")
    g.link(gets["FLARE_Y"], 0, flare_json, "values.b")
    g.link(parts["flare"], 0, flare_json, "values.c")
    members.append(flare_json)

    ex = bx + 750
    lens = g.node("ERLensEffects", (ex, y0), (420, 300), [("params", "{}")], what="distortion, colour fringes, vignette, halation")
    glow = g.node("ERGlow", (ex, y0 + 340), (420, 300), [("params", "{}")], what="glow around the lights")
    flare = g.node("ERLensFlare", (ex, y0 + 680), (420, 300), [("flares", "[]")], what="the flare")
    flare_sw = g.node("ComfySwitchNode", (ex, y0 + 1020), (420, 100), [("switch", False)], what="FLARES on = with the flare")
    grain = g.node("ERRegrain", (ex, y0 + 1160), (420, 300), [("params", "{}")], what="film grain (new grain every frame)")
    g.link(gets[src], 0, lens, "images")
    g.link(parts["lens"], 0, lens, "params", "STRING")
    g.link(lens, 0, glow, "images")
    g.link(parts["glow"], 0, glow, "params", "STRING")
    g.link(glow, 0, flare, "images")
    g.link(flare_json, 0, flare, "flares", "STRING")
    g.link(flare, 0, flare_sw, "on_true")
    g.link(glow, 0, flare_sw, "on_false")
    g.link(gets["FLARES"], 0, flare_sw, "switch", "BOOLEAN")
    g.link(flare_sw, 0, grain, "images")
    g.link(parts["grain"], 0, grain, "params", "STRING")
    members += [lens, glow, flare, flare_sw, grain]

    dx = ex + 460
    is_off = g.node("ComfyMathExpression", (dx, y0), (380, 110), [("expression", "a == 0")], what="is FINISH Off?", sockets=MATH1)
    fin_sw = g.node("ComfySwitchNode", (dx, y0 + 150), (380, 100), [("switch", True)], what="FINISH Off = untouched")
    size = g.node("GetImageSize", (dx, y0 + 290), (380, 100), [], what="its width and height")
    new_h = g.node("ComfyMathExpression", (dx, y0 + 430), (380, 150),
                   [("expression", "b if c == 0 else min(b, round(a / (2.39 if c == 1 else (1.85 if c == 2 else 2.0)) / 2) * 2)")],
                   what="the height at CINEMA CROP's shape", sockets=math_sockets(3))
    crop = g.node("ImageResizeKJv2", (dx, y0 + 620), (380, 330),
                  defaults("ImageResizeKJv2", upscale_method="lanczos", keep_proportion="crop", crop_position="center", divisible_by=2),
                  what="trims top and bottom to the cinema shape (no scaling)")
    g.link(gets["FINISH_INDEX"], 0, is_off, "values.a", "INT")
    g.link(grain, 0, fin_sw, "on_false")
    g.link(gets[src], 0, fin_sw, "on_true")
    g.link(is_off, 2, fin_sw, "switch", "BOOLEAN")
    g.link(fin_sw, 0, size, "image")
    g.link(size, 0, new_h, "values.a")
    g.link(size, 1, new_h, "values.b")
    g.link(gets["CINEMA_CROP"], 0, new_h, "values.c")
    g.link(fin_sw, 0, crop, "image")
    g.link(size, 0, crop, "width", "INT")
    g.link(new_h, 1, crop, "height", "INT")
    members += [is_off, fin_sw, size, new_h, crop, g.set_("FINISHED", crop, 0, (dx, y0 + 990))]

    note = flow_note(g, x, y, dx + 380 - x, """The **FINISH** preset, lens first, film last (the order light takes through a camera):

- *Format Text* + *Regex Extract* find the preset's four lines in **FINISH LIBRARY** (bottom row): the settings of each node.
- **ER Lens Effects**: barrel distortion, colour fringes, soft corners, vignette, halation (red glow around bright edges), Pro-Mist bloom. **ER Glow**: light spilling around highlights (stretched wide for anamorphic). **ER Lens Flare**: the flare (FLARES on). **ER Regrain**: film grain, new on every frame. Each ER node previews its result.
- **FINISH Off** skips them all; *Resize Image v2* (crop mode, centred) trims to **CINEMA CROP** last.""")
    members.insert(0, note)
    members[1:1] = list(gets.values())
    g.group(title, members, G_FLOW)
    return members


# ============================================================================
# Result
# ============================================================================

def result_step(g, x, y, prefix, src="FINAL_IMAGE", before="IMAGE", title="④ Result", png=False, compare="before / after (drag)"):
    gets = [g.get(src, (x, y)), g.get(before, (x, y + 950)), g.get(src, (x, y + 1000))]
    if png:
        save = g.node("SaveImageAdvanced", (x + 270, y), (900, 900),
                      [("filename_prefix", prefix), ("format", "png"), ("format.bit_depth", "8-bit"), ("format.input_color_space", "sRGB")],
                      what=f"saved as PNG (keeps transparency) to output/{prefix.rsplit('/', 1)[0]}/")
    else:
        save = g.node("SaveImage", (x + 270, y), (900, 900), [("filename_prefix", prefix)], what=f"saved to output/{prefix.rsplit('/', 1)[0]}/")
    cmp_ = g.node("ImageCompare", (x + 270, y + 950), (900, 650), [], what=compare)
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    members = gets + [save, cmp_]
    g.group(title, members, G_RESULT)
    return members


# ============================================================================
# The control panel
# ============================================================================

def control_panel(g, x, y, rows, title="CONTROL PANEL · everything you change is here"):
    """rows: [(note title, note text, note height, [(key, node type, height, widgets, what, sets)])]. Notes on the left,
    the green controls next to them, their Set nodes on the right."""
    CX, W = x + 430, 500
    members = []
    for note_title, text, note_h, controls in rows:
        members.append(g.note((x, y), (400, note_h), text, title=note_title))
        cy = y
        for key, type_, h, widgets, what, sets in controls:
            n, made = g.control(key, type_, (CX, cy), (W, h), widgets, what, sets)
            members += [n] + made
            cy += max(h, 50 * len(made)) + 60
        y = max(y + note_h, cy) + 80
    g.group(title, members, G_PANEL)
    return members


SEED_NOTE = """**SEED** decides which variation you get.

- **randomize** (default): a new image every time you press **Run**.
- **fixed**: the same image again, so you can change one thing (a picker, the finish, the upscale) and compare.

**Tip:** found one you like? Set SEED to **fixed**, then change the FINISH or switch **UPSCALE** on: only those parts run again."""

HELPER_NOTE = """**PROMPT HELPER** turns a short idea into the long, precise description the model was trained on. Type *a cartographer in the rain, close-up* and it fills in the light, the camera, the place and the details.

- **Off**: your words go to the model as typed.
- **Local**: FLUX 3's own **prompt upsampler** (a Qwen 3.5 9B language model) on this GPU. Free and private.
- **Qwen** (free, private): **Qwen 3.5 9B**, a general language model on this GPU, told by **HELPER INSTRUCTIONS** (bottom row). It follows the instructions closely and also reads any picture the helper sees. No sign-in.

The helper's text is in **① → Preview as Text**. It only re-runs when the prompt changes. Want to keep it exactly? Paste it into PROMPT and set the helper to **Off**."""

UPSCALE_NOTE = """**UPSCALE** on: **SeedVR2 7B** makes the final image bigger and adds real detail. Off = the image as made (use it while exploring).

**UPSCALE BY**: **2** turns 1024 × 1024 into 2048 × 2048. 1.5 to 4 all work; above 2× it takes much longer."""


MINE = "My prompt"


def sample_step(g, x, y, title="① Pick the prompt"):
    """MY_PROMPT or the SAMPLE picked from SAMPLE LIBRARY (`SAMPLE · Name:: prompt`) → Set PROMPT."""
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("MY_PROMPT", "SAMPLE", "SAMPLE_INDEX", "SAMPLE_LIBRARY"))}
    nodes, words = lookup(g, x + 270, y0, "SAMPLE", gets["SAMPLE"], gets["SAMPLE_LIBRARY"], "takes that prompt")
    dx = x + 1050
    mine = g.node("ComfyMathExpression", (dx, y0), (360, 110), [("expression", "a == 0")], what="is it My prompt?", sockets=MATH1)
    pick = g.node("ComfySwitchNode", (dx, y0 + 150), (360, 100), [("switch", True)], what="My prompt or the ready-made one")
    g.link(gets["SAMPLE_INDEX"], 0, mine, "values.a", "INT")
    g.link(gets["MY_PROMPT"], 0, pick, "on_true")
    g.link(words, 0, pick, "on_false")
    g.link(mine, 2, pick, "switch", "BOOLEAN")
    note = flow_note(g, x, y, dx + 360 - x, """**SAMPLE** picks one of the ready-made prompts in **SAMPLES** (bottom row), written for this model; **My prompt** uses your **MY PROMPT** instead.

- *Format Text* + *Regex Extract* find the line `SAMPLE · <name>:: …` and take its prompt.
- The *If/Else Switch* picks yours or the ready-made one.""")
    members = [note, *gets.values(), *nodes, mine, pick, g.set_("PROMPT", pick, 0, (dx, y0 + 290))]
    g.group(title, members, G_FLOW)
    return members


# ============================================================================
# The image workflow (1-create)
# ============================================================================

def image_workflow(spec):
    """Text to image in the house layout. spec keys:
    file, prefix, prompt, helper (default mode), megapixels, multiple, aspect, loaders(g, x, y), generate(g, x, y, title),
    pickers: [(KEY, [(name, words)], default index)] with picker_note, extra_rows (panel rows), finish (dict for
    finish_rows, or None), extra_loaders(g, x, y), extra_steps: [(fn(g, x, y, title) → members, Set it ends in)],
    png (save as PNG), start_note, prompt_note, size_note, built_note, next_note, license, helper_system, helper_note, grain (caps the finish's grain)."""
    g = Graph()
    pickers = spec.get("pickers") or []
    keys = [k for k, _, _ in pickers]
    mp = spec["megapixels"]

    samples = spec.get("samples")
    upscale = spec.get("upscale", True)
    rows = [("What to make", spec["prompt_note"], 380,
             [("MY_PROMPT" if samples else "PROMPT", "PrimitiveStringMultiline", 320, [("value", spec["prompt"])],
               "describe the image (an idea is enough with the helper)", None)])]
    if samples:
        rows.append(("Ready-made prompts", spec["sample_note"], 420,
                     [("SAMPLE", "CustomCombo", 110, combo([MINE] + [s for s, _ in samples], spec.get("sample_default", 1)),
                       "a ready-made prompt, or My prompt", [("SAMPLE", 0), ("SAMPLE_INDEX", 1)])]))
    rows.append(("Let it write the prompt", spec.get("helper_note", HELPER_NOTE), 460,
                 [("PROMPT_HELPER", "CustomCombo", 110, combo(HELPER_MODES, HELPER_MODES.index(spec.get("helper", "Local"))),
                   "Off, Local or Qwen (both free, on this GPU)", [("PROMPT_HELPER", 1)])]))
    if pickers:
        rows.append(("Pick the shot", spec["picker_note"], max(480, 170 * len(pickers)),
                     [(k, "CustomCombo", 110, combo([n for n, _ in opts], d), f"adds its words to the prompt", None) for k, opts, d in pickers]))
    rows += spec.get("extra_rows", [])
    rows += [("Shape and size", spec["size_note"] + f"\n\n**Sizes at {mp} MP**\n\n| aspect_ratio | width × height |\n|---|---|\n"
              + size_table(mp, spec["multiple"]), 640,
              [("IMAGE_SIZE", "ResolutionSelector", 170, [("aspect_ratio", spec.get("aspect", "1:1 (Square)")), ("megapixels", mp),
                                                          ("multiple", spec["multiple"])], "shape and megapixels", [("WIDTH", 0), ("HEIGHT", 1)])]),
             ("New image or the same one?", SEED_NOTE, 300,
              [("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "randomize")], "same number = same image", None)])]
    if upscale:
        rows.append(("Bigger and sharper", spec.get("upscale_note", UPSCALE_NOTE), 300,
                     [("UPSCALE", "PrimitiveBoolean", 70, [("value", spec.get("upscale_on", False))], "on = SeedVR2 upscale", None),
                      ("UPSCALE_BY", "PrimitiveFloat", 90, [("value", 2.0)], "how many times bigger", None)]))
    panel = control_panel(g, 0, 0, rows)
    finish = spec.get("finish")
    if finish is not None:
        panel += control_panel(g, g.right(panel) + 120, 0, finish_rows(**finish), title="FINISH PANEL · the lens and film look")

    # Below (built first, so the steps can Get what it Sets): what never needs changing
    hy = max(g.bottom(panel), STEPS_HEIGHT) + GAP
    hood = hood_row(g, spec, hy, pickers, finish is not None)

    n = iter(NUM)
    x = g.right(panel) + GAP
    steps = sample_step(g, x, 0, title=f"{next(n)} Pick the prompt") if samples else []
    steps += prompt_step(g, g.right(steps) + GAP if steps else x, 0, pickers=keys, title=f"{next(n)} Improve the prompt",
                         local=spec.get("local"), local_note=spec.get("local_note", LOCAL_NOTE))
    steps += spec["generate"](g, g.right(steps) + GAP, 0, title=f"{next(n)} {spec.get('generate_title', 'Make the image')}")
    if upscale:
        steps += upscale_step(g, g.right(steps) + GAP, 0, title=f"{next(n)} Upscale (UPSCALE on)")
    src = "FINAL_IMAGE" if upscale else "IMAGE"
    if finish is not None:
        steps += defocus_step(g, g.right(steps) + GAP, 0, src=src, title=f"{next(n)} Defocus (DEFOCUS on)", free_first=True)
        steps += film_step(g, g.right(steps) + GAP, 0, title=f"{next(n)} Film look: lens, glow, flare, grain, crop")
        src = "FINISHED"
    for fn, out in spec.get("extra_steps", []):
        steps += fn(g, g.right(steps) + GAP, 0, title_num=next(n))
        src = out
    steps += result_step(g, g.right(steps) + GAP, 0, spec["prefix"], src=src, before="IMAGE", title=f"{next(n)} Result", png=spec.get("png", False),
                         compare="as made / final (drag)")
    assert g.bottom(steps) + 100 < hy, "the steps reach into the row below: raise STEPS_HEIGHT"
    if spec.get("next_note"):
        g.note((g.right(steps) + GAP, 0), (560, 600), spec["next_note"], title="Next →")
    if spec.get("built_note"):
        g.note((g.right(hood) + GAP, hy), (640, 900), spec["built_note"], title="How this was built")

    start = spec["start_note"] + (f"\n\n**License:** {spec['license']}" if spec.get("license") else "") + SAVE_AS
    g.note((-720, -60), (640, 1900), start, title="START HERE")
    return g


STEPS_HEIGHT = 1900     # the tallest step; the row below starts under max(panel, this)


def hood_row(g, spec, hy, pickers, finish):
    """The model loaders and the long texts, side by side under the steps."""
    models = spec["loaders"](g, 0, hy)
    helper = spec.get("helper_loader", helper_loader)
    if helper:
        models += helper(g, 0, g.bottom(models) + 60)  # helper_loader also loads Qwen
    else:
        models += qwen_loader(g, 0, g.bottom(models) + 60)
    if spec.get("upscale", True):
        models += seedvr2_loaders(g, 0, g.bottom(models) + 60, **({"name": spec["seedvr2"]} if spec.get("seedvr2") else {}))
    if finish:
        models += depth_loader(g, 0, g.bottom(models) + 60)
    if spec.get("extra_loaders"):
        models += spec["extra_loaders"](g, 0, g.bottom(models) + 60)
    g.group("Models · loaded once, nothing to change", models, G_HOOD)
    tx = g.right(models) + GAP
    helper_text = g.node("PrimitiveStringMultiline", (tx, hy), (760, 560), [("value", spec.get("helper_system", UPSAMPLER_SYSTEM))],
                         what="HELPER INSTRUCTIONS: what the helper is told (Local and Qwen)")
    texts = [helper_text, g.set_("HELPER_INSTRUCTIONS", helper_text, 0, (tx + 790, hy + 10))]
    ty = hy + 620
    for key, text, what in spec.get("extra_texts", []):
        t = g.node("PrimitiveStringMultiline", (tx, ty), (760, 560), [("value", text)], what=what)
        texts += [t, g.set_(key, t, 0, (tx + 790, ty + 10))]
        ty += 620
    if spec.get("samples"):
        lib = g.node("PrimitiveStringMultiline", (tx, ty), (760, 560), [("value", "\n".join(f"SAMPLE · {s}:: {p}" for s, p in spec["samples"]))],
                     what="SAMPLES: the ready-made prompts, one line each, SAMPLE · Name:: prompt")
        texts += [lib, g.set_("SAMPLE_LIBRARY", lib, 0, (tx + 790, ty + 10))]
        ty += 620
    if pickers:
        lib = "\n".join(f"{k.replace('_', ' ')} · {name}:: {words}" for k, opts, _ in pickers for name, words in opts)
        library = g.node("PrimitiveStringMultiline", (tx, ty), (760, 560), [("value", lib)],
                         what="PROMPT LIBRARY: one line per choice, KEY · Name:: words")
        texts += [library, g.set_("PROMPT_LIBRARY", library, 0, (tx + 790, ty + 10))]
        ty += 620
    if finish:
        flib = g.node("PrimitiveStringMultiline", (tx, ty), (760, 560), [("value", finish_library(spec.get("grain")))],
                      what="FINISH LIBRARY: four lines per finish (lens, glow, flare, grain)")
        texts += [flib, g.set_("FINISH_LIBRARY", flib, 0, (tx + 790, ty + 10))]
    g.group("Texts the helper, the pickers and the finish use (edit to change them)", texts, G_HOOD)
    return models + texts


# ============================================================================
# Small shared pieces and a generic house layout (used by the elements, add-fx and comp workflows)
# ============================================================================

def lookup(g, x, y, prefix, choice, library, what):
    """Finds `prefix · <choice>:: words` in a library text and returns (nodes, the node whose output is the words).
    choice and library are nodes (Gets) with the choice string and the library text on output 0."""
    fmt = g.node("StringFormat", (x, y), (340, 130), [("f_string", f"^{prefix} · {{a}}::[ \\t]*(.*)$")], what=f"finds the {prefix} line", sockets=STR1)
    rx = g.node("RegexExtract", (x + 370, y), (340, 230),
                [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", True), ("multiline", True),
                 ("dotall", False), ("group_index", 1)], what=what)
    g.link(choice, 0, fmt, "values.a")
    g.link(library, 0, rx, "string", "STRING")
    g.link(fmt, 0, rx, "regex_pattern", "STRING")
    return [fmt, rx], rx


def luma_key(g, x, y, src, slot=0):
    """A soft brightness key for elements shot on black: alpha = 1 − (1 − R)(1 − G)(1 − B), core nodes only (never
    clips on the way, a little more opaque than the brightest channel). Returns (nodes, the mask node)."""
    nodes, inv = [], []
    for i, ch in enumerate(("red", "green", "blue")):
        m = g.node("ImageToMask", (x, y + i * 130), (300, 90), [("channel", ch)], what=f"the {ch} channel")
        iv = g.node("InvertMask", (x + 330, y + i * 130), (240, 60), [], what=f"1 − {ch}")
        g.link(src, slot, m, "image")
        g.link(m, 0, iv, "mask")
        nodes += [m, iv]
        inv.append(iv)
    m1 = g.node("MaskComposite", (x, y + 400), (300, 170), [("x", 0), ("y", 0), ("operation", "multiply")], what="(1 − R) × (1 − G)")
    m2 = g.node("MaskComposite", (x, y + 610), (300, 170), [("x", 0), ("y", 0), ("operation", "multiply")], what="× (1 − B)")
    key = g.node("InvertMask", (x + 330, y + 610), (240, 60), [], what="1 − that = the alpha")
    g.link(inv[0], 0, m1, "destination")
    g.link(inv[1], 0, m1, "source")
    g.link(m1, 0, m2, "destination")
    g.link(inv[2], 0, m2, "source")
    g.link(m2, 0, key, "mask")
    return nodes + [m1, m2, key], key


def house_workflow(rows, hood, steps, start, next_note=None, built=None, panel_title="CONTROL PANEL · everything you change is here",
                   extra_panels=(), license_=None):
    """START HERE | CONTROL PANEL (+ extra panels) | ① ② ③ … | Next →, with the models and texts row below.
    hood(g, y) → members (grouped by it); steps: [fn(g, x, y, num) → members]."""
    g = Graph()
    panel = control_panel(g, 0, 0, rows, title=panel_title)
    for title, prow in extra_panels:
        panel += control_panel(g, g.right(panel) + 120, 0, prow, title=title)
    hy = max(g.bottom(panel), STEPS_HEIGHT) + GAP
    below = hood(g, hy) if hood else []
    members = []
    for i, fn in enumerate(steps):
        members += fn(g, (g.right(members) if members else g.right(panel)) + GAP, 0, NUM[i])
    assert g.bottom(members) + 100 < hy, "the steps reach into the row below: raise STEPS_HEIGHT"
    if next_note:
        g.note((g.right(members) + GAP, 0), (560, 640), next_note, title="Next →")
    if built:
        g.note(((g.right(below) if below else 0) + GAP, hy), (640, 800), built, title="How this was built")
    g.note((-720, -60), (640, 1500), start + (f"\n\n**License:** {license_}" if license_ else "") + SAVE_AS, title="START HERE")
    return g


def body_step(title, note, names, body, w=None, h=220):
    """A step for house_workflow: a note across the top, the Gets of `names` on the left, then body(g, x, y0, gets) → nodes
    to their right. w: the note's width (default: as wide as the step)."""
    def step(g, x, y, num):
        y0 = y + h + 50
        gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)}
        nodes = body(g, x + 270, y0, gets)
        members = [*gets.values(), *nodes]
        members.insert(0, flow_note(g, x, y, w or (g.right(members) - x), note, h=h))
        g.group(f"{num} {title}", members, G_FLOW)
        return members
    return step


def models_hood(loaders, texts=(), title="Models · loaded once, nothing to change"):
    """A hood for house_workflow: loaders(g, x, y) → members (grouped grey), then optional texts: [(KEY, text, what)] as
    multiline nodes with Set KEY, grouped as the library."""
    def hood(g, y):
        models = loaders(g, 0, y)
        g.group(title, models, G_HOOD)
        members = list(models)
        tx = g.right(models) + 260
        for key, text, what in texts:
            n = g.node("PrimitiveStringMultiline", (tx, y), (760, 560), [("value", text)], what=what)
            made = [n, g.set_(key, n, 0, (tx + 790, y + 10))]
            g.group(f"{key.replace('_', ' ').title()} (edit to add your own)", made, G_HOOD)
            members += made
            tx += 1100
        return members
    return hood


# ============================================================================
# LTX-2.5 image to video (4-video, 6-mattes/elements)
# ============================================================================

LTX_REPO = "Lightricks/LTX-2.5"


def ltx_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads LTX-2.5, the video model", models=hf(LTX_REPO, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 140), (440, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  what="loads its text model (Gemma 4 12B)", models=hf(LTX_REPO, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 300), (440, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], what="the video VAE",
                  models=hf(LTX_REPO, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, y + 410), (440, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], what="the audio VAE",
                  models=hf(LTX_REPO, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    up = g.node("LatentUpscaleModelLoader", (x, y + 520), (440, 60), [("model_name", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")],
                what="the 2× latent upscaler", models=hf(LTX_REPO, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"))
    return [unet, clip, vvae, avae, up, g.set_("LTX_MODEL", unet, 0, (x + 470, y + 10)), g.set_("LTX_CLIP", clip, 0, (x + 470, y + 150)),
            g.set_("LTX_VVAE", vvae, 0, (x + 470, y + 310)), g.set_("LTX_AVAE", avae, 0, (x + 470, y + 420)), g.set_("LTX_UPSCALER", up, 0, (x + 470, y + 530))]


def ltx_i2v_step(g, x, y, num, src="STILL", prompt="MOTION_PROMPT", strength=0.7, negative="pc game, console game, video game, cartoon, childish, ugly",
                 title="Make it move (LTX-2.5)", note=None):
    """src (first frame) + prompt → Set FRAMES and AUDIO. LTX-2.5's two-pass image-to-video (the ComfyUI template's recipe):
    8 steps at half size, a 2× latent upscale, 3 refine steps. Reads DURATION (whole seconds), SIZE (megapixels), SEED."""
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate((src, prompt, "DURATION", "SIZE", "SEED", "LTX_MODEL", "LTX_CLIP",
                                                                  "LTX_VVAE", "LTX_AVAE", "LTX_UPSCALER"))}
    c1, c2, c3, c4, c5 = (x + 270 + 400 * i for i in range(5))
    scale = g.node("ImageScaleToTotalPixels", (c1, y0), (360, 160), [("upscale_method", "lanczos"), ("megapixels", 0.9), ("resolution_steps", 64)], what="first frame → SIZE")
    pre = g.node("LTXVPreprocess", (c1, y0 + 200), (360, 80), [("img_compression", 18)], what="light compression, like video")
    isize = g.node("GetImageSize", (c1, y0 + 320), (360, 100), [], what="its size")
    half_w = g.node("ComfyMathExpression", (c1, y0 + 460), (360, 110), [("expression", "a / 2")], what="half width", sockets=MATH1)
    half_h = g.node("ComfyMathExpression", (c1, y0 + 610), (360, 110), [("expression", "a / 2")], what="half height", sockets=MATH1)
    length = g.node("ComfyMathExpression", (c1, y0 + 760), (360, 110), [("expression", "a * 24 + 1")], what="frames = seconds × 24 + 1", sockets=MATH1)
    g.link(gets[src], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, pre, "image")
    g.link(scale, 0, isize, "image")
    g.link(isize, 0, half_w, "values.a")
    g.link(isize, 1, half_h, "values.a")
    g.link(gets["DURATION"], 0, length, "values.a")

    pos = g.node("CLIPTextEncode", (c2, y0), (360, 120), [("text", "")], what="reads the motion prompt")
    neg = g.node("CLIPTextEncode", (c2, y0 + 160), (360, 120), [("text", negative)], what="what to avoid")
    cond = g.node("LTXVConditioning", (c2, y0 + 320), (360, 100), [("frame_rate", 24.0)], what="24 fps")
    empty = g.node("EmptyLTXVLatentVideo", (c2, y0 + 460), (360, 150), [("width", 768), ("height", 512), ("length", 97), ("batch_size", 1)], what="empty video, half size")
    i2v1 = g.node("LTXVImgToVideoInplace", (c2, y0 + 650), (360, 130), [("strength", strength), ("bypass", False)], what=f"the first frame in ({strength})")
    aud = g.node("LTXVEmptyLatentAudio", (c2, y0 + 820), (360, 130), [("frames_number", 97), ("batch_size", 1)], what="empty sound track")
    fps = g.node("PrimitiveFloat", (c1, y0 + 910), (360, 80), [("value", 24.0)], what="24 fps")
    g.link(gets["LTX_CLIP"], 0, pos, "clip")
    g.link(gets[prompt], 0, pos, "text", "STRING")
    g.link(gets["LTX_CLIP"], 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(half_w, 1, empty, "width", "INT")
    g.link(half_h, 1, empty, "height", "INT")
    g.link(length, 1, empty, "length", "INT")
    g.link(gets["LTX_VVAE"], 0, i2v1, "vae")
    g.link(pre, 0, i2v1, "image")
    g.link(empty, 0, i2v1, "latent")
    g.link(gets["LTX_AVAE"], 0, aud, "audio_vae")
    g.link(length, 1, aud, "frames_number", "INT")
    g.link(fps, 0, aud, "frame_rate")

    cat1 = g.node("LTXVConcatAVLatent", (c3, y0), (360, 70), [], what="video + sound together")
    guide1 = g.node("LTXVDualCFGGuider", (c3, y0 + 110), (360, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)], what="follows the prompt")
    noise1 = g.node("RandomNoise", (c3, y0 + 280), (360, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    samp1 = g.node("KSamplerSelect", (c3, y0 + 410), (360, 60), [("sampler_name", "euler_ancestral")], what="euler ancestral")
    sig1 = g.node("ManualSigmas", (c3, y0 + 510), (360, 100), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], what="pass 1: 8 steps")
    sca1 = g.node("SamplerCustomAdvanced", (c3, y0 + 650), (360, 140), [], what="pass 1, half size")
    sep1 = g.node("LTXVSeparateAVLatent", (c3, y0 + 830), (360, 70), [], what="video and sound apart")
    g.link(i2v1, 0, cat1, "video_latent")
    g.link(aud, 0, cat1, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, guide1, "model")
    g.link(cond, 0, guide1, "positive")
    g.link(cond, 1, guide1, "negative")
    g.link(gets["SEED"], 0, noise1, "noise_seed", "INT")
    for a, b in ((noise1, "noise"), (guide1, "guider"), (samp1, "sampler"), (sig1, "sigmas"), (cat1, "latent_image")):
        g.link(a, 0, sca1, b)
    g.link(sca1, 0, sep1, "av_latent")

    ups = g.node("LTXVLatentUpsampler", (c4, y0), (360, 100), [], what="2× bigger, in latent space")
    i2v2 = g.node("LTXVImgToVideoInplace", (c4, y0 + 140), (360, 130), [("strength", 1.0), ("bypass", False)], what="the first frame again")
    cat2 = g.node("LTXVConcatAVLatent", (c4, y0 + 310), (360, 70), [], what="video + sound together")
    guide2 = g.node("LTXVDualCFGGuider", (c4, y0 + 420), (360, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)], what="follows the prompt")
    noise2 = g.node("RandomNoise", (c4, y0 + 590), (360, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="refine noise")
    samp2 = g.node("KSamplerSelect", (c4, y0 + 720), (360, 60), [("sampler_name", "euler_ancestral")], what="euler ancestral")
    sig2 = g.node("ManualSigmas", (c4, y0 + 820), (360, 100), [("sigmas", "0.85, 0.7250, 0.4219, 0.0")], what="pass 2: 3 refine steps")
    g.link(sep1, 0, ups, "samples")
    g.link(gets["LTX_UPSCALER"], 0, ups, "upscale_model")
    g.link(gets["LTX_VVAE"], 0, ups, "vae")
    g.link(gets["LTX_VVAE"], 0, i2v2, "vae")
    g.link(pre, 0, i2v2, "image")
    g.link(ups, 0, i2v2, "latent")
    g.link(i2v2, 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, guide2, "model")
    g.link(cond, 0, guide2, "positive")
    g.link(cond, 1, guide2, "negative")

    sca2 = g.node("SamplerCustomAdvanced", (c5, y0), (360, 140), [], what="pass 2, full size")
    sep2 = g.node("LTXVSeparateAVLatent", (c5, y0 + 180), (360, 70), [], what="video and sound apart")
    vdec = g.node("VAEDecodeTiled", (c5, y0 + 290), (360, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 16)],
                  what="the frames (tiled)")
    adec = g.node("LTXVAudioVAEDecode", (c5, y0 + 480), (360, 70), [], what="the sound")
    for a, b in ((noise2, "noise"), (guide2, "guider"), (samp2, "sampler"), (sig2, "sigmas"), (cat2, "latent_image")):
        g.link(a, 0, sca2, b)
    g.link(sca2, 0, sep2, "av_latent")
    g.link(sep2, 0, vdec, "samples")
    g.link(gets["LTX_VVAE"], 0, vdec, "vae")
    g.link(sep2, 1, adec, "samples")
    g.link(gets["LTX_AVAE"], 0, adec, "audio_vae")
    note = flow_note(g, x, y, c5 + 360 - x, note or """**LTX-2.5** turns the still into a clip **with sound**, in two passes (as in **4-video/image-to-video**): 8 steps at half size, a 2× upscale *in latent space*, then 3 refine steps at full size. The first frame is placed in both passes so the look stays the still's. **DURATION** seconds × 24 fps.""")
    members = [note, *gets.values(), scale, pre, isize, half_w, half_h, length, fps, pos, neg, cond, empty, i2v1, aud, cat1, guide1, noise1, samp1, sig1,
               sca1, sep1, ups, i2v2, cat2, guide2, noise2, samp2, sig2, sca2, sep2, vdec, adec,
               g.set_("FRAMES", vdec, 0, (c5, y0 + 600)), g.set_("AUDIO", adec, 0, (c5, y0 + 650))]
    g.group(f"{num} {title}", members, G_FLOW)
    return members




# ============================================================================
# The finish on generated shots (9-shots, 4-video)
# ============================================================================

FINISH_PANEL = "FINISH PANEL · the lens and film look"


def shot_hood(loaders, helper=None, finish=True, texts=()):
    """The models row: loaders, + the local prompt helper (helper = its instructions text), + Depth Pro 2 and BiRefNet
    (finish); then the texts: HELPER INSTRUCTIONS, the extra texts [(KEY, text, what)], the FINISH LIBRARY."""
    def all_loaders(g, x, y):
        m = loaders(g, x, y)
        if helper:
            m += helper_loader(g, x, g.bottom(m) + 80)
        if finish:
            m += depth_loader(g, x, g.bottom(m) + 80)
        return m
    t = ([("HELPER_INSTRUCTIONS", helper, "HELPER INSTRUCTIONS: what the prompt helper is told (Local and Qwen)")] if helper else []) + list(texts)
    if finish:
        t.append(("FINISH_LIBRARY", finish_library(), "FINISH LIBRARY: four lines per finish (lens, glow, flare, grain)"))
    return models_hood(all_loaders, t)


def finish_hood(loaders):
    return shot_hood(loaders)


def finish_steps(src, video):
    return [lambda g, x, y, n: defocus_step(g, x, y, src=src, video=video, title=f"{n} Defocus (DEFOCUS on)", free_first=True),
            lambda g, x, y, n: film_step(g, x, y, src="DEFOCUSED", title=f"{n} Film look (FINISH on)")]


def video_result_step(prefix, extra=None):
    """FINISHED + AUDIO → a video at 24 fps, saved to output/<prefix folder>/; extra(g, x, y) adds more to the group."""
    def step(g, x, y, num):
        gets = [g.get("FINISHED", (x, 0)), g.get("AUDIO", (x, 50))]
        make = g.node("CreateVideo", (x + 270, 0), (360, 130), defaults("CreateVideo", fps=24.0), what="frames + sound, 24 fps")
        save = g.node("SaveVideo", (x + 670, 0), (960, 660), [("filename_prefix", prefix), ("format", "auto"), ("format.codec", "auto")],
                      what=f"saved to output/{prefix.split('/')[0]}/")
        g.link(gets[0], 0, make, "images")
        g.link(gets[1], 0, make, "audio")
        g.link(make, 0, save, "video")
        members = gets + [make, save] + (extra(g, x, 760) if extra else [])
        g.group(f"{num} Result", members, G_RESULT)
        return members
    return step
