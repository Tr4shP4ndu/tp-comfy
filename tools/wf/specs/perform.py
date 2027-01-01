"""8-face-body/perform: your face drives a character. ComfyUI-MFM turns a clip of someone talking into a 3D head (Google's GNM),
and MiniMax H3 with the Face Motion LoRA films the character from a picture making the same expressions, on the same words."""
from blocks import body_step, helper_row, helper_text, house_workflow, prompt_step, shot_hood
from specs.face import two_video_result
from wf import WORKFLOWS, hf

H3, NRDX = "Comfy-Org/MiniMax-H3", "Alissonerdx/Minimax-H3-ComfyUI"
FM = "minimax_h3_face_motion_v1.0_ref2va_fro98_384p.safetensors"
GRID = "5 + 17 * ((max(5, a) - 5) // 17)"     # H3 makes 5, 22, 39 … 107, 124 frames
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]
PROMPT = ("she sits on a throne of dragon bones in a great stone hall at dawn, soft bright daylight from a tall window in front of her lights her whole face evenly, teal smoke and candles far behind her, "
          "and speaks quietly to someone in front of her")
# The LoRA's caption format; {a} is the shot
CAPTION = """face_motion:
subject_definitions:
<Subject 1> is the person in <Picture 1>, with the same face, hair and clothes.
detailed_description: Live-action, cinematic. [Shot 1] {a}
overall_soundscape: A person speaking in a quiet room.
non_diegetic_music: N/A
"""


def loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 reference-to-video (int8)", models=hf(H3, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    shift = g.node("MiniMaxH3SigmaShift", (x, y + 140), (440, 90), [("shift_video", 12.0), ("shift_audio", 3.0)], what="the model's own shift")
    att = g.node("ModelAttentionBackend", (x, y + 280), (440, 60), [("attention", "comfy kitchen attention")], what="the faster int8 attention")
    pika = g.node("LoraLoaderModelOnly", (x, y + 390), (440, 90), [("lora_name", "pika_h3_flex_ref2va_v1_bf16.safetensors"), ("strength_model", 1.0)],
                  what="Pika turbo: 6 steps", models=hf(H3, "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", "loras"))
    face = g.node("LoraLoaderModelOnly", (x, y + 530), (440, 90), [("lora_name", FM), ("strength_model", 1.0)],
                  what="Face Motion: follow the 3D head", models=hf(NRDX, f"loras/{FM}", "loras"))
    for a, b in ((unet, shift), (shift, att), (att, pika), (pika, face)):
        g.link(a, 0, b, "model")
    x2 = x + 760
    clip = g.node("CLIPLoader", (x2, y), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads the text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x2, y + 160), (440, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], what="the video VAE",
                  models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (x2, y + 270), (440, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], what="the audio VAE",
                  models=hf(H3, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    bir = g.node("LoadBackgroundRemovalModel", (x2, y + 380), (440, 60), [("bg_removal_name", "birefnet_v2_dis5k_bf16.safetensors")],
                 what="loads BiRefNet (cuts the character out)", models=hf("Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal"))
    return [unet, shift, att, pika, face, clip, vvae, avae, bir, g.set_("H3_MODEL", face, 0, (x + 470, y + 540)), g.set_("H3_CLIP", clip, 0, (x2 + 470, y + 10)),
            g.set_("H3_VVAE", vvae, 0, (x2 + 470, y + 170)), g.set_("H3_AVAE", avae, 0, (x2 + 470, y + 280)), g.set_("CUTOUT_MODEL", bir, 0, (x2 + 470, y + 390))]


def mesh_body(g, x, y, gets):
    size = g.node("ImageScaleToTotalPixels", (x, y), (380, 110), [("upscale_method", "lanczos"), ("megapixels", 0.5), ("resolution_steps", 32)],
                  what="the performance at the size of the shot")
    dims = g.node("GetImageSize", (x, y + 160), (380, 80), [], what="width, height, frames")
    n = g.node("ComfyMathExpression", (x, y + 290), (380, 130), [("expression", GRID)], what="frames H3 can make (5, 22, 39 … 107, 124)", sockets=M1)
    secs = g.node("ComfyMathExpression", (x, y + 470), (380, 130), [("expression", "a / 24")], what="that length in seconds", sockets=M1)
    cut = g.node("ImageFromBatch", (x, y + 650), (380, 90), [("batch_index", 0), ("length", 107)], what="the performance, cut to it")
    snd = g.node("TrimAudioDuration", (x, y + 790), (380, 90), [("start_index", 0.0), ("duration", 4.46)], what="the voice, cut to it")
    mesh = g.node("MFM_MeshPicker", (x + 430, y), (520, 900),
                  [("fps", 24.0), ("sam_model", "sam/sam3.1_multiplex_fp16.safetensors"), ("prompt", "person"), ("threshold", 0.3), ("color_mode", "per_person"),
                   ("person_colors", True), ("cal_steps", 300), ("temp_steps", 600), ("max_width", 1024), ("fast_landmarks", False), ("keep_models_loaded", False),
                   ("selection", "{}"), ("unload_model", True), ("expression_freedom", 2.0), ("temporal_smoothing", 0.6), ("when_lost", "hide"), ("shot_cuts", True),
                   ("identity_mode", "original"), ("prior_std", 0.8), ("prior_seed", 42), ("body_neck_cut", 1.6), ("mesh_background", "black"),
                   ("identity_marker", "off"), ("landmarks_2d", "off"), ("max_people", 1), ("body_mode", "head_only"), ("hands_mode", "full"),
                   ("landmark_model", "edge_xxs"), ("gmr_expression_init", False), ("backend", "pytorch")],
                  what="the face becomes a 3D head, frame by frame", models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    check = g.node("CreateVideo", (x + 1000, y), (380, 130), [("fps", 24.0)], what="the 3D head over the performance")
    show = g.node("SaveVideo", (x + 1000, y + 180), (640, 480), [("filename_prefix", "face/performed_check"), ("format", "auto"), ("format.codec", "auto")],
                  what="CHECK: does the head sit on the face and move with it?")
    g.link(gets["PERFORMANCE"], 0, size, "image")
    g.link(gets["SIZE"], 0, size, "megapixels", "FLOAT")
    g.link(size, 0, dims, "image")
    g.link(dims, 2, n, "values.a")
    g.link(n, 1, secs, "values.a")
    g.link(size, 0, cut, "image")
    g.link(n, 1, cut, "length", "INT")
    g.link(gets["VOICE"], 0, snd, "audio")
    g.link(secs, 0, snd, "duration", "FLOAT")
    g.link(cut, 0, mesh, "images")
    g.link(mesh, 1, check, "images")
    g.link(snd, 0, check, "audio")
    g.link(check, 0, show, "video")
    sx = x + 1000
    return [size, dims, n, secs, cut, snd, mesh, check, show, *[g.set_(k, s, i, (sx + dx, y + 710 + dy)) for k, s, i, dx, dy in (
        ("HEAD", mesh, 0, 0, 0), ("ACTOR", cut, 0, 0, 50), ("ACTOR_VOICE", snd, 0, 0, 100), ("WIDTH", dims, 0, 280, 0), ("HEIGHT", dims, 1, 280, 50), ("LENGTH", n, 1, 280, 100))]]


def shot_body(g, x, y, gets):
    cutout = g.node("MFM_ReferenceBackground", (x, y), (400, 80), [("background", "white")], what="the character on plain white")
    keep = g.node("ComfySwitchNode", (x, y + 130), (400, 100), [("switch", False)], what="KEEP PLACE on = the picture as it is")
    ref = g.node("ImageScaleToTotalPixels", (x, y + 280), (400, 110), [("upscale_method", "lanczos"), ("megapixels", 0.5), ("resolution_steps", 32)], what="the character at half a megapixel")
    cap = g.node("StringFormat", (x, y + 440), (400, 260), [("f_string", CAPTION)], what="your shot in the LoRA's caption format",
                 sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}])
    r2v = g.node("MiniMaxH3ReferenceToVideo", (x + 450, y), (400, 300), [("prompt", ""), ("width", 864), ("height", 576), ("length", 107), ("ref_image_size", "match")],
                 what="the character + the shot", sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}, {"name": "audio_vae", "type": "VAE", "shape": 7},
                                                            {"name": "ref_images.ref_image_0", "type": "IMAGE", "shape": 7, "label": "ref_image_0"}])
    empty = g.node("EmptyMiniMaxH3LatentAV", (x + 450, y + 350), (400, 120), [("width", 864), ("height", 576), ("length", 107)], what="an empty shot, same size and length")
    guide = g.node("MiniMaxH3AddGuide", (x + 450, y + 520), (400, 180), [("frame_idx", 0)], what="the 3D head and the voice, frame by frame")
    zero = g.node("ConditioningZeroOut", (x + 900, y), (380, 50), [], what="empty negative")
    cfg = g.node("CFGGuider", (x + 900, y + 100), (380, 100), [("cfg", 1.0)], what="CFG 1")
    noise = g.node("RandomNoise", (x + 900, y + 250), (380, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    sel = g.node("KSamplerSelect", (x + 900, y + 390), (380, 60), [("sampler_name", "lcm")], what="lcm")
    sig = g.node("ManualSigmas", (x + 900, y + 500), (380, 60), [("sigmas", "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0")], what="the turbo's 6 steps")
    run = g.node("SamplerCustomAdvanced", (x + 1330, y), (380, 140), [], what="films the shot")
    split = g.node("LTXVSeparateAVLatent", (x + 1330, y + 190), (380, 60), [], what="picture | sound")
    dec = g.node("VAEDecode", (x + 1330, y + 300), (380, 50), [], what="the frames")
    out = g.node("CreateVideo", (x + 1330, y + 400), (380, 130), [("fps", 24.0)], what="the shot with your own voice track")
    st = [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "black")]
    s1 = g.node("ImageStitch", (x + 1760, y), (360, 170), st, what="you | the 3D head")
    s2 = g.node("ImageStitch", (x + 1760, y + 220), (360, 170), st, what="… | the shot")
    cmp_ = g.node("CreateVideo", (x + 1760, y + 440), (360, 130), [("fps", 24.0)], what="all three side by side")
    L = g.link
    L(gets["CHARACTER"], 0, cutout, "image"); L(gets["CUTOUT_MODEL"], 0, cutout, "bg_model")
    L(cutout, 0, keep, "on_false"); L(gets["CHARACTER"], 0, keep, "on_true"); L(gets["KEEP_PLACE"], 0, keep, "switch", "BOOLEAN")
    L(keep, 0, ref, "image"); L(gets["FINAL_PROMPT"], 0, cap, "values.a")
    L(gets["H3_CLIP"], 0, r2v, "clip"); L(gets["H3_VVAE"], 0, r2v, "vae"); L(gets["H3_AVAE"], 0, r2v, "audio_vae"); L(ref, 0, r2v, "ref_images.ref_image_0")
    L(cap, 0, r2v, "prompt", "STRING")
    for n in (r2v, empty):
        L(gets["WIDTH"], 0, n, "width", "INT"); L(gets["HEIGHT"], 0, n, "height", "INT"); L(gets["LENGTH"], 0, n, "length", "INT")
    L(r2v, 0, guide, "positive"); L(empty, 0, guide, "latent"); L(gets["H3_VVAE"], 0, guide, "vae"); L(gets["H3_AVAE"], 0, guide, "audio_vae")
    L(gets["HEAD"], 0, guide, "image"); L(gets["ACTOR_VOICE"], 0, guide, "audio")
    L(guide, 0, zero, "conditioning"); L(gets["H3_MODEL"], 0, cfg, "model"); L(guide, 0, cfg, "positive"); L(zero, 0, cfg, "negative")
    L(gets["SEED"], 0, noise, "noise_seed", "INT")
    for a, b in ((noise, "noise"), (cfg, "guider"), (sel, "sampler"), (sig, "sigmas"), (empty, "latent_image")):
        L(a, 0, run, b)
    L(run, 0, split, "av_latent"); L(split, 0, dec, "samples"); L(gets["H3_VVAE"], 0, dec, "vae")
    L(dec, 0, out, "images"); L(gets["ACTOR_VOICE"], 0, out, "audio")
    L(gets["ACTOR"], 0, s1, "image1"); L(gets["HEAD"], 0, s1, "image2"); L(s1, 0, s2, "image1"); L(dec, 0, s2, "image2")
    L(s2, 0, cmp_, "images"); L(gets["ACTOR_VOICE"], 0, cmp_, "audio")
    return [cutout, keep, ref, cap, r2v, empty, guide, zero, cfg, noise, sel, sig, run, split, dec, out, s1, s2, cmp_,
            g.set_("RESULT", out, 0, (x + 1330, y + 580)), g.set_("COMPARE", cmp_, 0, (x + 1760, y + 620))]


def perform():
    rows = [("The performance", """**PERFORMANCE**: a clip of someone acting or talking, **with sound**. A phone or webcam is fine. Glasses and a beard are fine too.

- **One face**, facing the camera, well lit, not tiny.
- The character copies the expressions, the blinks, where the eyes look, the head and the mouth.
- The character also **sits in the same spot of the frame**, and the shot takes the clip's shape.

*frame_load_cap*: how much is used. **124** = about 5 seconds, **243** = 10. The rest of the clip is ignored.""", 700,
             [("PERFORMANCE", "VHS_LoadVideo", 640, [("video", "face_hunter.mp4"), ("force_rate", 24), ("custom_width", 0), ("custom_height", 0), ("frame_load_cap", 124),
                                                     ("skip_first_frames", 0), ("select_every_nth", 1), ("format", "None")], "someone talking to the camera",
               [("PERFORMANCE", 0), ("VOICE", 2)])]),
            ("The character", """**CHARACTER**: one picture of who should perform it. A clear **face close-up** or a waist-up portrait works best. A real-looking human: cartoons and creatures follow badly.

**KEEP PLACE**: off (default) = the picture's background is removed and **your prompt decides the place**. On = the picture goes in whole, so its place can come along.""", 620,
             [("CHARACTER", "LoadImage", 420, [("image", "perform_oracle.jpg"), ("upload", "image")], "who performs it", None),
              ("KEEP_PLACE", "PrimitiveBoolean", 70, [("value", False)], "on = keep the picture's background", None)]),
            ("The shot", """**PROMPT**: where they are and the light: *she sits by a rainy train window at dusk, talking to someone*. With the **PROMPT HELPER** on, an idea is enough.

Leave out expressions and head moves: they come from the performance.""", 360,
             [("PROMPT", "PrimitiveStringMultiline", 220, [("value", PROMPT)], "the place and the light (an idea is enough)", None)]),
            helper_row("Type a place and a mood and it **looks at your character** and writes the full shot: their face, hair and clothes, the place, the light."),
            ("Size and take", """**SIZE**: megapixels. **0.5** is quick and close to what the LoRA was trained on. 0.9 is sharper and slower.

**SEED**: another take, with the same acting.""", 300,
             [("SIZE", "PrimitiveFloat", 90, [("value", 0.5)], "megapixels", None),
              ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "another take", None)])]
    g = house_workflow(
        rows, shot_hood(loaders, helper=helper_text("perform_helper"), finish=False),
        [body_step("Turn the face into a 3D head", """**MFM Mesh Picker** finds the person (SAM 3.1), then fits **Google's GNM** head to the face in every frame: expression, eyes, tongue and head angle. Only this 3D head and the sound go on to the video model, **never the performer's own face**.

**Check the preview**: the blue head should sit on the face and open its mouth on the words. More than one person in the clip? Press *Load frames* on the node and click the right one.""",
                   ("PERFORMANCE", "VOICE", "SIZE"), mesh_body, h=260),
         lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Write the prompt", image="CHARACTER", canvas=False, what_for="the shot"),
         body_step("Film the character (MiniMax H3)", """**MiniMax H3** gets the character's picture and your shot, with the 3D head and the voice pinned to every frame. The **Face Motion LoRA** teaches it to turn that head into the character. **Pika turbo** does it in 6 steps. The final video uses the performance's **original sound**.""",
                   ("CHARACTER", "KEEP_PLACE", "FINAL_PROMPT", "HEAD", "ACTOR", "ACTOR_VOICE", "WIDTH", "HEIGHT", "LENGTH", "SEED", "H3_MODEL", "H3_CLIP", "H3_VVAE", "H3_AVAE", "CUTOUT_MODEL"),
                   shot_body),
         two_video_result("face/performed", "the shot (saved)", "face/performed_compare", "performance | 3D head | shot (saved)")],
        """# Perform a character · your face drives them

Film yourself saying a line, pick a **picture of a character**, and they perform it: **your expressions, your timing, your voice**, in a place you describe.

## Read it left to right
1. **CONTROL PANEL**: the PERFORMANCE, the CHARACTER, the PROMPT (a place and a mood).
2. **① Turn the face into a 3D head** → **② Write the prompt** → **③ Film the character** → **④ Result** (`output/face/`), with a side-by-side to judge the acting.

About **2½ to 3½ minutes** for 4.5 seconds of video on the RTX 3090 (measured 2026-12-27; the helper and the first model load are the difference).

**Only perform people you have permission to use**: yourself, a consenting actor, or someone invented.

## Which one do I need?
- **This one**: a new shot that copies an acting performance.
- **8-face-body/replace**: swap a whole person inside an existing video, body included.
- **8-face-body/lipsync**: keep the video, change the words.""",
        next_note="""## Next →

- **Bigger**: **7-finish/upscale-video**.
- **The film look** (lens, grain, background blur): **7-finish/lens-film-finish**.
- **Another voice**: the shot keeps the performer's voice. Change it in a voice tool and lay the new track over the video: the timing stays.""",
        built="""## How this was built

The **Face Motion** workflow by alisson-anjos (*NRDX*) for MiniMax H3, with their **ComfyUI-MFM** nodes, which bring **Google's GNM** head model to ComfyUI. In the house layout, for one person, with the prompt helper.

**Two LoRAs were compared** on the same clip, 2026-12-27. Both followed the mouth, eyes and brows well. The **384p** one (used here) also followed the prompt's place; the 512p one put the character in a living room nobody asked for.

**Try this**: *expression_freedom* 3 for big faces; *Face Motion* strength 1.3 if the acting is too weak.""",
        license_="MFM nodes: Apache 2.0; GNM: Apache 2.0 (Google); MiniMax H3 and Pika turbo: MiniMax Community License (revenue cap); Face Motion LoRA: experimental, its author states no separate licence; SAM 3.1: SAM License.")
    return g


def build():
    return [(WORKFLOWS / "8-face-body/perform/Perform a character (MiniMax H3 Face Motion).json", perform())]
