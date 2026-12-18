"""9-shots: character and environment sheets combined into a new image (Qwen Image 2.1) or a video (MiniMax H3 reference-to-video, LTX-2.5 Ingredients IC-LoRA)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
CHARACTER, PLACE = "shots_character_sheet.jpg", "shots_place.jpg"
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]

IMAGE_PROMPT = ("Use the second image only as a reference for the character: the young woman with a short black bob, the long yellow hooded raincoat, "
                "the green backpack and the black rubber boots. Show her in the library of the first image: she sits at the long wooden reading table, "
                "hood down, reading an old leather book by lamplight, her backpack on the chair beside her. Keep the room exactly as in the first image. "
                "Cinematic, photorealistic, warm light.")
VIDEO_PROMPT = ("<Picture 1> is a character sheet of Maya, a young woman with a short black bob in a long yellow hooded raincoat, a green backpack and "
                "black rubber boots. <Picture 2> is an old library with tall wooden bookshelves and a long reading table.\n"
                "Cinematic shot: Maya walks into the library of <Picture 2>, pushes her wet hood back, looks up at the towering shelves in wonder and smiles. "
                "Slow dolly-in, warm lamplight, dust floating in the air. Photorealistic.\n"
                "Sound: rain outside, creaking floorboards, her soft amazed breath.")


def references(g, place_note, char_note):
    n1 = g.note((0, 0), (400, 420), char_note, title="Character")
    char = g.node("LoadImage", (CX, 0), (520, 420), [("image", CHARACTER), ("upload", "image")], title="CHARACTER (a sheet or a picture)", style=USER)
    s1 = g.set_("CHARACTER", char, 0, (CX, 450))
    g.group("① Character", [n1, char, s1], G_STEP)
    y = 600
    n2 = g.note((0, y), (400, 420), place_note, title="Place")
    place = g.node("LoadImage", (CX, y), (520, 420), [("image", PLACE), ("upload", "image")], title="PLACE", style=USER)
    s2 = g.set_("PLACE", place, 0, (CX, y + 450))
    g.group("② Place", [n2, place, s2], G_STEP)


def shot_image():
    g = Graph()
    g.note((-660, -60), (600, 1200), """# Shot from sheets · a new image

Your **character** (from **5-sheets/character-sheet**) and your **place** (a view from **5-sheets/environment-sheet**, or any picture) become **one new shot** that you describe. The sheets keep the character and the room the same from shot to shot: that's what makes a sequence look like one film.

## How to use it
1. **① Character**: the whole character sheet works best: every angle and the close-up tell the model who she is.
2. **② Place**: one view of the location. **The camera comes from this picture**, so for a reverse shot or a top-down, use that panel of your environment sheet.
3. **③ The shot**: what happens.
4. **Run**: ~25 s. Saved to `output/shots/`.

Then animate it in **4-video**, or make the shot as video directly in **9-shots/shot-video**.""", title="START HERE")
    references(g, """**Where it happens.** One view (not the whole sheet: a sheet as the place would come out as a sheet).

The new image keeps this picture's **camera, layout and size**, so it's the "set" you're shooting on.""",
               """**Who it is.** The full character sheet (front, side, back, close-up) gives the strongest likeness. A single clean picture also works.

It's only a reference: the character's pose and framing come from your prompt.""")
    y = 1200
    n3 = g.note((0, y), (400, 480), """**SHOT**: say which image is which (*the first image* = place, *the second image* = character), what she does, and **"keep the room exactly as in the first image"**. Name the outfit details you care about.

**WORK SIZE**: how big the references are read (1024 is the model's home; 1536 holds more detail, ~2× slower).

**SEED**: another take.""", title="The shot")
    shot = g.node("PrimitiveStringMultiline", (CX, y), (520, 280), [("value", IMAGE_PROMPT)], title="SHOT", style=USER)
    size = g.node("PrimitiveInt", (CX, y + 320), (520, 90), [("value", 1024), ("control_after_generate", "fixed")], title="WORK SIZE", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 450), (520, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets = [g.set_("SHOT", shot, 0, (CX, y + 580)), g.set_("WORK_SIZE", size, 0, (CX + 260, y + 580)), g.set_("SEED", seed, 0, (CX, y + 630))]
    g.group("③ The shot", [n3, shot, size, seed] + sets, G_STEP)

    HY = 2000
    unet = g.node("UNETLoader", (0, HY), (420, 90), [("unet_name", "qwen_image_2.1_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "diffusion_models"))
    cache = g.node("QwenImage21Cache", (0, HY + 130), (420, 100), [("device", "auto"), ("dtype", "default")], title="Qwen 2.1 cache (speed-up)")
    clip = g.node("CLIPLoader", (0, HY + 270), (420, 110), [("clip_name", "qwen3vl_8b_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf("Comfy-Org/Qwen-Image-2.1", "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (0, HY + 420), (420, 60), [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")],
                 models=hf("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"))
    g.link(unet, 0, cache, "model")
    x = 470
    gp, gc, gt, gw, gs = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("PLACE", "CHARACTER", "SHOT", "WORK_SIZE", "SEED")))
    x = 730
    enc = g.node("TextEncodeQwenImage21", (x, HY), (400, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 title="Encode: place (1) + character (2) + shot",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (x, HY + 260), (400, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0), ("sampler_name", "euler"),
                                                       ("scheduler", "simple"), ("denoise", 1.0)], title="Sample · 25 steps")
    dec = g.node("VAEDecode", (x, HY + 600), (400, 50), [])
    g.link(clip, 0, enc, "clip")
    g.link(gp, 0, enc, "images.image_1")
    g.link(gc, 0, enc, "images.image_2")
    g.link(vae, 0, enc, "vae")
    g.link(gt, 0, enc, "prompt", "STRING")
    g.link(gw, 0, enc, "resolution", "INT")
    g.link(cache, 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    g.link(gs, 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    refs = g.node("ImageStitch", (x + 440, HY), (340, 160), [("direction", "down"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")],
                  title="Place over character")
    strip = g.node("ImageStitch", (x + 440, HY + 200), (340, 160), [("direction", "left"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")],
                   title="References | shot")
    g.link(gp, 0, refs, "image1")
    g.link(gc, 0, refs, "image2")
    g.link(dec, 0, strip, "image1")
    g.link(refs, 0, strip, "image2")
    outs = [g.set_("SHOT_IMAGE", dec, 0, (x, HY + 690)), g.set_("STRIP", strip, 0, (x + 440, HY + 400))]
    g.group("Model · Qwen Image 2.1 (two references)", [unet, cache, clip, vae, gp, gc, gt, gw, gs, enc, ks, dec, refs, strip] + outs, G_HOOD)

    RX = 1060
    r1, r2 = g.get("SHOT_IMAGE", (RX, 0)), g.get("STRIP", (RX, 1140))
    save = g.node("SaveImage", (RX + 260, 0), (1000, 1080), [("filename_prefix", "shots/shot")], title="RESULT (saved to output/shots/)")
    prev = g.node("PreviewImage", (RX + 260, 1140), (1000, 600), [], title="References → shot")
    g.link(r1, 0, save, "images")
    g.link(r2, 0, prev, "images")
    g.group("④ Result", [r1, r2, save, prev], G_RESULT)
    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Qwen Image 2.1** reads both pictures and the SHOT text with its vision-language encoder (Qwen3-VL), and also gets them as latents. *Image 1* (the place) also sets the **size** of the new image.
- **25 steps** at CFG 1 (the model is distilled for it); the 2.1 cache skips repeated work between steps.
- A strip of the references next to the shot is shown below the result, to compare likeness.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Qwen Research License (Qwen Image 2.1: research and non-commercial use).",
        "built_note": """## How this was built

The **2-edit/edit** workflow with its reference route always on: the same Qwen Image 2.1 encoder takes up to 16 images, here the place first (so it sets the frame) and the character sheet second.

**Why a sheet**: a single picture shows one side of her; the sheet shows front, side, back and a close-up, so the model keeps the face and outfit when she turns.

**Try this**: the environment sheet's REVERSE or TOP-DOWN panel as PLACE (same room, new camera); a third image as a prop (add an *image_3* input to the encoder and say "the lamp from the third image").""",
        "next_note": """## Next →

- **Make it move**: **4-video** with this shot as the start frame.
- **Straight to video from the sheets**: **9-shots/shot-video**.
- **Fix a detail**: **2-edit/edit**.

Results: `output/shots/`.""",
    }, hood_y=HY, right_x=RX + 1340)
    return g


def shot_video():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# Shot from sheets · straight to video

MiniMax H3 **reference-to-video**: the character sheet and a place picture go in as references, you describe the shot, and out comes a video **with sound** in which the character and the place match your references. No start frame needed: the model directs the shot.

## How to use it
1. **① Character**: the character sheet.
2. **② Place**: a picture of the location.
3. **③ The shot**: describe it, calling the references **<Picture 1>** (character) and **<Picture 2>** (place). Add a *Sound:* line.
4. **④ Length and quality**: seconds, size, FAST, seed.
5. **Run**: about 1 minute for 5 s with FAST (3090).

Compared with **shot-image → 4-video**: freer camera and action, less control over the exact first frame.""", title="START HERE")
    references(g, """**Where it happens**: a view of the location, or the whole environment sheet. It's **<Picture 2>** in the prompt.

Unlike shot-image, the camera is free: describe it in the prompt.""",
               """**Who it is**: the character sheet. It's **<Picture 1>** in the prompt.

References are read in the order they're connected: character first, place second.""")
    y = 1200
    n3 = g.note((0, y), (400, 440), """**SHOT**: describe each reference once ("<Picture 1> is a character sheet of Maya…"), then the action, camera and light, then **Sound:**.

H3 is sensitive to wording: be explicit about which reference drives what (who, where).

You can write several **CUT 1: … CUT 2: …** in one prompt for an edited sequence.""", title="The shot")
    shot = g.node("PrimitiveStringMultiline", (CX, y), (520, 360), [("value", VIDEO_PROMPT)], title="SHOT", style=USER)
    s_shot = g.set_("SHOT", shot, 0, (CX, y + 390))
    g.group("③ The shot", [n3, shot, s_shot], G_STEP)

    y = 1800
    n4 = g.note((0, y), (400, 470), """**DURATION**: seconds (5 is the sweet spot; the model is trained for ~5–15 s).

**SIZE**: 0.4 megapixels (864×480 at 16:9) is quick; 0.98 is the official 768p and about 3× slower.

**FAST** (default on): the 4-step turbo LoRA, ~1 min. Off = 20 steps, ~3 min: richer light, same likeness.

**SEED**: another take.""", title="Length and quality")
    dur = g.node("PrimitiveFloat", (CX, y), (520, 80), [("value", 5.0)], title="DURATION (seconds)", style=USER)
    res = g.node("ResolutionSelector", (CX, y + 120), (520, 190), [("aspect_ratio", "16:9 (Widescreen)"), ("megapixels", 0.4), ("multiple", 32)], title="SIZE", style=USER)
    fast = g.node("PrimitiveBoolean", (CX, y + 350), (520, 70), [("value", True)], title="FAST (4-step LoRA)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 460), (520, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets = [g.set_("DURATION", dur, 0, (CX, y + 590)), g.set_("WIDTH", res, 0, (CX + 260, y + 590)), g.set_("HEIGHT", res, 1, (CX, y + 640)),
            g.set_("FAST", fast, 0, (CX + 260, y + 640)), g.set_("SEED", seed, 0, (CX, y + 690))]
    g.group("④ Length and quality", [n4, dur, res, fast, seed] + sets, G_STEP)

    HY = 2640
    x = 0
    gets = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("CHARACTER", "PLACE", "SHOT", "DURATION", "WIDTH", "HEIGHT", "FAST", "SEED"))}
    x = 260
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  title="MiniMax H3 ref2va (int8)", models=hf("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (x, HY + 130), (420, 90), [("lora_name", "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"), ("strength_model", 1.0)],
                  title="Turbo LoRA (4 steps)", models=hf("Comfy-Org/MiniMax-H3", "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "loras"))
    msw = g.node("ComfySwitchNode", (x, HY + 260), (420, 100), [("switch", True)], title="FAST? turbo : base")
    clip = g.node("CLIPLoader", (x, HY + 400), (420, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  title="Qwen3-VL 32B text encoder (int8)",
                  models=hf("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, HY + 550), (420, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], title="Video VAE",
                  models=hf("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (x, HY + 650), (420, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], title="Audio VAE",
                  models=hf("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    g.link(unet, 0, lora, "model")
    g.link(unet, 0, msw, "on_false")
    g.link(lora, 0, msw, "on_true")
    g.link(gets["FAST"], 0, msw, "switch", "BOOLEAN")

    x = 720
    frames = g.node("ComfyMathExpression", (x, HY), (380, 120), [("expression", "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17")],
                    title="frames (24 fps, steps of 17)", sockets=M1)
    ref2v = g.node("MiniMaxH3ReferenceToVideo", (x, HY + 160), (380, 300), [("prompt", ""), ("width", 864), ("height", 480), ("length", 124), ("ref_image_size", "match")],
                   title="H3 reference to video", sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7},
                                                           {"name": "audio_vae", "type": "VAE", "shape": 7},
                                                           {"name": "ref_images.ref_image_0", "type": "IMAGE", "shape": 7, "label": "ref_image_0"},
                                                           {"name": "ref_images.ref_image_1", "type": "IMAGE", "shape": 7, "label": "ref_image_1"}])
    st_q = g.node("PrimitiveInt", (x, HY + 500), (180, 80), [("value", 20)], title="steps (base)")
    st_f = g.node("PrimitiveInt", (x + 200, HY + 500), (180, 80), [("value", 4)], title="steps (turbo)")
    ssw = g.node("ComfySwitchNode", (x, HY + 620), (380, 100), [("switch", True)], title="FAST? 4 : 20 steps")
    g.link(gets["DURATION"], 0, frames, "values.a", "FLOAT")
    g.link(clip, 0, ref2v, "clip")
    g.link(vvae, 0, ref2v, "vae")
    g.link(avae, 0, ref2v, "audio_vae")
    g.link(gets["CHARACTER"], 0, ref2v, "ref_images.ref_image_0")
    g.link(gets["PLACE"], 0, ref2v, "ref_images.ref_image_1")
    g.link(gets["SHOT"], 0, ref2v, "prompt", "STRING")
    g.link(gets["WIDTH"], 0, ref2v, "width", "INT")
    g.link(gets["HEIGHT"], 0, ref2v, "height", "INT")
    g.link(frames, 1, ref2v, "length", "INT")
    g.link(st_q, 0, ssw, "on_false")
    g.link(st_f, 0, ssw, "on_true")
    g.link(gets["FAST"], 0, ssw, "switch", "BOOLEAN")

    x = 1140
    sched = g.node("BasicScheduler", (x, HY), (360, 130), [("scheduler", "simple"), ("steps", 4), ("denoise", 1.0)], title="Schedule (simple)")
    guide = g.node("BasicGuider", (x, HY + 170), (360, 70), [])
    noise = g.node("RandomNoise", (x, HY + 280), (360, 90), [("noise_seed", 7), ("control_after_generate", "fixed")])
    sel = g.node("KSamplerSelect", (x, HY + 410), (360, 60), [("sampler_name", "res_multistep")])
    samp = g.node("SamplerCustomAdvanced", (x, HY + 510), (360, 120), [])
    vdec = g.node("VAEDecode", (x, HY + 670), (360, 50), [])
    adec = g.node("VAEDecodeAudio", (x, HY + 760), (360, 50), [])
    video = g.node("CreateVideo", (x, HY + 850), (360, 100), [("fps", 24.0)], title="Picture + sound")
    g.link(msw, 0, sched, "model")
    g.link(ssw, 0, sched, "steps", "INT")
    g.link(msw, 0, guide, "model")
    g.link(ref2v, 0, guide, "conditioning")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    g.link(noise, 0, samp, "noise")
    g.link(guide, 0, samp, "guider")
    g.link(sel, 0, samp, "sampler")
    g.link(sched, 0, samp, "sigmas")
    g.link(ref2v, 1, samp, "latent_image")
    g.link(samp, 0, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(samp, 0, adec, "samples")
    g.link(avae, 0, adec, "vae")
    g.link(vdec, 0, video, "images")
    g.link(adec, 0, video, "audio")
    s_v = g.set_("VIDEO_OUT", video, 0, (x, HY + 990))
    g.group("Model · MiniMax H3 reference to video", list(gets.values()) + [unet, lora, msw, clip, vvae, avae, frames, ref2v, st_q, st_f, ssw,
                                                                          sched, guide, noise, sel, samp, vdec, adec, video, s_v], G_HOOD)

    RX = 1060
    r = g.get("VIDEO_OUT", (RX, 0))
    save = g.node("SaveVideo", (RX + 260, 0), (1000, 640), [("filename_prefix", "shots/shot"), ("format", "auto"), ("format.codec", "auto")],
                  title="RESULT (saved to output/shots/)")
    g.link(r, 0, save, "video")
    g.group("⑤ Result", [r, save], G_RESULT)
    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **References**: H3's *reference to video* node puts the pictures (up to 9, plus reference videos and audio) into the text encoder and, through the VAE, into the latent sequence, where they ride along every step. `ref_image_size: match` shrinks them to the video's size (faster); `max` keeps them big (better likeness, slower).
- **Model**: the *ref2va* H3 weights (different from the image-to-video ones in **4-video**) with the 4-step turbo LoRA when FAST.
- **Sampling** with *res_multistep* on a *simple* schedule, with no CFG (Basic Guider), then video and audio are decoded from the same latent and muxed.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "MiniMax H3 model license.",
        "built_note": """## How this was built

ComfyUI's template **MiniMax H3 Reference to Video**, rebuilt in the house layout. Changed: the int8 32B text encoder instead of NVFP4 (that one needs an RTX 50), FAST on by default, and two image references (character, place) with the tags explained in the prompt.

The node also takes **reference videos** (a motion or camera move to copy) and **reference audio** (a voice to use): add *ref_video_0* / *ref_audio_0* inputs to it and tag them **<Video 1>** / **<Audio 1>**.

**Try this**: two cuts in one prompt ("CUT 1: wide… CUT 2: close-up of her face…"); ref_image_size *max* for a closer likeness; SIZE 0.98 for 768p.""",
        "next_note": """## Next →

- **Upscale**: **7-finish/upscale-video**.
- **Matte her out**: **6-mattes**.
- **A precise first frame instead**: **9-shots/shot-image** → **4-video**.

Results: `output/shots/`.""",
    }, hood_y=HY, right_x=RX + 1340)
    return g


LTX_PROMPT = ("The reference sheet shows, at the top, an old library with tall dark wooden bookshelves, a spiral staircase, green reading lamps and tall arched windows; "
              "at the bottom, Maya, a young woman with a short black bob in a long bright yellow hooded raincoat, a green backpack and black rubber boots, seen from the "
              "front, side and back with close-ups of her face.\n"
              "Cinematic shot in the library from the top of the sheet: Maya from the bottom of the sheet walks between the bookshelves towards the camera, pushes her wet "
              "hood back and looks up at the shelves with a smile. Slow dolly-in, warm lamplight and window light, dust in the air. Rain patters on the windows, "
              "her footsteps creak on the wooden floor.")


def shot_video_ltx():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# Shot from sheets · video with LTX-2.5 Ingredients

The same idea as the MiniMax H3 version, through a different door: Lightricks' **Ingredients IC-LoRA** reads **one reference sheet** (characters, props, wardrobe, a location laid out side by side) and keeps it in view on every frame while it generates the shot, with sound.

Here the sheet is made for you: the **place** on top, the **character sheet** below, fitted onto a white 16:9 page.

## How to use it
1. **① Character** and **② Place**: as in the other shot workflows.
2. **③ The shot**: describe the elements **by their position on the sheet** (*the library at the top*, *Maya at the bottom*), then the action, camera and sound.
3. **④ Length**: seconds, and SEED.
4. **Run**. About 3 min for 5 s at 960 × 544 (RTX 3090). The sound comes out quiet: raise it in your editor.

Compare it with **shot-video** (MiniMax H3): same sheets, same story, different model.""", title="START HERE")
    references(g, """**Where it happens**: a view of the location, or one panel of an environment sheet. It goes at the **top** of the reference sheet.""",
               """**Who it is**: a character sheet (turnaround + close-ups) from **5-sheets/character-sheet**. It goes at the **bottom** of the reference sheet.""")
    y = 1200
    n3 = g.note((0, y), (400, 460), """**SHOT**: first describe what's on the sheet and **where** (*at the top… at the bottom…*), then the shot: who does what, where, the camera, the light, the sound.

The model looks at the sheet on every frame, so the character's outfit and the room stay consistent, but it doesn't understand *Picture 1 / Picture 2* tags like MiniMax: positions are the way to point.""", title="The shot")
    shot = g.node("PrimitiveStringMultiline", (CX, y), (520, 380), [("value", LTX_PROMPT)], title="SHOT", style=USER)
    s3 = g.set_("SHOT", shot, 0, (CX, y + 410))
    g.group("③ The shot", [n3, shot, s3], G_STEP)
    y = 1840
    n4 = g.note((0, y), (400, 260), """**DURATION**: seconds (up to ~10 at this size).

**SEED**: another take of the same shot.""", title="Length")
    dur = g.node("PrimitiveFloat", (CX, y), (520, 80), [("value", 5.0)], title="DURATION (seconds)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 120), (520, 80), [("value", 42), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets4 = [g.set_("DURATION", dur, 0, (CX, y + 240)), g.set_("SEED", seed, 0, (CX + 260, y + 240))]
    g.group("④ Length", [n4, dur, seed] + sets4, G_STEP)

    HY = 2280
    R = "Lightricks/LTX-2.5"
    gc, gp, gd = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("CHARACTER", "PLACE", "DURATION")))
    stitch = g.node("ImageStitch", (260, HY), (340, 170), [("direction", "down"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")],
                    title="Place on top, character below")
    pad = g.node("ResizeAndPadImage", (260, HY + 210), (340, 150), [("target_width", 960), ("target_height", 544), ("padding_color", "white"), ("interpolation", "lanczos")],
                 title="Fit on a white 960 × 544 page")
    pre = g.node("LTXVPreprocess", (260, HY + 400), (340, 80), [("img_compression", 18)], title="Light compression (like video)")
    flen = g.node("ComfyMathExpression", (260, HY + 520), (340, 110), [("expression", "1 + floor(a * 24 / 8) * 8")], title="Seconds → frames (8n + 1)", sockets=M1)
    rep = g.node("RepeatImageBatch", (260, HY + 670), (340, 80), [("amount", 121)], title="The sheet on every frame")
    g.link(gp, 0, stitch, "image1")
    g.link(gc, 0, stitch, "image2")
    g.link(stitch, 0, pad, "image")
    g.link(pad, 0, pre, "image")
    g.link(gd, 0, flen, "values.a", "FLOAT")
    g.link(pre, 0, rep, "image")
    g.link(flen, 1, rep, "amount", "INT")
    hsets = [g.set_("SHEET", pre, 0, (260, HY + 790)), g.set_("GUIDE", rep, 0, (520, HY + 790)), g.set_("LENGTH", flen, 1, (260, HY + 840))]
    g.group("The reference sheet", [gc, gp, gd, stitch, pad, pre, flen, rep] + hsets, G_HOOD)

    x = 820
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(R, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, HY + 130), (420, 100), [("lora_name", "ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors"), ("strength_model", 1.3)],
                  title="Ingredients IC-LoRA (1.3)", models=hf("Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients", "ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, HY + 270), (420, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  title="Text model (Gemma 4 12B)", models=hf(R, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, HY + 420), (420, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], title="Video VAE",
                  models=hf(R, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, HY + 520), (420, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], title="Audio VAE",
                  models=hf(R, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    fps = g.node("PrimitiveFloat", (x, HY + 620), (420, 80), [("value", 24.0)], title="FPS")
    g.link(unet, 0, lora, "model")

    x2 = 1280
    gs, gg, gl, gsd = (g.get(n, (x2, HY + i * 50)) for i, n in enumerate(("SHOT", "GUIDE", "LENGTH", "SEED")))
    pos = g.node("CLIPTextEncode", (x2 + 260, HY), (360, 120), [("text", "")], title="Shot")
    neg = g.node("CLIPTextEncode", (x2 + 260, HY + 160), (360, 120), [("text", "")], title="Empty negative")
    cond = g.node("LTXVConditioning", (x2 + 260, HY + 320), (360, 100), [("frame_rate", 24.0)])
    empty = g.node("EmptyLTXVLatentVideo", (x2 + 260, HY + 460), (360, 150), [("width", 960), ("height", 544), ("length", 121), ("batch_size", 1)], title="Empty video, 960 × 544")
    guide = g.node("LTXAddVideoICLoRAGuide", (x2 + 260, HY + 650), (360, 340), [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                   ("use_tiled_encode", False), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)], title="The sheet as the IC-LoRA guide")
    aud = g.node("LTXVEmptyLatentAudio", (x2 + 260, HY + 1030), (360, 130), [("frames_number", 121), ("frame_rate", 24.0), ("batch_size", 1)], title="Empty audio")
    cat = g.node("LTXVConcatAVLatent", (x2 + 260, HY + 1200), (360, 70), [])
    g.link(clip, 0, pos, "clip")
    g.link(gs, 0, pos, "text", "STRING")
    g.link(clip, 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(gl, 0, empty, "length", "INT")
    g.link(cond, 0, guide, "positive")
    g.link(cond, 1, guide, "negative")
    g.link(vvae, 0, guide, "vae")
    g.link(empty, 0, guide, "latent")
    g.link(gg, 0, guide, "image")
    g.link(lora, 1, guide, "latent_downscale_factor", "FLOAT")
    g.link(avae, 0, aud, "audio_vae")
    g.link(gl, 0, aud, "frames_number", "INT")
    g.link(fps, 0, aud, "frame_rate")
    g.link(guide, 2, cat, "video_latent")
    g.link(aud, 0, cat, "audio_latent")

    x3 = 1960
    cfg = g.node("CFGGuider", (x3, HY), (340, 130), [("cfg", 1.0)])
    noise = g.node("RandomNoise", (x3, HY + 170), (340, 90), [("noise_seed", 42), ("control_after_generate", "fixed")])
    samp = g.node("KSamplerSelect", (x3, HY + 300), (340, 60), [("sampler_name", "euler_ancestral_cfg_pp")])
    sig = g.node("ManualSigmas", (x3, HY + 400), (340, 100), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], title="8 distilled steps")
    sca = g.node("SamplerCustomAdvanced", (x3, HY + 540), (340, 140), [])
    sep = g.node("LTXVSeparateAVLatent", (x3, HY + 720), (340, 70), [])
    crop = g.node("LTXVCropGuides", (x3, HY + 830), (340, 100), [], title="Remove the guide frames")
    vdec = g.node("VAEDecodeTiled", (x3, HY + 970), (340, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 128), ("temporal_overlap", 32)], title="Decode frames (tiled)")
    adec = g.node("LTXVAudioVAEDecode", (x3, HY + 1160), (340, 70), [], title="Decode sound")
    video = g.node("CreateVideo", (x3, HY + 1270), (340, 100), [("fps", 24.0)], title="Frames + sound → video (24 fps)")
    g.link(lora, 0, cfg, "model")
    g.link(guide, 0, cfg, "positive")
    g.link(guide, 1, cfg, "negative")
    g.link(gsd, 0, noise, "noise_seed", "INT")
    g.link(noise, 0, sca, "noise")
    g.link(cfg, 0, sca, "guider")
    g.link(samp, 0, sca, "sampler")
    g.link(sig, 0, sca, "sigmas")
    g.link(cat, 0, sca, "latent_image")
    g.link(sca, 0, sep, "av_latent")
    g.link(guide, 0, crop, "positive")
    g.link(guide, 1, crop, "negative")
    g.link(sep, 0, crop, "latent")
    g.link(crop, 2, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(sep, 1, adec, "samples")
    g.link(avae, 0, adec, "audio_vae")
    g.link(vdec, 0, video, "images")
    g.link(adec, 0, video, "audio")
    s_v = g.set_("VIDEO", video, 0, (x3, HY + 1410))
    g.group("Model · LTX-2.5 + Ingredients IC-LoRA (8 steps)", [unet, lora, clip, vvae, avae, fps, gs, gg, gl, gsd, pos, neg, cond, empty, guide, aud, cat,
                                                                 cfg, noise, samp, sig, sca, sep, crop, vdec, adec, video, s_v], G_HOOD)

    RX = 1100
    r1, r2 = g.get("VIDEO", (RX, 0)), g.get("SHEET", (RX, 760))
    sv = g.node("SaveVideo", (RX + 260, 0), (960, 700), [("filename_prefix", "shots/ltx"), ("format", "auto"), ("format.codec", "auto")], title="THE SHOT (saved)")
    pv = g.node("PreviewImage", (RX + 260, 760), (600, 400), [], title="The reference sheet it used")
    g.link(r1, 0, sv, "video")
    g.link(r2, 0, pv, "images")
    g.group("⑤ Result", [r1, r2, sv, pv], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **The reference sheet**: place and character stacked, fitted onto a white 960 × 544 page, lightly compressed like a video frame, and repeated for every frame of the shot.
- **IC-LoRA guide**: those repeated sheets are attached as in-context frames; the Ingredients LoRA has learnt to *draw from* them rather than copy them.
- **Text**: Gemma 4 12B encodes the SHOT.
- **8 distilled steps** (CFG 1, *euler ancestral cfg++*) generate video and sound together; the guide frames are cropped off before decoding.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "LTX-2.x Community License (LTX-2.5, Ingredients IC-LoRA): free commercial use under $10M yearly revenue.",
        "built_note": """## How this was built

From Lightricks' example **LTX-2.5 IC-LoRA Ingredients (single stage, distilled)** in the ComfyUI-LTXVideo pack, unpacked. Changed: the int8 transformer and text model (fit the 3090), the sheet **built in the graph** from the place and the character sheet (the example loads one ready-made sheet), a fixed 16:9 page so the video is 16:9, and the API-key prompt-enhancer route left out.

The LoRA is from LTX-2.3 and is used on LTX-2.5 as in Lightricks' own example; its strength is **1.3**.

**Try this**: sheet order swapped (character on top, change the prompt to match); LoRA strength 1.0 vs 1.5; add a prop to the sheet with another Image Stitch.""",
        "next_note": """## Next →

- **The other model on the same sheets**: **9-shots/shot-video** (MiniMax H3).
- **Upscale it**: **7-finish/upscale-video**. **HDR**: **7-finish/hdr-video-ltx**.

Results: `output/shots/`.""",
    }, hood_y=HY, right_x=RX + 1280)
    return g


def build():
    return [(WORKFLOWS / "9-shots/shot-image/Shot from sheets - image (Qwen Image 2.1).json", shot_image()),
            (WORKFLOWS / "9-shots/shot-video/Shot from sheets - video (MiniMax H3).json", shot_video()),
            (WORKFLOWS / "9-shots/shot-video-ltx/Shot from sheets - video (LTX-2.5 Ingredients).json", shot_video_ltx())]
