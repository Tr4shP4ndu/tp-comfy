"""8-face-body/act-from-a-list: no camera. A written list of expressions (a sentence is enough: the helper writes the list) moves a
grey 3D head (Google's GNM, through PixelEasel's face kit and tools/face-moves), and MiniMax H3 films a person from one picture
making the same moves. After PixelEasel's face_to_actor workflow."""
from blocks import body_step, combo, helper_row, helper_text, house_workflow, prompt_step, shot_hood, str_sockets
from specs.face import two_video_result
from wf import WORKFLOWS, hf

H3 = "Comfy-Org/MiniMax-H3"
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]
SIZES = [("Quick 672 x 608", 672, 608), ("Full 864 x 768", 864, 768), ("Wide 1024 x 576", 1024, 576)]
IDEA = "she hears something behind her and looks over, her eyes go wide in surprise, then she laughs with relief and winks"
WHO = ("the woman in <Picture 1>: about 40 years old, pale grey eyes, fair weathered skin with a short black painted line under each eye, long silver-white "
       "braids, a necklace of dragon teeth, carved dark leather armour and a white fur mantle, in front of a softly blurred snowfield with giant dragon ribs, in cold evening light.")
SOUNDS = "Cold wind over snow. A small startled breath, then a warm laugh of relief."
MOVES = """{"blinks": [0.35, 2.55], "moves": [
{"at": 0, "hold": 0.4, "face": {}, "head": {}},
{"at": 0.95, "hold": 0.4, "face": {"brows_down": 0.7, "squint": 0.4}, "head": {"turn": 28, "nod": -3, "look_side": 16}},
{"at": 1.75, "hold": 0.5, "face": {"surprise": 1.3, "brows_up": 0.9}, "head": {"turn": 14, "nod": 6}},
{"at": 2.75, "hold": 0.12, "face": {"smile_wide": 1.0, "stretch_face": 0.85, "squint.eyes": 0.8}, "head": {"turn": -6, "nod": 9, "tilt": -5}},
{"at": 3.05, "hold": 0.05, "face": {"smile_wide": 1.0, "stretch_face": 0.35, "squint.eyes": 0.8}, "head": {"turn": -10, "nod": 4, "tilt": -3}},
{"at": 3.35, "hold": 0.12, "face": {"smile_wide": 1.0, "stretch_face": 0.75, "squint.eyes": 0.8}, "head": {"turn": -5, "nod": 8, "tilt": 3}},
{"at": 4.15, "hold": 0.35, "face": {"smile_wide": 0.75, "wink_left": 1.4}, "head": {"turn": 5, "nod": -2, "tilt": 10}},
{"at": 4.8, "hold": 0.35, "face": {"smile_wide": 0.85, "happy": 0.4}, "head": {"tilt": 4}}
]}"""
# PixelEasel's text for H3: {a} the person, {b} the moves, {c} the sounds
TEMPLATE = """subject_definitions:
<Subject 1> is {a}
<Subject 2> is the facial performance in <Video 1>: the head turns, head tilts, eye direction, eyelids, brows, jaw and mouth shapes of a grey 3D head, with their exact timing.
<Video 1> is the motion and timing reference for the whole target video.

summary:
[reference generation] A photoreal close-up of <Subject 1> performing <Subject 2> move for move. The grey 3D head itself is never visible.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, skin, eyes, hair, clothes, background and light stay as in <Picture 1>.
<Subject 2> (appears in [Shot 1]): attribute_transfer - every head turn, expression, mouth opening, wink and gaze change moves onto <Subject 1> at the same moment and with the same strength.
<Video 1> (timing and framing): partially_preserved - the head position in the frame, the static camera and the timing are kept; the grey material, the bald head and the plain dark background are replaced.

detailed_description:
The target video is in a photorealistic live-action style, filmed on an 85mm lens in the light of <Picture 1>, natural skin with visible pores, and a softly blurred background.
[Shot 1] A static frontal head-and-shoulders close-up of <Subject 1>, centred, the whole head in the frame. The camera does not move. <Subject 1> performs <Subject 2> continuously, copying <Video 1> exactly. {b} The hair swings slightly with each head turn, and skin folds form naturally around the eyes, nose and mouth. It is one continuous take without cuts.

overall_soundscape: {c}

non_diegetic_music: N/A"""


def loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 reference-to-video (int8)", models=hf(H3, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    shift = g.node("MiniMaxH3SigmaShift", (x, y + 140), (440, 90), [("shift_video", 12.0), ("shift_audio", 3.0)], what="the model's own shift")
    att = g.node("ModelAttentionBackend", (x, y + 280), (440, 60), [("attention", "comfy kitchen attention")], what="the faster int8 attention")
    pika = g.node("LoraLoaderModelOnly", (x, y + 390), (440, 90), [("lora_name", "pika_h3_flex_ref2va_v1_bf16.safetensors"), ("strength_model", 1.0)],
                  what="Pika turbo: 6 steps", models=hf(H3, "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", "loras"))
    for a, b in ((unet, shift), (shift, att), (att, pika)):
        g.link(a, 0, b, "model")
    x2 = x + 760
    clip = g.node("CLIPLoader", (x2, y), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads the text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x2, y + 160), (440, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], what="the video VAE",
                  models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (x2, y + 270), (440, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], what="the audio VAE",
                  models=hf(H3, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    return [unet, shift, att, pika, clip, vvae, avae, g.set_("H3_MODEL", pika, 0, (x + 470, y + 400)), g.set_("H3_CLIP", clip, 0, (x2 + 470, y + 10)),
            g.set_("H3_VVAE", vvae, 0, (x2 + 470, y + 170)), g.set_("H3_AVAE", avae, 0, (x2 + 470, y + 280))]


def pick_size(g, x, y, src, k, what):
    """SIZE's index → width (k=1) or height (k=2)."""
    a, b, c = (s[k] for s in SIZES)
    n = g.node("ComfyMathExpression", (x, y), (340, 130), [("expression", f"{a} if a == 0 else ({b} if a == 1 else {c})")], what=what, sockets=M1)
    g.link(src, 0, n, "values.a", "INT")
    return n


def head_body(g, x, y, gets):
    w, h = pick_size(g, x, y, gets["SIZE_INDEX"], 1, "SIZE → width"), pick_size(g, x, y + 180, gets["SIZE_INDEX"], 2, "SIZE → height")
    face = g.node("TPFaceMoves", (x + 390, y), (460, 420), [("moves", ""), ("seconds", 5.17), ("width", 864), ("height", 768), ("framing", "close"), ("drift", 1.0)],
                  what="the grey head performs the list")
    vid = g.node("CreateVideo", (x + 900, y), (380, 130), [("fps", 24.0)], what="the head video")
    show = g.node("SaveVideo", (x + 900, y + 180), (560, 520), [("filename_prefix", "face/acted_head"), ("format", "auto"), ("format.codec", "auto")], what="CHECK: is this the acting you want?")
    poses = g.node("PreviewImage", (x + 900, y + 750), (560, 460), [], what="every pose of the list")
    words = g.node("PreviewAny", (x + 390, y + 470), (460, 320), [], what="the same moves in words, for the video model")
    lst = g.node("PreviewAny", (x + 390, y + 840), (460, 370), [], what="the list that was played (and what was mended)")
    for src, i, n, *t in ((gets["MOVES_LIST"], 0, "moves", "STRING"), (gets["SECONDS"], 0, "seconds", "FLOAT"), (w, 1, "width", "INT"), (h, 1, "height", "INT")):
        g.link(src, i, face, n, *t)
    g.link(face, 0, vid, "images"); g.link(vid, 0, show, "video"); g.link(face, 3, poses, "images"); g.link(face, 1, words, "source"); g.link(face, 4, lst, "source")
    return [w, h, face, vid, show, poses, words, lst, *[g.set_(k, s, i, (x, y + 380 + 50 * j)) for j, (k, s, i) in enumerate(
        (("HEAD", face, 0), ("MOVES_IN_WORDS", face, 1), ("LENGTH", face, 2), ("WIDTH", w, 1), ("HEIGHT", h, 1)))]]


def shot_body(g, x, y, gets):
    text = g.node("StringFormat", (x, y), (420, 480), [("f_string", TEMPLATE)], what="who + the moves + the sounds, as H3 wants them", sockets=str_sockets(3))
    r2v = g.node("MiniMaxH3ReferenceToVideo", (x + 470, y), (400, 340), [("prompt", ""), ("width", 864), ("height", 768), ("length", 124), ("ref_image_size", "match")],
                 what="the person + the 3D head + the text", sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}, {"name": "audio_vae", "type": "VAE", "shape": 7},
                                                                      {"name": "ref_images.ref_image_0", "type": "IMAGE", "shape": 7, "label": "ref_image_0"},
                                                                      {"name": "ref_videos.ref_video_0", "type": "IMAGE", "shape": 7, "label": "ref_video_0"}])
    guide = g.node("BasicGuider", (x + 920, y), (380, 60), [], what="follows the text and the references")
    noise = g.node("RandomNoise", (x + 920, y + 110), (380, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    sel = g.node("KSamplerSelect", (x + 920, y + 250), (380, 60), [("sampler_name", "lcm")], what="lcm")
    sig = g.node("ManualSigmas", (x + 920, y + 360), (380, 60), [("sigmas", "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0")], what="the turbo's 6 steps")
    run = g.node("SamplerCustomAdvanced", (x + 1350, y), (380, 140), [], what="films the shot")
    split = g.node("LTXVSeparateAVLatent", (x + 1350, y + 190), (380, 60), [], what="picture | sound")
    dec = g.node("VAEDecode", (x + 1350, y + 300), (380, 50), [], what="the frames")
    snd = g.node("VAEDecodeAudio", (x + 1350, y + 400), (380, 50), [], what="the sound it made")
    out = g.node("CreateVideo", (x + 1780, y), (360, 130), [("fps", 24.0)], what="the shot with its sound")
    side = g.node("ImageStitch", (x + 1780, y + 180), (360, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "black")], what="3D head | the shot")
    cmp_ = g.node("CreateVideo", (x + 1780, y + 400), (360, 130), [("fps", 24.0)], what="side by side")
    L = g.link
    L(gets["PERSON"], 0, text, "values.a"); L(gets["MOVES_IN_WORDS"], 0, text, "values.b"); L(gets["SOUNDS"], 0, text, "values.c")
    L(gets["H3_CLIP"], 0, r2v, "clip"); L(gets["H3_VVAE"], 0, r2v, "vae"); L(gets["H3_AVAE"], 0, r2v, "audio_vae")
    L(gets["CHARACTER"], 0, r2v, "ref_images.ref_image_0"); L(gets["HEAD"], 0, r2v, "ref_videos.ref_video_0"); L(text, 0, r2v, "prompt", "STRING")
    for k in ("WIDTH", "HEIGHT", "LENGTH"):
        L(gets[k], 0, r2v, k.lower(), "INT")
    L(gets["H3_MODEL"], 0, guide, "model"); L(r2v, 0, guide, "conditioning"); L(gets["SEED"], 0, noise, "noise_seed", "INT")
    for a, i, b in ((noise, 0, "noise"), (guide, 0, "guider"), (sel, 0, "sampler"), (sig, 0, "sigmas"), (r2v, 1, "latent_image")):
        L(a, i, run, b)
    L(run, 0, split, "av_latent"); L(split, 0, dec, "samples"); L(gets["H3_VVAE"], 0, dec, "vae"); L(split, 1, snd, "samples"); L(gets["H3_AVAE"], 0, snd, "vae")
    L(dec, 0, out, "images"); L(snd, 0, out, "audio"); L(gets["HEAD"], 0, side, "image1"); L(dec, 0, side, "image2"); L(side, 0, cmp_, "images"); L(snd, 0, cmp_, "audio")
    return [text, r2v, guide, noise, sel, sig, run, split, dec, snd, out, side, cmp_, g.set_("RESULT", out, 0, (x + 1780, y + 580)), g.set_("COMPARE", cmp_, 0, (x + 1780, y + 630))]


def act():
    rows = [("The person", """**CHARACTER**: one picture of who acts. A **frontal head-and-shoulders close-up** works best, calm face, the whole head in the picture. Their clothes, place and light stay.

A real-looking human: cartoons and creatures follow badly.""", 520,
             [("CHARACTER", "LoadImage", 420, [("image", "act_hunter.jpg"), ("upload", "image")], "who acts", None)]),
            ("The acting", """**ACTING**: what the face does, in order, in a sentence. *He looks down, his jaw tightens, then he slowly looks up, furious.* 3 to 5 beats fit in 5 seconds.

It's **silent acting**: laughs, breaths and shouts work, spoken lines don't. For speech, use **perform** or **lipsync**.

**SECONDS**: 5.17 is what the model likes best. Longer takes much longer.""", 400,
             [("ACTING", "PrimitiveStringMultiline", 170, [("value", IDEA)], "the beats, in order", None),
              ("SECONDS", "PrimitiveFloat", 90, [("value", 5.17)], "length of the take", None)]),
            helper_row("Here it does two jobs: it turns **ACTING** into the **list of poses**, and it **looks at your CHARACTER** to describe them. **Off** uses the MOVES and WHO boxes below instead.", default="Qwen"),
            ("By hand (helper Off)", """**MOVES**: the list itself. Every line is a pose: *at* (the second), *hold*, the *face* and the *head*. To fix one moment of a take you like: copy the list from **② → the list that was played**, paste it here, change a number, set the helper **Off**.

**WHO**: the person in words. Keep `<Picture 1>` in it.""", 700,
             [("MOVES", "PrimitiveStringMultiline", 420, [("value", MOVES)], "the poses (helper Off)", None),
              ("WHO", "PrimitiveStringMultiline", 150, [("value", WHO)], "the person (helper Off)", None)]),
            ("Sound, size and take", """**SOUNDS**: what we hear. The model makes the sound itself.

**SIZE**: Quick to judge the acting, Full for the final. Wide leaves room beside the face.

**SEED**: another take of the same acting.""", 480,
             [("SOUNDS", "PrimitiveStringMultiline", 110, [("value", SOUNDS)], "the sounds", None),
              ("SIZE", "CustomCombo", 110, combo([s[0] for s in SIZES]), "the size of the shot", [("SIZE_NAME", 0), ("SIZE_INDEX", 1)]),
              ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "another take", None)])]
    return house_workflow(
        rows, shot_hood(loaders, helper=helper_text("act_moves_helper"), finish=False,
                        texts=[("PERSON_INSTRUCTIONS", helper_text("act_person_helper"), "PERSON INSTRUCTIONS: how the helper describes the character")]),
        [lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Write the acting", prompt="ACTING", out="MOVES_LIST", off="MOVES",
                                        lead=("SECONDS", "LENGTH OF THE TAKE: {a} seconds\n\nIDEA: {b}"),
                                        note="""The helper turns **ACTING** into a **list of poses** for the 3D head: which expression, how strong, where the head turns, at which second. What it may use is in **HELPER INSTRUCTIONS** (bottom row).

- **PROMPT HELPER = Off**: the list in the **MOVES** box is played as it is. The two *If/Else Switch* nodes pick the path; the others don't run."""),
         body_step("Move the 3D head", """**Face Moves** plays the list on **Google's GNM** head, about 20 seconds on the processor, no graphics card. It mends small mistakes in the list and writes the same moves **in words**: muscles, not feelings. The video model follows much better when the picture and the text agree.

**Watch the head first.** If the acting is wrong here, it will be wrong in the shot: change ACTING, or the list.""",
                   ("MOVES_LIST", "SECONDS", "SIZE_INDEX"), head_body, h=260),
         lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Describe the person", prompt="PERSON_INSTRUCTIONS", off="WHO", out="PERSON", image="CHARACTER", canvas=False, instructions="PERSON_INSTRUCTIONS",
                                        note="""The helper **looks at CHARACTER** and writes down who it is, so the video model keeps the face, hair, clothes and place. Told by **PERSON INSTRUCTIONS** (bottom row). **Off**: the WHO box as typed."""),
         body_step("Film the person (MiniMax H3)", """**MiniMax H3** gets the picture, the grey head video and one text built from three parts: **who**, **the moves** and **the sounds**. It films the person making the moves of the head at the same moments, and makes the sound. **Pika turbo** does it in 6 steps.""",
                   ("PERSON", "MOVES_IN_WORDS", "SOUNDS", "CHARACTER", "HEAD", "WIDTH", "HEIGHT", "LENGTH", "SEED", "H3_MODEL", "H3_CLIP", "H3_VVAE", "H3_AVAE"), shot_body),
         two_video_result("face/acted", "the shot (saved)", "face/acted_compare", "3D head | shot (saved)")],
        """# Act from a list · no camera needed

Write what a face should do in a sentence. A **grey 3D head** performs it, and the person in **one picture** copies the head: every turn, look, shout and wink, on time.

## Read it left to right
1. **CONTROL PANEL**: the CHARACTER, the ACTING.
2. **① Write the acting** → **② Move the 3D head** → **③ Describe the person** → **④ Film the person** → **⑤ Result** (`output/face/`).

About **2½ to 3 minutes** for 5 seconds at **Quick**, 4 at **Wide** and 5 at **Full** on the RTX 3090 (measured 2026-12-29).

**Only use people you have permission to use**: yourself, a consenting actor, or someone invented.

## Which one do I need?
- **This one**: you have an idea for the acting and no camera. Silent acting.
- **8-face-body/perform**: you act it yourself on video, words included.
- **8-face-body/lipsync**: keep a video, change the words.""",
        next_note="""## Next →

- **Bigger**: **7-finish/upscale-video**.
- **The film look** (lens, grain, background blur): **7-finish/lens-film-finish**.
- **Change one moment**: copy the list from **②**, paste it into **MOVES**, edit the line, helper **Off**. The rest of the acting stays.""",
        built="""## How this was built

After **PixelEasel**'s *GNM + MiniMax H3* workflow and free **face kit** (youtu.be/ASK0INJhvXY). There, the head video is made by a script outside ComfyUI and three texts are written by hand. Here **Face Moves** (`tools/face-moves`) runs the kit's script inside the graph, the helper writes the list, and the moves are put into words automatically.

**What we measured** (2026-12-29, the author's own moves, Full size): the original with its 8-step LoRA took **10 minutes**, with Pika turbo 7, and both followed every move. The faster attention backend brings Full to under **5**.

**Known quirk**: *lips_roll_in* breaks the grey head's mouth when it's strong, and the person copies that. For pressed lips or a tight jaw use *compress_face.mouth* at 0.6.

**Try this**: strengths up to 1.4 for big faces, turns of 25 to 30 degrees, and 0.4 seconds or more between poses.""",
        license_="GNM Head: Apache 2.0 (Google); face kit: free download by PixelEasel, no licence stated for the script, so it is downloaded and not copied into this repo; MiniMax H3 and Pika turbo: MiniMax Community License (revenue cap).")


def build():
    return [(WORKFLOWS / "8-face-body/act-from-a-list/Act from a list (GNM head, MiniMax H3).json", act())]
