"""8-face-body: face tracking (MediaPipe), character replacement / motion transfer (SCAIL-2), wounds and bruises on video (Bernini-R), body and face capture (SAM 3D Body)."""
from blocks import body_step, combo, defaults, helper_row, helper_text, house_workflow, models_hood, prompt_step, shot_hood
from wf import G_RESULT, WORKFLOWS, hf

CX = 430
FACE_CLIP = "face_hunter.mp4"
M3 = [{"name": f"values.{c}", "type": "FLOAT,INT,BOOLEAN", "label": c, **({"shape": 7} if c == "a" else {})} for c in "abc"]
M1 = M3[:1]


def frames_body(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (380, 140), [], what="frames, sound, fps")
    g.link(gets["VIDEO"], 0, comps, "video")
    return [comps, g.set_("FRAMES", comps, 0, (x, y + 180)), g.set_("AUDIO", comps, 1, (x + 200, y + 180)), g.set_("FPS", comps, 2, (x, y + 230))]


def mediapipe_loader(g, x, y):
    det = g.node("LoadMediaPipeFaceLandmarker", (x, y), (440, 70), [("model_name", "mediapipe_face_fp32.safetensors")],
                 what="loads MediaPipe, the face tracker", models=hf("Comfy-Org/mediapipe", "detection/mediapipe_face_fp32.safetensors", "detection"))
    return [det, g.set_("DETECTOR", det, 0, (x + 470, y + 10))]


def track_body(g, x, y, gets):
    lm = g.node("MediaPipeFaceLandmarker", (x, y), (380, 200), [("detector_variant", "full"), ("num_faces", 1), ("min_confidence", 0.5),
                                                                ("missing_frame_fallback", "interpolate")], what="478 landmarks on every frame")
    mesh = g.node("MediaPipeFaceMeshVisualize", (x, y + 240), (380, 200), [("connections", "all"), ("color", "#00ff00"), ("thickness", 1), ("point_size", 1)],
                  what="draws the mesh on the frames")
    check = g.node("CreateVideo", (x, y + 480), (380, 100), [("fps", 24.0)], what="check video")
    g.link(gets["FRAMES"], 0, lm, "image")
    g.link(gets["DETECTOR"], 0, lm, "face_detection_model")
    g.link(gets["FACES"], 0, lm, "num_faces", "INT")
    g.link(lm, 0, mesh, "face_landmarks")
    g.link(gets["FRAMES"], 0, mesh, "image")
    g.link(mesh, 0, check, "images")
    g.link(gets["AUDIO"], 0, check, "audio")
    g.link(gets["FPS"], 0, check, "fps", "FLOAT")
    return [lm, mesh, check, g.set_("LANDMARKS", lm, 0, (x, y + 620)), g.set_("CHECK_VIDEO", check, 0, (x + 200, y + 620))]


def masks_body(g, x, y, gets):
    face = g.node("MediaPipeFaceMask", (x, y), (380, 90), [("regions", "all")], what="the whole face oval")
    feat = g.node("MediaPipeFaceMask", (x, y + 130), (380, 250), [("regions", "custom"), ("regions.face_oval", False), ("regions.lips", True),
                                                                  ("regions.left_eye", True), ("regions.right_eye", True), ("regions.irises", False)],
                  what="the features: eyes + lips")
    gface = g.node("GrowMaskWithBlur", (x + 420, y), (360, 300), [("expand", 8), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False),
                                                                  ("blur_radius", 4.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)],
                   what="face: GROW + SOFTEN")
    gfeat = g.node("GrowMaskWithBlur", (x + 420, y + 340), (360, 300), [("expand", 6), ("incremental_expandrate", 0.0), ("tapered_corners", True),
                                                                        ("flip_input", False), ("blur_radius", 2.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0),
                                                                        ("fill_holes", False)], what="features: a little margin")
    skin = g.node("MaskComposite", (x + 420, y + 680), (360, 150), [("x", 0), ("y", 0), ("operation", "subtract")], what="skin = face − features")
    fimg = g.node("MaskToImage", (x + 820, y), (320, 50), [], what="face mask → images")
    fvid = g.node("CreateVideo", (x + 820, y + 90), (320, 100), [("fps", 24.0)], what="face mask video")
    simg = g.node("MaskToImage", (x + 820, y + 230), (320, 50), [], what="skin mask → images")
    eimg = g.node("MaskToImage", (x + 820, y + 320), (320, 50), [], what="features → images")
    g.link(gets["LANDMARKS"], 0, face, "face_landmarks")
    g.link(gets["LANDMARKS"], 0, feat, "face_landmarks")
    g.link(face, 0, gface, "mask")
    g.link(gets["GROW"], 0, gface, "expand", "INT")
    g.link(gets["SOFTEN"], 0, gface, "blur_radius", "FLOAT")
    g.link(feat, 0, gfeat, "mask")
    g.link(gface, 0, skin, "destination")
    g.link(gfeat, 0, skin, "source")
    g.link(gface, 0, fimg, "mask")
    g.link(fimg, 0, fvid, "images")
    g.link(gets["FPS"], 0, fvid, "fps", "FLOAT")
    g.link(skin, 0, simg, "mask")
    g.link(gfeat, 0, eimg, "mask")
    return [face, feat, gface, gfeat, skin, fimg, fvid, simg, eimg, g.set_("FACE_VIDEO", fvid, 0, (x + 820, y + 420)),
            g.set_("FACE_IMAGES", fimg, 0, (x + 820, y + 470)), g.set_("SKIN_IMAGES", simg, 0, (x + 820, y + 520)),
            g.set_("FEATURE_IMAGES", eimg, 0, (x + 820, y + 570))]


def face_result(g, x, y, num):
    gets = [g.get(n, (x, yy)) for n, yy in (("CHECK_VIDEO", 0), ("FACE_VIDEO", 560), ("FACE_IMAGES", 1120), ("SKIN_IMAGES", 1170), ("FEATURE_IMAGES", 1220))]
    sv1 = g.node("SaveVideo", (x + 270, 0), (840, 520), [("filename_prefix", "face/check"), ("format", "auto"), ("format.codec", "auto")], what="CHECK: the mesh on the face (saved)")
    sv2 = g.node("SaveVideo", (x + 270, 560), (840, 520), [("filename_prefix", "face/mask"), ("format", "auto"), ("format.codec", "auto")], what="face mask video (saved)")
    si1 = g.node("SaveImage", (x + 270, 1120), (270, 330), [("filename_prefix", "face/face_seq/face")], what="face sequence")
    si2 = g.node("SaveImage", (x + 555, 1120), (270, 330), [("filename_prefix", "face/skin_seq/skin")], what="skin sequence")
    si3 = g.node("SaveImage", (x + 840, 1120), (270, 330), [("filename_prefix", "face/features_seq/features")], what="features sequence")
    for a, b, inp in ((gets[0], sv1, "video"), (gets[1], sv2, "video"), (gets[2], si1, "images"), (gets[3], si2, "images"), (gets[4], si3, "images")):
        g.link(a, 0, b, inp)
    members = gets + [sv1, sv2, si1, si2, si3]
    g.group(f"{num} Result (everything in output/face/)", members, G_RESULT)
    return members


VIDEO_ROW_NOTE = """**VIDEO**: a clip with a face, visible and not tiny (about 1/10 of the frame or more). Profile views and hands over the face lose the track for those frames."""
VIDEO_EXAMPLE = " The example is the **Dragon Hunter** speaking in a hall of dragon bones (made with **1-create/cinematic** and **4-video**)."


def face_track():
    rows = [("Your video", VIDEO_ROW_NOTE + VIDEO_EXAMPLE, 480, [("VIDEO", "LoadVideo", 420, [("file", FACE_CLIP), ("upload", "image")], "a clip with a face", None)]),
            ("Tracking", """**FACES**: how many faces to follow. 0 = all.

The tracker uses the **full-range** face detector (*detector_variant* **full**): it finds faces at any distance. *short* is MediaPipe's selfie-range detector: on a medium or wide shot it can miss the face and fit the mesh on the wall beside it (we saw exactly that on our sample clip), so keep it for faces that fill the frame. Frames where the face is lost (blur, a hand) are filled in from the frames around them (*interpolate*).""", 360,
             [("FACES", "PrimitiveInt", 90, [("value", 1)], "0 = all", None)]),
            ("Mask", """**GROW**: pixels added around the face outline (forehead and jaw edges are tight by default).

**SOFTEN**: blur of the mask edge, in pixels, so a comp or an edit blends in. Both apply to the face and skin masks.""", 330,
             [("GROW", "PrimitiveInt", 90, [("value", 8)], "pixels", None), ("SOFTEN", "PrimitiveFloat", 90, [("value", 4.0)], "pixels", None)])]
    return house_workflow(
        rows, models_hood(mediapipe_loader),
        [body_step("Frames", "The video becomes frames, its sound and its frame rate.", ("VIDEO",), frames_body, w=650),
         body_step("Track the face (MediaPipe)", """**MediaPipe Face Landmarker** finds the face with BlazeFace, then fits a **478-point mesh** (outline, brows, eyes, irises, nose, lips) on every frame. The mesh is drawn on the frames as a check video.""",
                   ("FRAMES", "AUDIO", "FPS", "DETECTOR", "FACES"), track_body),
         body_step("Make the masks", """**Draw Face Mask** fills regions of the mesh: the whole oval, or eyes + lips. **Grow Mask With Blur** grows and softens a whole batch at once; **face − features = skin**, where makeup, bruises or blood go. Masks are numbers per pixel, so they combine with maths.""",
                   ("LANDMARKS", "GROW", "SOFTEN", "FPS"), masks_body),
         face_result],
        """# Face track · landmarks and masks on every frame

Finds the face in every frame of a video (**MediaPipe**, 478 landmarks) and turns it into what VFX needs:

- a **check video** with the face mesh drawn on;
- a **face mask** (video + PNG sequence): the whole face, grown and softened;
- a **skin mask**: the face *without* eyes and mouth, where makeup, bruises or blood go;
- a **features mask**: just eyes and lips.

No AI generation, so it takes seconds.

## Read it left to right
1. **CONTROL PANEL**: VIDEO, tracking, mask edge.
2. **① Frames → ② Track the face → ③ Make the masks → ④ Result** (`output/face/`).""",
        next_note="""## Next →

- **Bruises, blood, makeup on this face**: **8-face-body/wounds**, or comp in Nuke with the skin sequence.
- **Replace the whole person**: **8-face-body/replace**.
- **A new line of dialogue**: **8-face-body/lipsync**.
- **A matte of the whole body**: **6-mattes/draw-and-track**.""",
        built="""## How this was built

The face nodes are core ComfyUI (*Detect Face Landmarks*, *Visualize Face Landmarks*, *Draw Face Mask*), the same detector the **lipsync** workflow uses to crop to the face. No template uses them yet, so this was built from the node descriptions: landmarks → mesh for checking, landmarks → masks for work.

**Try this**: *features* set to lips only (a lipstick mask); GROW 30 and SOFTEN 15 for a mask that covers hair and ears; DETECTOR RANGE *full* on a wide shot.""",
        license_="Apache 2.0 (MediaPipe).")


REPLACE_PROMPT = ("the knight in blackened armour and a long crimson cloak walks towards the camera through the snow at dusk, between giant dragon ribs, "
                  "fires burning in the braziers and red banners hanging behind him")


def replace_loaders(g, x, y):
    sam = g.node("CheckpointLoaderSimple", (x, y), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")], what="loads SAM 3.1, finds the people",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    unet = g.node("UNETLoader", (x, y + 160), (440, 90), [("unet_name", "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads SCAIL-2 (Wan 2.1 14B, int8)", models=hf("Comfy-Org/SCAIL-2", "diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors", "diffusion_models"))
    dpo = g.node("LoraLoaderModelOnly", (x, y + 300), (440, 90), [("lora_name", "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors"), ("strength_model", 1.0)],
                 what="adds the DPO LoRA (quality)", models=hf("Comfy-Org/SCAIL-2", "loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors", "loras"))
    lx = g.node("LoraLoaderModelOnly", (x, y + 440), (440, 90), [("lora_name", "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"), ("strength_model", 0.8)],
                what="adds the Lightx2v LoRA (FAST)", models=hf("Kijai/WanVideo_comfy", "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, y + 580), (440, 110), [("clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), ("type", "wan"), ("device", "default")],
                  what="loads the text encoder (umT5)",
                  models=hf("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"))
    cv = g.node("CLIPVisionLoader", (x, y + 740), (440, 60), [("clip_name", "clip_vision_h.safetensors")], what="loads CLIP vision (sees the character)",
                models=hf("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/clip_vision/clip_vision_h.safetensors", "clip_vision"))
    vae = g.node("VAELoader", (x, y + 850), (440, 60), [("vae_name", "Wan2_1_VAE_bf16.safetensors")], what="loads the Wan VAE",
                 models=hf("Kijai/WanVideo_comfy", "Wan2_1_VAE_bf16.safetensors", "vae"))
    g.link(unet, 0, dpo, "model")
    g.link(dpo, 0, lx, "model")
    return [sam, unet, dpo, lx, clip, cv, vae, g.set_("SAM_MODEL", sam, 0, (x + 470, y + 10)), g.set_("SAM_CLIP", sam, 1, (x + 470, y + 60)),
            g.set_("SCAIL_QUALITY", dpo, 0, (x + 470, y + 310)), g.set_("SCAIL_FAST", lx, 0, (x + 470, y + 450)), g.set_("WAN_CLIP", clip, 0, (x + 470, y + 590)),
            g.set_("WAN_VISION", cv, 0, (x + 470, y + 750)), g.set_("WAN_VAE", vae, 0, (x + 470, y + 860))]


def rp_track_body(g, x, y, gets):
    tv = g.node("CLIPTextEncode", (x, y), (380, 90), [("text", "")], what="WHO (video), for SAM")
    tp = g.node("CLIPTextEncode", (x, y + 130), (380, 90), [("text", "")], what="WHO (picture), for SAM")
    trv = g.node("SAM3_VideoTrack", (x, y + 260), (380, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)], what="tracks the performer")
    trp = g.node("SAM3_VideoTrack", (x, y + 500), (380, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)], what="finds the character")
    colors = g.node("SCAIL2ColoredMask", (x, y + 740), (380, 160), [("object_indices", ""), ("sort_by", "left_to_right"), ("replacement_mode", True)],
                    what="coloured identity masks")
    g.link(gets["SAM_CLIP"], 0, tv, "clip")
    g.link(gets["WHO_VIDEO"], 0, tv, "text", "STRING")
    g.link(gets["SAM_CLIP"], 0, tp, "clip")
    g.link(gets["WHO_PICTURE"], 0, tp, "text", "STRING")
    g.link(gets["FRAMES"], 0, trv, "images")
    g.link(gets["SAM_MODEL"], 0, trv, "model")
    g.link(tv, 0, trv, "conditioning")
    g.link(gets["CHARACTER"], 0, trp, "images")
    g.link(gets["SAM_MODEL"], 0, trp, "model")
    g.link(tp, 0, trp, "conditioning")
    g.link(trv, 0, colors, "driving_track_data")
    g.link(trp, 0, colors, "ref_track_data")
    g.link(gets["REPLACE"], 0, colors, "replacement_mode", "BOOLEAN")
    return [tv, tp, trv, trp, colors, g.set_("POSE_MASK", colors, 0, (x, y + 940)), g.set_("REF_MASK", colors, 1, (x + 200, y + 940))]


def rp_model_body(g, x, y, gets):
    msw = g.node("ComfySwitchNode", (x, y), (380, 100), [("switch", True)], what="FAST? +speed LoRA : quality only")
    shift = g.node("ModelSamplingSD3", (x, y + 140), (380, 70), [("shift", 5.0)], what="sampling shift 5")
    pos = g.node("CLIPTextEncode", (x, y + 250), (380, 90), [("text", "")], what="the prompt")
    neg = g.node("CLIPTextEncode", (x, y + 380), (380, 90), [("text", "")], what="negative (empty)")
    cve = g.node("CLIPVisionEncode", (x, y + 510), (380, 80), [("crop", "none")], what="the character, as CLIP vision")
    size2 = g.node("GetImageSize", (x, y + 630), (380, 100), [], what="size and length")
    x2 = x + 420
    scail = g.node("WanSCAILToVideo", (x2, y), (360, 470), [("width", 768), ("height", 512), ("length", 81), ("batch_size", 1), ("pose_strength", 1.0),
                                                           ("pose_start", 0.0), ("pose_end", 1.0), ("video_frame_offset", 0), ("previous_frame_count", 5),
                                                           ("replacement_mode", True)], what="SCAIL-2 conditioning")
    steps_q = g.node("PrimitiveInt", (x2, y + 510), (170, 80), [("value", 40)], what="steps (quality)")
    steps_f = g.node("PrimitiveInt", (x2 + 190, y + 510), (170, 80), [("value", 6)], what="steps (fast)")
    cfg_q = g.node("PrimitiveFloat", (x2, y + 630), (170, 80), [("value", 5.0)], what="cfg (quality)")
    cfg_f = g.node("PrimitiveFloat", (x2 + 190, y + 630), (170, 80), [("value", 1.0)], what="cfg (fast)")
    ssw = g.node("ComfySwitchNode", (x2, y + 750), (360, 100), [("switch", True)], what="FAST? 6 : 40 steps")
    csw = g.node("ComfySwitchNode", (x2, y + 890), (360, 100), [("switch", True)], what="FAST? cfg 1 : 5")
    x3 = x2 + 400
    sched = g.node("BasicScheduler", (x3, y), (360, 130), [("scheduler", "simple"), ("steps", 6), ("denoise", 1.0)], what="the steps")
    sel = g.node("KSamplerSelect", (x3, y + 170), (360, 60), [("sampler_name", "euler")], what="euler")
    samp = g.node("SamplerCustom", (x3, y + 270), (360, 260), [("add_noise", True), ("noise_seed", 7), ("control_after_generate", "fixed"), ("cfg", 1.0)],
                  what="redraws the shot")
    dec = g.node("VAEDecode", (x3, y + 570), (360, 50), [], what="latent → frames")
    out = g.node("CreateVideo", (x3, y + 660), (360, 100), [("fps", 24.0)], what="the result video")
    stitch = g.node("ImageStitch", (x3, y + 800), (360, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                    what="before | after")
    cmp = g.node("CreateVideo", (x3, y + 1000), (360, 100), [("fps", 24.0)], what="compare video")
    g.link(gets["SCAIL_QUALITY"], 0, msw, "on_false")
    g.link(gets["SCAIL_FAST"], 0, msw, "on_true")
    g.link(gets["FAST"], 0, msw, "switch", "BOOLEAN")
    g.link(msw, 0, shift, "model")
    g.link(gets["WAN_CLIP"], 0, pos, "clip")
    g.link(gets["FINAL_PROMPT"], 0, pos, "text", "STRING")
    g.link(gets["WAN_CLIP"], 0, neg, "clip")
    g.link(gets["WAN_VISION"], 0, cve, "clip_vision")
    g.link(gets["CHARACTER"], 0, cve, "image")
    g.link(gets["FRAMES"], 0, size2, "image")
    g.link(pos, 0, scail, "positive")
    g.link(neg, 0, scail, "negative")
    g.link(gets["WAN_VAE"], 0, scail, "vae")
    g.link(gets["FRAMES"], 0, scail, "pose_video")
    g.link(gets["POSE_MASK"], 0, scail, "pose_video_mask")
    g.link(gets["CHARACTER"], 0, scail, "reference_image")
    g.link(gets["REF_MASK"], 0, scail, "reference_image_mask")
    g.link(cve, 0, scail, "clip_vision_output")
    g.link(size2, 0, scail, "width", "INT")
    g.link(size2, 1, scail, "height", "INT")
    g.link(size2, 2, scail, "length", "INT")
    g.link(gets["REPLACE"], 0, scail, "replacement_mode", "BOOLEAN")
    g.link(steps_q, 0, ssw, "on_false")
    g.link(steps_f, 0, ssw, "on_true")
    g.link(gets["FAST"], 0, ssw, "switch", "BOOLEAN")
    g.link(cfg_q, 0, csw, "on_false")
    g.link(cfg_f, 0, csw, "on_true")
    g.link(gets["FAST"], 0, csw, "switch", "BOOLEAN")
    g.link(shift, 0, sched, "model")
    g.link(ssw, 0, sched, "steps", "INT")
    g.link(shift, 0, samp, "model")
    g.link(scail, 0, samp, "positive")
    g.link(scail, 1, samp, "negative")
    g.link(sel, 0, samp, "sampler")
    g.link(sched, 0, samp, "sigmas")
    g.link(scail, 2, samp, "latent_image")
    g.link(gets["SEED"], 0, samp, "noise_seed", "INT")
    g.link(csw, 0, samp, "cfg", "FLOAT")
    g.link(samp, 0, dec, "samples")
    g.link(gets["WAN_VAE"], 0, dec, "vae")
    g.link(dec, 0, out, "images")
    g.link(gets["FPS"], 0, out, "fps", "FLOAT")
    g.link(gets["FRAMES"], 0, stitch, "image1")
    g.link(dec, 0, stitch, "image2")
    g.link(stitch, 0, cmp, "images")
    g.link(gets["FPS"], 0, cmp, "fps", "FLOAT")
    return [msw, shift, pos, neg, cve, size2, scail, steps_q, steps_f, cfg_q, cfg_f, ssw, csw, sched, sel, samp, dec, out, stitch, cmp,
            g.set_("RESULT", out, 0, (x3, y + 1140)), g.set_("COMPARE", cmp, 0, (x3 + 200, y + 1140))]


def two_video_result(prefix_a, what_a, prefix_b, what_b, a="RESULT", b="COMPARE"):
    def step(g, x, y, num):
        gets = [g.get(a, (x, 0)), g.get(b, (x, 700))]
        s1 = g.node("SaveVideo", (x + 270, 0), (900, 640), [("filename_prefix", prefix_a), ("format", "auto"), ("format.codec", "auto")], what=what_a)
        s2 = g.node("SaveVideo", (x + 270, 700), (900, 420), [("filename_prefix", prefix_b), ("format", "auto"), ("format.codec", "auto")], what=what_b)
        g.link(gets[0], 0, s1, "video")
        g.link(gets[1], 0, s2, "video")
        members = gets + [s1, s2]
        g.group(f"{num} Result", members, G_RESULT)
        return members
    return step


def replace_character():
    rows = [("Motion", """**MOTION VIDEO**: the performance. One person, whole body or waist up, clearly visible. The first **81 frames** are used (3.4 s at 24 fps). The example is the **Dragon Hunter** walking through the dragon's ribs.

**WHO (video)**: the word SAM uses to find them: *person*, *woman*, *the man in the coat*.""", 640,
             [("MOTION_VIDEO", "LoadVideo", 420, [("file", "replace_hunter.mp4"), ("upload", "image")], "the performance", [("VIDEO", 0)]),
              ("WHO_VIDEO", "PrimitiveStringMultiline", 80, [("value", "woman")], "who to replace", None)]),
            ("Character", """**CHARACTER**: who you want to see. A full-body picture on a plain background is easiest: a frame of a **5-sheets** character sheet works well. The example is the **Knight**.

**WHO (picture)**: the word SAM uses to find them in this picture (usually *person*).""", 640,
             [("CHARACTER", "LoadImage", 420, [("image", "replace_knight.jpg"), ("upload", "image")], "who you want to see", None),
              ("WHO_PICTURE", "PrimitiveStringMultiline", 80, [("value", "person")], "usually person", None)]),
            ("Mode and prompt", """**REPLACE**: on = swap the person in the video for your character (keeps the video's world). Off = animate the character's own picture with the video's motion.

**PROMPT**: the *result*: the character's look and what happens, in the setting. The masks decide *where*; the prompt and picture decide *what it looks like*. With the **PROMPT HELPER** on, an idea is enough.""", 520,
             [("REPLACE", "PrimitiveBoolean", 70, [("value", True)], "off = animate the picture", None),
              ("PROMPT", "PrimitiveStringMultiline", 200, [("value", REPLACE_PROMPT)], "the result (an idea is enough with the helper)", None)]),
            helper_row("Type what should happen and it **looks at the video's first frame and your character** and writes the full description: the character's exact look, the action, the place. For REPLACE off, write the prompt yourself (helper Off)."),
            ("Quality", """**HEIGHT**: output height in pixels; the width follows the video's shape. 512 is the model's home (fast, ~4 min); 720 is sharper and about twice as slow.

**FAST** (default on): Lightx2v distill LoRA, 6 steps. Off = 40 steps with real CFG: ~7× slower.

**SEED**: a different take.""", 440,
             [("HEIGHT", "PrimitiveInt", 90, [("value", 512)], "pixels", None), ("FAST", "PrimitiveBoolean", 70, [("value", True)], "6 steps", None),
              ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "another take", None)])]
    return house_workflow(
        rows, shot_hood(replace_loaders, helper=helper_text("replace_helper"), finish=False),
        [body_step("Frames", "The first **81 frames**, resized to HEIGHT with the video's shape (multiples of 32). The first frame goes to the helper.",
                   ("VIDEO", "HEIGHT"), sized_frames(32), w=650),
         lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Write the prompt", canvas=False, stack=("FIRST_FRAME", "CHARACTER"), what_for="the shot"),
         body_step("Track the people (SAM 3.1)", """**SAM 3.1** finds the performer in every frame and the character in the picture. **SCAIL-2 Coloured Mask** paints each one's body parts in matching colours: that's how the model knows which part of the character goes where. REPLACE keeps the video's background; animate uses the picture's.""",
                   ("FRAMES", "CHARACTER", "WHO_VIDEO", "WHO_PICTURE", "REPLACE", "SAM_MODEL", "SAM_CLIP"), rp_track_body, w=650),
         body_step("Make the shot (SCAIL-2)", """**Wan 2.1 14B** fine-tuned as **SCAIL-2**, with a DPO LoRA (quality) and, when FAST, the Lightx2v LoRA (6 steps, no CFG). It's conditioned on the prompt, the frames (the pose), the masks and the character (pixels + CLIP vision). One pass, then a before | after video side by side.""",
                   ("FRAMES", "CHARACTER", "POSE_MASK", "REF_MASK", "FINAL_PROMPT", "REPLACE", "FAST", "SEED", "FPS",
                    "SCAIL_QUALITY", "SCAIL_FAST", "WAN_CLIP", "WAN_VISION", "WAN_VAE"), rp_model_body),
         two_video_result("face/replaced", "the result (saved)", "face/replaced_compare", "before | after (saved)")],
        """# Replace / animate a character · SCAIL-2

Give it a **video** (the motion) and a **picture of a character** (who you want to see).

- **REPLACE** on (default): the person in the video **becomes your character**. The background, the camera and the other people stay: character (or face) replacement.
- **REPLACE** off: **your character's picture comes to life** and moves the way the person in the video moves: motion transfer.

## Read it left to right
1. **CONTROL PANEL**: the video, the character, REPLACE, PROMPT (an idea is enough with the helper), quality.
2. **① Frames → ② Write the prompt → ③ Track the people → ④ Make the shot → ⑤ Result** (`output/face/`).

About 3.4 s of video (81 frames) per run, ~4 min at 512 with FAST (RTX 3090).""",
        next_note="""## Next →

- **Matte the new character**: **6-mattes/draw-and-track**.
- **Upscale the result**: **7-finish/upscale-video**.
- **A bruise or a cut**: **8-face-body/wounds**.
- **A new line of dialogue**: **8-face-body/lipsync**.""",
        built="""## How this was built

ComfyUI's template **SCAIL-2 Character Replacement (int8)**, unpacked into the house layout: the *Base* subgraph (segment 1). The template's *Extend* subgraph continues a clip in 76-frame steps from the last 5 frames: for longer shots, open the template and chain extends.

Changed: the size follows the video's shape, REPLACE drives both the mask colours and the model, FAST switches LoRA + steps + CFG together, a before | after video, and the **prompt helper** writes the description from the first frame and the character.

**Try this**: REPLACE off with a prompt for the picture's setting (a grey studio); HEIGHT 720.""",
        license_="Apache 2.0 (SCAIL-2, Wan 2.1), SAM License (SAM 3.1).")


WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
                "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
# Bernini gets a wounded still to copy and this one line. Asked in words alone it painted neon smears on the face (seen on every
# clip until 2027-01-01); the line in front is the system prompt it was trained with for editing.
COPY_WOUNDS = ("You are a helpful assistant specialized in video editing. Make the person in the video have exactly the same wounds, blood, bruises, dirt and "
               "make-up on the face as the person in the reference image. Keep everything else exactly the same.")
WOUND_PROMPT = ("fresh battle wounds: one thin deep cut across his left cheekbone with dark red blood that has run down to his jaw, a small split in his "
                "left eyebrow with a little dried blood, and smudges of soot and dirt on his forehead and nose")


def sized_frames(mult, length=81, w0=768, h0=512):
    """Video → the first `length` frames at HEIGHT with the video's shape (multiples of mult). Sets FRAMES, FPS, AUDIO, FIRST_FRAME."""
    def body(g, x, y, gets):
        comps = g.node("GetVideoComponents", (x, y), (380, 140), [], what="video → frames")
        take = g.node("ImageFromBatch", (x, y + 180), (380, 100), [("batch_index", 0), ("length", length)], what=f"the first {length} frames")
        size = g.node("GetImageSize", (x, y + 320), (380, 100), [], what="their size")
        wexp = g.node("ComfyMathExpression", (x + 420, y), (360, 120), [("expression", f"round(a / b * c / {mult}) * {mult}")], what="width (keeps the shape)",
                      sockets=M3)
        hexp = g.node("ComfyMathExpression", (x + 420, y + 160), (360, 120), [("expression", f"(a // {mult}) * {mult}")], what=f"height (multiple of {mult})",
                      sockets=M1)
        resize = g.node("ResizeImageMaskNode", (x + 420, y + 320), (360, 160), [("resize_type", "scale dimensions"), ("resize_type.width", w0),
                                                                                ("resize_type.height", h0), ("resize_type.crop", "center"), ("scale_method", "area")],
                        what="frames at the work size")
        first = g.node("ImageFromBatch", (x + 420, y + 520), (360, 100), [("batch_index", 0), ("length", 1)], what="the first frame (for the helper)")
        g.link(gets["VIDEO"], 0, comps, "video")
        g.link(comps, 0, take, "image")
        g.link(take, 0, size, "image")
        g.link(size, 0, wexp, "values.a", "INT")
        g.link(size, 1, wexp, "values.b", "INT")
        g.link(gets["HEIGHT"], 0, wexp, "values.c", "INT")
        g.link(gets["HEIGHT"], 0, hexp, "values.a", "INT")
        g.link(take, 0, resize, "input")
        g.link(wexp, 1, resize, "resize_type.width", "INT")
        g.link(hexp, 1, resize, "resize_type.height", "INT")
        g.link(resize, 0, first, "image")
        return [comps, take, size, wexp, hexp, resize, first, g.set_("FRAMES", resize, 0, (x + 420, y + 660)), g.set_("FPS", comps, 2, (x + 620, y + 660)),
                g.set_("FIRST_FRAME", first, 0, (x + 420, y + 710)), g.set_("AUDIO", comps, 1, (x + 620, y + 710))]
    return body


def wounds_loaders(g, x, y):
    R = "Comfy-Org/Bernini-R"
    LX = "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors"
    hi = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "wan2.2_bernini_r_high_noise_fp8_scaled.safetensors"), ("weight_dtype", "default")],
                what="loads Bernini-R high noise (the layout)", models=hf(R, "diffusion_models/wan2.2_bernini_r_high_noise_fp8_scaled.safetensors", "diffusion_models"))
    lo = g.node("UNETLoader", (x, y + 140), (440, 90), [("unet_name", "wan2.2_bernini_r_low_noise_fp8_scaled.safetensors"), ("weight_dtype", "default")],
                what="loads Bernini-R low noise (the detail)", models=hf(R, "diffusion_models/wan2.2_bernini_r_low_noise_fp8_scaled.safetensors", "diffusion_models"))
    lhi = g.node("LoraLoaderModelOnly", (x, y + 280), (440, 90), [("lora_name", LX), ("strength_model", 3.0)], what="Lightx2v on high, 3.0 (FAST)",
                 models=hf("Kijai/WanVideo_comfy", f"Lightx2v/{LX}", "loras"))
    llo = g.node("LoraLoaderModelOnly", (x, y + 420), (440, 90), [("lora_name", LX), ("strength_model", 1.5)], what="Lightx2v on low, 1.5 (FAST)")
    clip = g.node("CLIPLoader", (x, y + 560), (440, 110), [("clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), ("type", "wan"), ("device", "default")],
                  what="loads the text encoder (umT5)",
                  models=hf("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 720), (440, 60), [("vae_name", "Wan2_1_VAE_bf16.safetensors")], what="loads the Wan VAE",
                 models=hf("Kijai/WanVideo_comfy", "Wan2_1_VAE_bf16.safetensors", "vae"))
    g.link(hi, 0, lhi, "model")
    g.link(lo, 0, llo, "model")
    ID = "ideogram-ai/Ideogram-4.6-dev-Comfy"
    still = g.node("UNETLoader", (x, y + 840), (440, 90), [("unet_name", "ideogram_4.6_bf16.safetensors"), ("weight_dtype", "default")],
                   what="loads Ideogram 4.6, wounds the still", models=hf(ID, "diffusion_models/ideogram_4.6_bf16.safetensors", "diffusion_models"))
    sclip = g.node("CLIPLoader", (x, y + 980), (440, 110), [("clip_name", "qwen3vl_8b_bf16.safetensors"), ("type", "ideogram4"), ("device", "default")],
                   what="loads Ideogram's text encoder", models=hf("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_8b_bf16.safetensors", "text_encoders"))
    svae = g.node("VAELoader", (x, y + 1140), (440, 60), [("vae_name", "flux2-vae.safetensors")], what="loads Ideogram's VAE",
                  models=hf(ID, "vae/flux2-vae.safetensors", "vae"))
    m = [hi, lo, lhi, llo, clip, vae, still, sclip, svae, g.set_("STILL_MODEL", still, 0, (x + 470, y + 850)), g.set_("STILL_CLIP", sclip, 0, (x + 470, y + 990)),
         g.set_("STILL_VAE", svae, 0, (x + 470, y + 1150)), g.set_("HIGH", hi, 0, (x + 470, y + 10)), g.set_("LOW", lo, 0, (x + 470, y + 150)),
         g.set_("HIGH_FAST", lhi, 0, (x + 470, y + 290)), g.set_("LOW_FAST", llo, 0, (x + 470, y + 430)), g.set_("WAN_CLIP", clip, 0, (x + 470, y + 570)),
         g.set_("WAN_VAE", vae, 0, (x + 470, y + 730))]
    return m + mediapipe_loader(g, x, g.bottom(m) + 80)


def wd_still_body(g, x, y, gets):
    """The first frame with the wounds on it, by Ideogram 4.6: what the whole clip then copies."""
    big = g.node("ImageScaleToTotalPixels", (x, y), (380, 130), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)],
                 what="the first frame, large enough for fine cuts")
    size = g.node("GetImageSize", (x, y + 170), (380, 100), [], what="its size")
    enc = g.node("CLIPTextEncode", (x, y + 310), (380, 160), [("text", "")], what="reads the edit")
    ref = g.node("ReferenceMultiLatent", (x, y + 510), (380, 220), [("resolution", "keep resolution")], what="shows it the first frame",
                 sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7}, {"name": "vae", "type": "VAE", "shape": 7},
                          {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"}, {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
    x2 = x + 420
    sched = g.node("Ideogram4Scheduler", (x2, y), (360, 210), [("steps", 12), ("width", 1024), ("height", 1024), ("mu", 1.25), ("std", 2.25), ("alpha", 0.25)],
                   what="12 steps for this size")
    noise = g.node("RandomNoise", (x2, y + 250), (360, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    guider = g.node("BasicGuider", (x2, y + 380), (360, 70), [], what="follows the edit and the frame")
    sampler = g.node("KSamplerSelect", (x2, y + 490), (360, 60), [("sampler_name", "euler")], what="euler")
    sca = g.node("SamplerCustomAdvanced", (x2, y + 590), (360, 140), [], what="draws the wounds")
    dec = g.node("VAEDecode", (x2, y + 770), (360, 60), [], what="the wounded still")
    L = g.link
    L(gets["FIRST_FRAME"], 0, big, "image"); L(big, 0, size, "image"); L(gets["STILL_CLIP"], 0, enc, "clip"); L(gets["FINAL_EDIT"], 0, enc, "text", "STRING")
    L(enc, 0, ref, "positive"); L(gets["STILL_VAE"], 0, ref, "vae"); L(big, 0, ref, "images.image0")
    L(size, 0, sched, "width", "INT"); L(size, 1, sched, "height", "INT"); L(gets["SEED"], 0, noise, "noise_seed", "INT")
    L(gets["STILL_MODEL"], 0, guider, "model"); L(ref, 0, guider, "conditioning")
    L(noise, 0, sca, "noise"); L(guider, 0, sca, "guider"); L(sampler, 0, sca, "sampler"); L(sched, 0, sca, "sigmas"); L(ref, 2, sca, "latent_image")
    L(sca, 0, dec, "samples"); L(gets["STILL_VAE"], 0, dec, "vae")
    return [big, size, enc, ref, sched, noise, guider, sampler, sca, dec, g.set_("WOUNDED_STILL", dec, 0, (x2, y + 870))]


def wd_model_body(g, x, y, gets):
    shi = g.node("ComfySwitchNode", (x, y), (380, 100), [("switch", True)], what="FAST? high + LoRA : high")
    slo = g.node("ComfySwitchNode", (x, y + 140), (380, 100), [("switch", True)], what="FAST? low + LoRA : low")
    pos = g.node("CLIPTextEncode", (x, y + 280), (380, 90), [("text", COPY_WOUNDS)], what="copy the still's wounds")
    neg = g.node("CLIPTextEncode", (x, y + 410), (380, 120), [("text", WAN_NEGATIVE)], what="negative (Wan's standard list)")
    x2 = x + 420
    size2 = g.node("GetImageSize", (x2, y), (360, 100), [], what="size and length")
    BC = [("width", 720), ("height", 480), ("length", 81), ("batch_size", 1), ("ref_max_size", 848)]
    BS = [{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING"}, {"name": "vae", "type": "VAE"},
          {"name": "source_video", "type": "IMAGE", "shape": 7}, {"name": "reference_video", "type": "IMAGE", "shape": 7},
          {"name": "reference_images.reference_image_0", "type": "IMAGE", "shape": 7, "label": "reference_image_0"}]
    cond = g.node("BerniniConditioning", (x2, y + 140), (360, 260), BC, what="your clip + the wounded still", sockets=BS)
    st = {}
    for i, (k, v, ty) in enumerate((("steps (quality)", 40, "PrimitiveInt"), ("steps (fast)", 6, "PrimitiveInt"), ("split at (quality)", 20, "PrimitiveInt"),
                                    ("split at (fast)", 3, "PrimitiveInt"), ("cfg (quality)", 5.0, "PrimitiveFloat"), ("cfg (fast)", 1.0, "PrimitiveFloat"))):
        st[k] = g.node(ty, (x2 + (i % 2) * 190, y + 440 + (i // 2) * 110), (170, 80), [("value", v)], what=k)
    sw = {}
    for j, (name, a, b) in enumerate((("FAST? 6 : 40 steps", "steps (quality)", "steps (fast)"), ("FAST? split 3 : 20", "split at (quality)", "split at (fast)"),
                                      ("FAST? cfg 1 : 5", "cfg (quality)", "cfg (fast)"))):
        sw[name] = g.node("ComfySwitchNode", (x2, y + 790 + j * 140), (360, 100), [("switch", True)], what=name)
        g.link(st[a], 0, sw[name], "on_false")
        g.link(st[b], 0, sw[name], "on_true")
        g.link(gets["FAST"], 0, sw[name], "switch", "BOOLEAN")
    x3 = x2 + 400
    sched = g.node("BasicScheduler", (x3, y), (360, 130), [("scheduler", "simple"), ("steps", 6), ("denoise", 1.0)], what="the steps")
    split = g.node("SplitSigmas", (x3, y + 170), (360, 80), [("step", 3)], what="high steps | low steps")
    sel = g.node("KSamplerSelect", (x3, y + 290), (360, 60), [("sampler_name", "res_multistep")], what="res_multistep")
    s1 = g.node("SamplerCustom", (x3, y + 390), (360, 260), [("add_noise", True), ("noise_seed", 7), ("control_after_generate", "fixed"), ("cfg", 1.0)],
                what="1 · high noise: the layout")
    s2 = g.node("SamplerCustom", (x3, y + 690), (360, 260), [("add_noise", False), ("noise_seed", 0), ("control_after_generate", "fixed"), ("cfg", 1.0)],
                what="2 · low noise: the detail")
    dec = g.node("VAEDecode", (x3, y + 990), (360, 50), [], what="latent → frames")
    g.link(gets["HIGH"], 0, shi, "on_false")
    g.link(gets["HIGH_FAST"], 0, shi, "on_true")
    g.link(gets["LOW"], 0, slo, "on_false")
    g.link(gets["LOW_FAST"], 0, slo, "on_true")
    g.link(gets["FAST"], 0, shi, "switch", "BOOLEAN")
    g.link(gets["FAST"], 0, slo, "switch", "BOOLEAN")
    g.link(gets["WAN_CLIP"], 0, pos, "clip")
    g.link(gets["WAN_CLIP"], 0, neg, "clip")
    g.link(gets["FRAMES"], 0, size2, "image")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(gets["WAN_VAE"], 0, cond, "vae")
    g.link(gets["FRAMES"], 0, cond, "source_video")
    g.link(gets["WOUNDED_STILL"], 0, cond, "reference_images.reference_image_0")
    g.link(size2, 0, cond, "width", "INT")
    g.link(size2, 1, cond, "height", "INT")
    g.link(size2, 2, cond, "length", "INT")
    g.link(gets["LOW"], 0, sched, "model")
    g.link(sw["FAST? 6 : 40 steps"], 0, sched, "steps", "INT")
    g.link(sched, 0, split, "sigmas")
    g.link(sw["FAST? split 3 : 20"], 0, split, "step", "INT")
    for smp, model, sig in ((s1, shi, 0), (s2, slo, 1)):
        g.link(model, 0, smp, "model")
        g.link(cond, 0, smp, "positive")
        g.link(cond, 1, smp, "negative")
        g.link(sel, 0, smp, "sampler")
        g.link(split, sig, smp, "sigmas")
        g.link(sw["FAST? cfg 1 : 5"], 0, smp, "cfg", "FLOAT")
    g.link(cond, 2, s1, "latent_image")
    g.link(gets["SEED"], 0, s1, "noise_seed", "INT")
    g.link(s1, 0, s2, "latent_image")
    g.link(s2, 0, dec, "samples")
    g.link(gets["WAN_VAE"], 0, dec, "vae")
    return [shi, slo, pos, neg, size2, cond, *st.values(), *sw.values(), sched, split, sel, s1, s2, dec, g.set_("EDITED", dec, 0, (x3, y + 1080))]


def wd_face_body(g, x, y, gets):
    lm = g.node("MediaPipeFaceLandmarker", (x, y), (380, 200), [("detector_variant", "full"), ("num_faces", 1), ("min_confidence", 0.5),
                                                                ("missing_frame_fallback", "interpolate")], what="tracks the face (original frames)")
    fm = g.node("MediaPipeFaceMask", (x, y + 240), (380, 90), [("regions", "all")], what="the face mask")
    grow = g.node("GrowMaskWithBlur", (x, y + 370), (380, 300), [("expand", 24), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False),
                                                                 ("blur_radius", 8.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)],
                   what="grown by FACE MARGIN, soft edge")
    paste = g.node("ImageCompositeMasked", (x, y + 710), (380, 160), [("x", 0), ("y", 0), ("resize_source", False)], what="the edit inside the face only")
    osw = g.node("ComfySwitchNode", (x + 420, y), (360, 100), [("switch", True)], what="ONLY FACE? pasted : whole frame")
    out = g.node("CreateVideo", (x + 420, y + 140), (360, 100), [("fps", 24.0)], what="the result video")
    stitch = g.node("ImageStitch", (x + 420, y + 280), (360, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                    what="before | after")
    cmp = g.node("CreateVideo", (x + 420, y + 480), (360, 100), [("fps", 24.0)], what="compare video")
    g.link(gets["DETECTOR"], 0, lm, "face_detection_model")
    g.link(gets["FRAMES"], 0, lm, "image")
    g.link(lm, 0, fm, "face_landmarks")
    g.link(fm, 0, grow, "mask")
    g.link(gets["MARGIN"], 0, grow, "expand", "INT")
    g.link(gets["FRAMES"], 0, paste, "destination")
    g.link(gets["EDITED"], 0, paste, "source")
    g.link(grow, 0, paste, "mask")
    g.link(gets["EDITED"], 0, osw, "on_false")
    g.link(paste, 0, osw, "on_true")
    g.link(gets["ONLY_FACE"], 0, osw, "switch", "BOOLEAN")
    g.link(osw, 0, out, "images")
    g.link(gets["FPS"], 0, out, "fps", "FLOAT")
    g.link(gets["FRAMES"], 0, stitch, "image1")
    g.link(osw, 0, stitch, "image2")
    g.link(stitch, 0, cmp, "images")
    g.link(gets["FPS"], 0, cmp, "fps", "FLOAT")
    return [lm, fm, grow, paste, osw, out, stitch, cmp, g.set_("RESULT", out, 0, (x + 420, y + 620)), g.set_("COMPARE", cmp, 0, (x + 420, y + 670))]


def wounds():
    rows = [("Your video", VIDEO_ROW_NOTE + " The first 81 frames (3.4 s) are used. Pick a clip where the face is **big in frame** (a close-up): on a medium shot the face is a few hundred pixels and the bruise barely reads. The example is the **Knight** after a battle, his face still clean.", 520,
             [("VIDEO", "LoadVideo", 420, [("file", "wounds_knight.mp4"), ("upload", "image")], "a clip with a face", None)]),
            ("The wound", """**EDIT**: what to add and where, on the person's own left or right. An idea is enough with the **PROMPT HELPER** on. With it Off, add what must stay: *keep his face, hair, clothes and the light exactly the same*.

It's drawn on **one still first**, then the whole clip copies that still. Look at the still in **③**: not the wound you want? Change EDIT or SEED.

**Ideas**: *a black eye two days old and a split lip* · *three claw marks, half healed, down his right cheek* · *dried blood under her nose, a grazed chin*.""", 620,
             [("EDIT", "PrimitiveStringMultiline", 200, [("value", WOUND_PROMPT)], "what to add (an idea is enough with the helper)", None)]),
            helper_row("Type the wound (*a black eye and a split lip*) and it **looks at the first frame** and writes the precise edit: colour, size, which side, and everything that must stay the same. **Qwen** is the default here: *Local* likes strong colours, and bruises come out blue.", default="Qwen"),
            ("Limit and quality", """**ONLY CHANGE THE FACE**: on = the edit is kept only inside the tracked face (grown by FACE MARGIN, soft edge), so the background, hair and clothes stay the original pixels. Off = the whole frame is Bernini's output (for edits on clothes, hands, the scene).

**HEIGHT**: 480 (fast) to 720; the width follows the video.

**FAST** (default on): Lightx2v LoRA, 6 steps, ~6 min on a 3090. Off = 40 steps with CFG 5: tested at 73 min with no visible gain.""", 560,
             [("ONLY_CHANGE_THE_FACE", "PrimitiveBoolean", 70, [("value", True)], "keep everything else", [("ONLY_FACE", 0)]),
              ("FACE_MARGIN", "PrimitiveInt", 90, [("value", 24)], "pixels", [("MARGIN", 0)]),
              ("HEIGHT", "PrimitiveInt", 90, [("value", 480)], "pixels", None),
              ("FAST", "PrimitiveBoolean", 70, [("value", True)], "6 steps", None),
              ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "another take", None)])]
    return house_workflow(
        rows, shot_hood(wounds_loaders, helper=helper_text("wound_helper"), finish=False),
        [body_step("Frames", "The first **81 frames**, at HEIGHT with the video's shape (multiples of 16). The first frame goes to the helper.",
                   ("VIDEO", "HEIGHT"), sized_frames(16, w0=720, h0=480), w=650),
         lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Write the edit", image="FIRST_FRAME", canvas=False, prompt="EDIT", out="FINAL_EDIT",
                                        what_for="the edit"),
         body_step("Wound the first frame (Ideogram 4.6)", """One still decides what the wound looks like. **Check it here**: the whole clip copies this picture. To run only this far: click its preview and press the **▶** in the small bar above it.""",
                   ("FIRST_FRAME", "FINAL_EDIT", "SEED", "STILL_MODEL", "STILL_CLIP", "STILL_VAE"), wd_still_body),
         body_step("Edit the clip (Bernini-R)", """**Wan 2.2** has two experts: **high noise** decides the layout in the first steps, **low noise** paints the detail (SplitSigmas cuts the schedule between them). Your clip and the **wounded still** go in through **Bernini Conditioning**, and it copies the wounds onto every frame. FAST switches the LoRAs, steps and CFG together.""",
                   ("FRAMES", "WOUNDED_STILL", "FAST", "SEED", "HIGH", "LOW", "HIGH_FAST", "LOW_FAST", "WAN_CLIP", "WAN_VAE"), wd_model_body),
         body_step("Keep it on the face", "**MediaPipe** tracks the face in the original frames (like **face-track**); with ONLY CHANGE THE FACE on, the edited frames are pasted back only inside that mask, so nothing else in the shot can drift.",
                   ("FRAMES", "EDITED", "ONLY_FACE", "MARGIN", "FPS", "DETECTOR"), wd_face_body, w=650),
         two_video_result("face/wounds", "the result (saved)", "face/wounds_compare", "before | after (saved)")],
        """# Wounds, bruises, blood · on a moving face

Describe a wound. **Ideogram 4.6** draws it on the first frame, and **Bernini-R** copies it **through the whole clip**, following the face as it moves: bruises, cuts, blood, dirt, sweat, make-up, scars.

**ONLY CHANGE THE FACE** (default on) pastes the edit back **inside a tracked face mask**, so the background, hair and clothes stay the original pixels.

## Read it left to right
1. **CONTROL PANEL**: VIDEO, the EDIT (an idea is enough with the helper), limit and quality.
2. **① Frames → ② Write the edit → ③ Wound the first frame → ④ Edit the clip → ⑤ Keep it on the face → ⑥ Result** (`output/face/`).

About 8½ minutes for 81 frames with FAST on (RTX 3090). For a **still**, use **2-edit/edit** with a painted mask: same idea, seconds instead of minutes.""",
        next_note="""## Next →

- **Upscale it**: **7-finish/upscale-video**.
- **The lens and film look**: **7-finish/lens-film-finish (video)**.
- **Masks to comp the effect by hand**: **8-face-body/face-track** (skin mask).""",
        built="""## How this was built

ComfyUI's template **Bernini-R Video Editing**, unpacked into the house layout: the two-expert Wan 2.2 sampler, the turbo switches and one reference image: the wounded still.

Asked in words alone, Bernini painted bright smears on the face. With a still to copy, the wound looks the same on every frame (compared 2027-01-01; for the still, Ideogram 4.6 against FLUX 3 Klein and Qwen Image 2.1).

Added: the face-only paste-back with the **face-track** nodes, and the **prompt helper**, which sees the first frame and writes the edit for the still.

**Try this**: EDIT *light stubble and a black eye*; ONLY CHANGE THE FACE off and compare the background.""",
        license_="Apache 2.0 (Bernini-R, Wan 2.2, MediaPipe). **Ideogram 4.6 is non-commercial.**")


def body_loaders(g, x, y):
    sam = g.node("CheckpointLoaderSimple", (x, y), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")], what="loads SAM 3.1, follows WHO",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    det = g.node("UNETLoader", (x, y + 160), (440, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")],
                 what="loads RT-DETR, finds people", models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
    moge = g.node("LoadMoGeModel", (x, y + 300), (440, 60), [("model_name", "moge_3_vitg_fp16.safetensors")], what="loads MoGe 3, measures the lens",
                  models=hf("Comfy-Org/MoGe", "geometry_estimation/moge_3_vitg_fp16.safetensors", "geometry_estimation"))
    body = g.node("SAM3DBody_Loader", (x, y + 410), (440, 60), [("model_file", "sam_3d_body_dinov3_int8_convrot.safetensors")], what="loads SAM 3D Body",
                  models=hf("Comfy-Org/sam-3d-body", "detection/sam_3d_body_dinov3_int8_convrot.safetensors", "detection"))
    return [sam, det, moge, body, g.set_("SAM_MODEL", sam, 0, (x + 470, y + 10)), g.set_("SAM_CLIP", sam, 1, (x + 470, y + 60)),
            g.set_("PERSON_FINDER", det, 0, (x + 470, y + 170)), g.set_("MOGE_MODEL", moge, 0, (x + 470, y + 310)), g.set_("BODY_MODEL", body, 0, (x + 470, y + 420))]


def bc_find_body(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (380, 140), [], what="video → frames, fps")
    txt = g.node("CLIPTextEncode", (x, y + 180), (380, 100), [("text", "")], what="WHO, for SAM")
    trk = g.node("SAM3_VideoTrack", (x, y + 320), (380, 160), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)], what="tracks the person")
    box = g.node("RTDETR_detect", (x + 420, y), (380, 130), [("threshold", 0.5), ("class_name", "person"), ("max_detections", 100)], what="boxes around people")
    mg = g.node("MoGeInference", (x + 420, y + 170), (380, 230), [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True),
                                                                  ("apply_mask", True), ("refine_steps", 3)], what="the scene's geometry")
    fov = g.node("MoGeGeometryToFOV", (x + 420, y + 440), (380, 100), [("axis", "vertical"), ("unit", "degrees")], what="→ the lens's field of view")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(gets["SAM_CLIP"], 0, txt, "clip")
    g.link(gets["WHO"], 0, txt, "text", "STRING")
    g.link(comps, 0, trk, "images")
    g.link(gets["SAM_MODEL"], 0, trk, "model")
    g.link(txt, 0, trk, "conditioning")
    g.link(gets["PERSON_FINDER"], 0, box, "model")
    g.link(comps, 0, box, "image")
    g.link(gets["MOGE_MODEL"], 0, mg, "moge_model")
    g.link(comps, 0, mg, "image")
    g.link(mg, 0, fov, "moge_geometry")
    return [comps, txt, trk, box, mg, fov, g.set_("FRAMES", comps, 0, (x, y + 520)), g.set_("FPS", comps, 2, (x + 200, y + 520)),
            g.set_("TRACK", trk, 0, (x, y + 570)), g.set_("BOXES", box, 0, (x + 420, y + 580)), g.set_("FOV", fov, 0, (x + 620, y + 580))]


def bc_capture_body(g, x, y, gets):
    pred = g.node("SAM3DBody_Predict", (x, y), (380, 150), [("run_hand_refinement", True), ("fov", 0.0), ("batch_size", 64)], what="body + hands, every frame")
    face = g.node("SAM3DBody_FaceExpression", (x, y + 190), (380, 250), [("strength", 1.0), ("mouth_strength", 1.0), ("eye_strength", 2.0), ("brow_strength", 2.0),
                                                                         ("input_threshold", 0.02), ("blendshape_smooth_window", 7)], what="+ the face shapes (MediaPipe)")
    sm = g.node("SAM3DBody_Smooth", (x, y + 480), (380, 160), [("strength", 1.0), ("method", "gaussian"), ("window", 7), ("rotation_threshold_degrees", 15.0)],
                what="smooths the motion (SMOOTHING)")
    g.link(gets["BODY_MODEL"], 0, pred, "sam3d_body_model")
    g.link(gets["FRAMES"], 0, pred, "image")
    g.link(gets["FOV"], 0, pred, "fov", "FLOAT")
    g.link(gets["TRACK"], 0, pred, "track_data")
    g.link(gets["BOXES"], 0, pred, "bboxes")
    g.link(gets["BODY_MODEL"], 0, face, "sam3d_body_model")
    g.link(pred, 0, face, "mhr_pose_data")
    g.link(gets["FRAMES"], 0, face, "image")
    g.link(gets["EXPRESSION"], 0, face, "strength", "FLOAT")
    g.link(face, 0, sm, "mhr_pose_data")
    g.link(gets["SMOOTHING"], 0, sm, "strength", "FLOAT")
    return [pred, face, sm, g.set_("POSE", sm, 0, (x, y + 680))]


def bc_files_body(g, x, y, gets):
    over = g.node("SAM3DBody_Render", (x, y), (380, 230), [("width", 0), ("height", 0), ("render_style", "mesh"), ("render_style.shader", "default"),
                  ("render_style.opacity", 0.6), ("render_style.person_palette_falloff", 0.6), ("render_style.region", "full_body")], what="the mesh over the clip")
    ov_v = g.node("CreateVideo", (x, y + 270), (380, 100), [("fps", 24.0)], what="check video")
    fr = g.node("SAM3DBody_Render", (x, y + 410), (380, 280), [("width", 0), ("height", 0), ("render_style", "mesh"), ("render_style.shader", "rainbow_face_semantic"),
                ("render_style.shader.rainbow_tilt_z", -35.0), ("render_style.shader.rainbow_tilt_x", 0.0), ("render_style.opacity", 1.0),
                ("render_style.person_palette_falloff", 0.6), ("render_style.region", "full_body")], what="the mesh alone, face regions coloured")
    fr_v = g.node("CreateVideo", (x, y + 730), (380, 100), [("fps", 24.0)], what="face render video")
    glb = g.node("BuildPoseFile", (x + 420, y), (380, 230), [("format", "glb"), ("format.mesh_style", "body_mesh"), ("format.mesh_style.bone_vis", "off"),
                 ("format.mesh_style.shader", "default"), ("format.bone_smooth_window", 0), ("fps", 24.0), ("camera_translation", "off"), ("track_index", -1)],
                 what="animated body (GLB)")
    bvh = g.node("BuildPoseFile", (x + 420, y + 270), (380, 170), [("format", "bvh"), ("format.units", "cm"), ("fps", 24.0), ("camera_translation", "off"),
                 ("track_index", -1)], what="skeleton mocap (BVH)")
    g.link(gets["POSE"], 0, over, "pose_data")
    g.link(gets["FRAMES"], 0, over, "background")
    g.link(over, 0, ov_v, "images")
    g.link(gets["FPS"], 0, ov_v, "fps", "FLOAT")
    g.link(gets["POSE"], 0, fr, "pose_data")
    g.link(fr, 0, fr_v, "images")
    g.link(gets["FPS"], 0, fr_v, "fps", "FLOAT")
    for n in (glb, bvh):
        g.link(gets["POSE"], 0, n, "pose_data")
        g.link(gets["BODY_MODEL"], 0, n, "sam3d_body_model")
        g.link(gets["FPS"], 0, n, "fps", "FLOAT")
    return [over, ov_v, fr, fr_v, glb, bvh, g.set_("CHECK_VIDEO", ov_v, 0, (x + 420, y + 480)), g.set_("FACE_VIDEO", fr_v, 0, (x + 420, y + 530)),
            g.set_("GLB", glb, 0, (x + 420, y + 580)), g.set_("BVH", bvh, 0, (x + 420, y + 630))]


def bc_result(g, x, y, num):
    gets = [g.get(n, (x, yy)) for n, yy in (("CHECK_VIDEO", 0), ("FACE_VIDEO", 560), ("GLB", 1120), ("BVH", 1170))]
    sv1 = g.node("SaveVideo", (x + 270, 0), (800, 520), [("filename_prefix", "body/check"), ("format", "auto"), ("format.codec", "auto")],
                 what="CHECK: the mesh over the clip (saved)")
    sv2 = g.node("SaveVideo", (x + 270, 560), (800, 520), [("filename_prefix", "body/face_render"), ("format", "auto"), ("format.codec", "auto")],
                 what="FACE: the expressions on the mesh (saved)")
    s3d = g.node("Save3DAdvanced", (x + 1110, 0), (640, 520), [("filename_prefix", "body/body"), ("viewport_state", ""), ("width", 1024), ("height", 1024)],
                 what="3D body, GLB (saved; drag to orbit)")
    sbv = g.node("Save3DAdvanced", (x + 1110, 560), (640, 300), [("filename_prefix", "body/mocap"), ("viewport_state", ""), ("width", 1024), ("height", 1024)],
                 what="mocap, BVH (saved)")
    g.link(gets[0], 0, sv1, "video")
    g.link(gets[1], 0, sv2, "video")
    g.link(gets[2], 0, s3d, "model_3d")
    g.link(gets[3], 0, sbv, "model_3d")
    members = gets + [sv1, sv2, s3d, sbv]
    g.group(f"{num} Result (files in output/body/)", members, G_RESULT)
    return members


def body_capture():
    rows = [("Your video", """**VIDEO**: one person moving is the easy case. Keep it short (5–10 s); hands and face must be visible for fingers and expressions. Full body is best; half body works. The example is the **Knight** swinging a sword.""", 520,
             [("VIDEO", "LoadVideo", 420, [("file", "capture_knight.mp4"), ("upload", "image")], "a clip with a person", None)]),
            ("Who and how", """**WHO**: a word for the person to capture (*woman*, *man in a suit*, *child*). SAM 3.1 follows them through the clip so other people don't get mixed in.

**EXPRESSION**: how strongly the face shapes follow the face. **1** = as measured; **1.5** for readable acting on a stylised character; **0** = a neutral face.

**SMOOTHING**: removes jitter from the body motion. **1** = default; **0** = raw; higher = calmer but softer.""", 520,
             [("WHO", "PrimitiveString", 70, [("value", "man")], "who to capture", None),
              ("EXPRESSION", "PrimitiveFloat", 90, [("value", 1.0)], "0 neutral … 1.5 strong", None),
              ("SMOOTHING", "PrimitiveFloat", 90, [("value", 1.0)], "0 raw … 2 calm", None)])]
    return house_workflow(
        rows, models_hood(body_loaders),
        [body_step("Find the person and the lens", """**SAM 3.1** follows WHO through the clip; **RT-DETR** draws boxes around people; **MoGe 3** measures the scene to get the lens's **field of view**, so the 3D body sits at the right scale and perspective.""",
                   ("VIDEO", "WHO", "SAM_MODEL", "SAM_CLIP", "PERSON_FINDER", "MOGE_MODEL"), bc_find_body),
         body_step("Capture (SAM 3D Body)", """**SAM 3D Body** (Meta) fits a full parametric body (MHR: 127 bones, hands included) to every frame. It doesn't read faces, so MediaPipe's face landmarks become **72 face shapes**. A Gaussian filter over time smooths the motion.""",
                   ("FRAMES", "TRACK", "BOXES", "FOV", "EXPRESSION", "SMOOTHING", "BODY_MODEL"), bc_capture_body, w=650),
         body_step("Renders and files", """Two check renders (the mesh over the clip; the mesh alone with face regions coloured) and two files: an animated **GLB** (mesh + bones + face shapes) for 3D apps and a **BVH** (bones only) for retargeting.""",
                   ("POSE", "FRAMES", "FPS", "BODY_MODEL"), bc_files_body),
         bc_result],
        """# Body and face capture · SAM 3D Body

Motion capture from an ordinary clip: no suit, no markers. For one person it gives:

- an animated **3D body (GLB)**: a skinned mesh with 127 bones and **72 face shapes** (smile, blink, jaw, brows) keyed on every frame, for Blender, Maya, Houdini, Unreal;
- **BVH** mocap: the skeleton only, for retargeting onto any character;
- a **check video** (the mesh over the clip) and a **face render** (expressions on the mesh).

## Read it left to right
1. **CONTROL PANEL**: VIDEO, WHO, EXPRESSION, SMOOTHING.
2. **① Find the person and the lens → ② Capture → ③ Renders and files → ④ Result** (`output/body/`).

About 2½ minutes for 5 s at 24 fps (RTX 3090, loading MoGe 3 included).""",
        next_note="""## Next →

- **Blender**: *File → Import → glTF* for the body (face shapes under *Shape Keys*), or *Import → BVH* and retarget to your rig.
- **Drive another character with this motion**: **8-face-body/replace** (REPLACE off).
- **Face masks for compositing**: **8-face-body/face-track**.""",
        built="""## How this was built

ComfyUI's template **SAM 3D Body**, unpacked into the house layout. Changed: the int8 body model (2 GB instead of 2.8), **one** person tracked by word, **MoGe 3** for the field of view (the same geometry model as **3-passes**), and two exports: the **body mesh GLB with face shapes** and **BVH**.

**Save 3D (Advanced)** shows the GLB in a 3D viewer right in the node: drag to orbit, scroll to zoom.

**Try this**: EXPRESSION 1.5; SMOOTHING 0 vs 2 (watch the hands); *camera_translation* *absolute* in the GLB node to keep a walk through space.""",
        license_="SAM License (SAM 3D Body, SAM 3.1), MIT (MoGe), Apache 2.0 (MediaPipe, RT-DETR).")


LIPSYNC_PROMPT = ('A woman with long silver braids, a white fur mantle and a necklace of dragon teeth stands in a great hall of dragon bones at night, fires burning far behind her, looking at the camera, '
                  'speaking in English saying: "Wake the others. Tonight we hunt the dragon."')
LTX_SIGMAS_1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_SIGMAS_2 = "0.909375, 0.725, 0.421875, 0.0"


def lipsync_loaders(g, x, y):
    R = "Lightricks/LTX-2.5"
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads LTX-2.5 (distilled, int8)", models=hf(R, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    dub = g.node("LTXICLoRALoaderModelOnly", (x, y + 140), (440, 100), [("lora_name", "ltx-2.3-22b-ic-lora-dubit-0.9.safetensors"), ("strength_model", 1.0)],
                 what="adds the Dub-It IC-LoRA", models=hf("Lightricks/LTX-2.3-22b-IC-LoRA-DubIt", "ltx-2.3-22b-ic-lora-dubit-0.9.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, y + 290), (440, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  what="loads the text model (Gemma 4 12B)", models=hf(R, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 450), (440, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], what="loads the video VAE",
                  models=hf(R, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, y + 560), (440, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], what="loads the audio VAE",
                  models=hf(R, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    upm = g.node("LatentUpscaleModelLoader", (x, y + 670), (440, 60), [("model_name", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")],
                 what="loads the 2× latent upscaler", models=hf(R, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"))
    g.link(unet, 0, dub, "model")
    m = [unet, dub, clip, vvae, avae, upm] + [g.set_(n, src, 0, (x + 470, y + yy)) for n, src, yy in
                                              (("MODEL", dub, 150), ("CLIP", clip, 300), ("VAE", vvae, 460), ("AUDIO_VAE", avae, 570), ("UPSCALER", upm, 680))]
    return m + mediapipe_loader(g, x, g.bottom(m) + 80)


def ls_frames_body(g, x, y, gets):
    c1, c2, c3 = x, x + 400, x + 800
    comps = g.node("GetVideoComponents", (c1, y), (360, 140), [], what="frames, sound, fps")
    first = g.node("ImageFromBatch", (c1, y + 180), (360, 100), [("batch_index", 0), ("length", 1)], what="the first frame (for the helper)")
    lm = g.node("MediaPipeFaceLandmarker", (c1, y + 320), (360, 200), [("detector_variant", "full"), ("num_faces", 1), ("min_confidence", 0.5),
                                                                      ("missing_frame_fallback", "interpolate")], what="finds the face")
    fm = g.node("MediaPipeFaceMask", (c1, y + 560), (360, 250), [("regions", "custom"), ("regions.face_oval", True), ("regions.lips", False),
                                                               ("regions.left_eye", False), ("regions.right_eye", False), ("regions.irises", False)], what="the face oval")
    mult = g.node("ComfyMathExpression", (c1, y + 850), (360, 120), [("expression", "a / b")], what="box size (zoom ÷ smoothing)", sockets=M3[:2])
    bc = g.node("BatchCropFromMask", (c1, y + 1010), (360, 160), [("crop_size_mult", 1.0), ("bbox_smooth_alpha", 0.3)], what="crops around the face")
    pick = g.node("ComfySwitchNode", (c1, y + 1210), (360, 100), [("switch", False)], what="CROP TO FACE? face box : full frame")
    fsize = g.node("GetImageSize", (c2, y), (360, 100), [], what="work frames: size")
    w1 = g.node("ComfyMathExpression", (c2, y + 140), (360, 120), [("expression", "round(sqrt(c * 1000000 * a / b) / 32) * 32")], what="pass 1 width", sockets=M3)
    h1 = g.node("ComfyMathExpression", (c2, y + 300), (360, 120), [("expression", "round(sqrt(c * 1000000 * b / a) / 32) * 32")], what="pass 1 height", sockets=M3)
    w2 = g.node("ComfyMathExpression", (c2, y + 460), (360, 110), [("expression", "a * 2")], what="pass 2 width", sockets=M1)
    h2 = g.node("ComfyMathExpression", (c2, y + 610), (360, 110), [("expression", "a * 2")], what="pass 2 height", sockets=M1)
    r1 = g.node("ResizeImageMaskNode", (c2, y + 760), (360, 160), [("resize_type", "scale dimensions"), ("resize_type.width", 896), ("resize_type.height", 576),
                                                                  ("resize_type.crop", "disabled"), ("scale_method", "area")], what="frames at pass 1 size")
    r2 = g.node("ResizeImageMaskNode", (c2, y + 960), (360, 160), [("resize_type", "scale dimensions"), ("resize_type.width", 1792), ("resize_type.height", 1152),
                                                                  ("resize_type.crop", "disabled"), ("scale_method", "area")], what="frames at pass 2 size")
    allc = g.node("GetImageSize", (c3, y), (360, 100), [], what="frames in the clip")
    n8 = g.node("ComfyMathExpression", (c3, y + 140), (360, 110), [("expression", "int((a + 6) / 8) * 8 + 1")], what="→ 8n + 1, rounded up (LTX's rule)", sockets=M1)
    secs = g.node("ComfyMathExpression", (c3, y + 290), (360, 120), [("expression", "a / b")], what="clip seconds", sockets=M3[:2])
    fint = g.node("LTXFloatToInt", (c3, y + 450), (360, 60), [("a", 24.0)], what="fps as a whole number")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(comps, 0, first, "image")
    g.link(comps, 0, allc, "image")
    g.link(allc, 2, n8, "values.a", "INT")
    g.link(gets["DETECTOR"], 0, lm, "face_detection_model")
    g.link(comps, 0, lm, "image")
    g.link(lm, 0, fm, "face_landmarks")
    g.link(gets["ZOOM"], 0, mult, "values.a", "FLOAT")
    g.link(gets["SMOOTH"], 0, mult, "values.b", "FLOAT")
    g.link(comps, 0, bc, "original_images")
    g.link(fm, 0, bc, "masks")
    g.link(mult, 0, bc, "crop_size_mult", "FLOAT")
    g.link(gets["SMOOTH"], 0, bc, "bbox_smooth_alpha", "FLOAT")
    g.link(comps, 0, pick, "on_false")
    g.link(bc, 1, pick, "on_true")
    g.link(gets["CROP"], 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, fsize, "image")
    for e in (w1, h1):
        g.link(fsize, 0, e, "values.a", "INT")
        g.link(fsize, 1, e, "values.b", "INT")
        g.link(gets["SIZE"], 0, e, "values.c", "FLOAT")
    g.link(w1, 1, w2, "values.a", "INT")
    g.link(h1, 1, h2, "values.a", "INT")
    g.link(pick, 0, r1, "input")
    g.link(w1, 1, r1, "resize_type.width", "INT")
    g.link(h1, 1, r1, "resize_type.height", "INT")
    g.link(pick, 0, r2, "input")
    g.link(w2, 1, r2, "resize_type.width", "INT")
    g.link(h2, 1, r2, "resize_type.height", "INT")
    g.link(n8, 1, secs, "values.a", "INT")
    g.link(comps, 2, secs, "values.b", "FLOAT")
    g.link(comps, 2, fint, "a", "FLOAT")
    sets = [g.set_(n, src, slot, (c3 + (i % 2) * 200, y + 560 + (i // 2) * 50)) for i, (n, src, slot) in enumerate((
        ("F1", r1, 0), ("F2", r2, 0), ("W1", w1, 1), ("H1", h1, 1), ("LENGTH", n8, 1), ("SECONDS", secs, 0), ("FPS", comps, 2), ("FPS_INT", fint, 0),
        ("SRC_AUDIO", comps, 1), ("ORIGINALS", comps, 0), ("N_FRAMES", allc, 2), ("BBOXES", bc, 2), ("FACE_MASKS", fm, 0), ("FIRST_FRAME", first, 0)))]
    return [comps, first, lm, fm, mult, bc, pick, fsize, w1, h1, w2, h2, r1, r2, allc, n8, secs, fint, *sets]


def ls_voice_body(g, x, y, gets):
    trim = g.node("TrimAudioDuration", (x, y), (380, 120), [("start_index", 0.0), ("duration", 5.0)], what="the recording, trimmed to the clip")
    asrc = g.node("ComfySwitchNode", (x, y + 160), (380, 100), [("switch", False)], what="RECORDED? recording : the clip's own sound")
    g.link(gets["RECORDING"], 0, trim, "audio")
    g.link(gets["SECONDS"], 0, trim, "duration", "FLOAT")
    g.link(gets["SRC_AUDIO"], 0, asrc, "on_false")
    g.link(trim, 0, asrc, "on_true")
    g.link(gets["USE_REC"], 0, asrc, "switch", "BOOLEAN")
    return [trim, asrc, g.set_("VOICE", asrc, 0, (x, y + 300))]


def ls_pass1_body(g, x, y, gets):
    pos = g.node("CLIPTextEncode", (x, y), (380, 120), [("text", "")], what="the new line")
    neg = g.node("CLIPTextEncode", (x, y + 160), (380, 120), [("text", "pc game, console game, video game, cartoon, childish, ugly")], what="negative")
    cond = g.node("LTXVConditioning", (x, y + 320), (380, 100), [("frame_rate", 24.0)], what="+ the fps")
    empty = g.node("EmptyLTXVLatentVideo", (x, y + 460), (380, 150), [("width", 896), ("height", 576), ("length", 121), ("batch_size", 1)], what="empty video (pass 1 size)")
    guide1 = g.node("LTXAddVideoICLoRAGuide", (x, y + 650), (380, 340), [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                    ("use_tiled_encode", True), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)], what="the clip as the guide")
    x1 = x + 420
    aenc = g.node("LTXVAudioVAEEncode", (x1, y), (360, 70), [], what="encodes the voice")
    ref1 = g.node("LTXVSetAudioRefTokens", (x1, y + 110), (360, 100), [], what="the voice to clone")
    eaud = g.node("LTXVEmptyLatentAudio", (x1, y + 250), (360, 130), [("frames_number", 121), ("frame_rate", 24), ("batch_size", 1)], what="empty audio (new speech)")
    asw = g.node("ComfySwitchNode", (x1, y + 420), (360, 100), [("switch", False)], what="RECORDED? keep the recording : new speech")
    cat1 = g.node("LTXVConcatAVLatent", (x1, y + 560), (360, 70), [], what="video + audio latent")
    x2 = x1 + 400
    cfg1 = g.node("CFGGuider", (x2, y), (360, 130), [("cfg", 1.0)], what="CFG 1")
    noise1 = g.node("RandomNoise", (x2, y + 170), (360, 90), [("noise_seed", 43), ("control_after_generate", "fixed")], what="noise (SEED)")
    samp1 = g.node("KSamplerSelect", (x2, y + 300), (360, 60), [("sampler_name", "euler")], what="euler")
    sig1 = g.node("ManualSigmas", (x2, y + 400), (360, 100), [("sigmas", LTX_SIGMAS_1)], what="8 distilled steps")
    sca1 = g.node("SamplerCustomAdvanced", (x2, y + 540), (360, 140), [], what="pass 1: lips + speech")
    sep1 = g.node("LTXVSeparateAVLatent", (x2, y + 720), (360, 70), [], what="video / audio")
    crop1 = g.node("LTXVCropGuides", (x2, y + 830), (360, 100), [], what="removes the guide frames")
    g.link(gets["CLIP"], 0, pos, "clip")
    g.link(gets["FINAL_LINE"], 0, pos, "text", "STRING")
    g.link(gets["CLIP"], 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(gets["FPS"], 0, cond, "frame_rate", "FLOAT")
    g.link(gets["W1"], 0, empty, "width", "INT")
    g.link(gets["H1"], 0, empty, "height", "INT")
    g.link(gets["LENGTH"], 0, empty, "length", "INT")
    g.link(cond, 0, guide1, "positive")
    g.link(cond, 1, guide1, "negative")
    g.link(gets["VAE"], 0, guide1, "vae")
    g.link(empty, 0, guide1, "latent")
    g.link(gets["F1"], 0, guide1, "image")
    g.link(gets["VOICE"], 0, aenc, "audio")
    g.link(gets["AUDIO_VAE"], 0, aenc, "audio_vae")
    g.link(guide1, 0, ref1, "positive")
    g.link(guide1, 1, ref1, "negative")
    g.link(aenc, 0, ref1, "audio_latent")
    g.link(gets["AUDIO_VAE"], 0, eaud, "audio_vae")
    g.link(gets["LENGTH"], 0, eaud, "frames_number", "INT")
    g.link(gets["FPS_INT"], 0, eaud, "frame_rate", "INT")
    g.link(eaud, 0, asw, "on_false")
    g.link(ref1, 2, asw, "on_true")
    g.link(gets["USE_REC"], 0, asw, "switch", "BOOLEAN")
    g.link(guide1, 2, cat1, "video_latent")
    g.link(asw, 0, cat1, "audio_latent")
    g.link(gets["MODEL"], 0, cfg1, "model")
    g.link(ref1, 0, cfg1, "positive")
    g.link(ref1, 1, cfg1, "negative")
    g.link(gets["SEED"], 0, noise1, "noise_seed", "INT")
    g.link(noise1, 0, sca1, "noise")
    g.link(cfg1, 0, sca1, "guider")
    g.link(samp1, 0, sca1, "sampler")
    g.link(sig1, 0, sca1, "sigmas")
    g.link(cat1, 0, sca1, "latent_image")
    g.link(sca1, 0, sep1, "av_latent")
    g.link(guide1, 0, crop1, "positive")
    g.link(guide1, 1, crop1, "negative")
    g.link(sep1, 0, crop1, "latent")
    return [pos, neg, cond, empty, guide1, aenc, ref1, eaud, asw, cat1, cfg1, noise1, samp1, sig1, sca1, sep1, crop1,
            g.set_("P1_POS", crop1, 0, (x2, y + 970)), g.set_("P1_NEG", crop1, 1, (x2 + 200, y + 970)), g.set_("P1_VIDEO", crop1, 2, (x2, y + 1020)),
            g.set_("P1_AUDIO", sep1, 1, (x2 + 200, y + 1020))]


def ls_pass2_body(g, x, y, gets):
    ups = g.node("LTXVLatentUpsampler", (x, y), (380, 100), [], what="2× (in latent space)")
    ref2 = g.node("LTXVSetAudioRefTokens", (x, y + 140), (380, 100), [], what="pass 1's speech as the voice")
    guide2 = g.node("LTXAddVideoICLoRAGuide", (x, y + 280), (380, 340), [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                    ("use_tiled_encode", True), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)], what="the clip again, at pass 2 size")
    cat2 = g.node("LTXVConcatAVLatent", (x, y + 660), (380, 70), [], what="video + audio latent")
    x2 = x + 420
    cfg2 = g.node("CFGGuider", (x2, y), (360, 130), [("cfg", 1.0)], what="CFG 1")
    noise2 = g.node("RandomNoise", (x2, y + 170), (360, 90), [("noise_seed", 43), ("control_after_generate", "fixed")], what="noise (SEED)")
    samp2 = g.node("KSamplerSelect", (x2, y + 300), (360, 60), [("sampler_name", "euler")], what="euler")
    sig2 = g.node("ManualSigmas", (x2, y + 400), (360, 100), [("sigmas", LTX_SIGMAS_2)], what="3 refine steps")
    sca2 = g.node("SamplerCustomAdvanced", (x2, y + 540), (360, 140), [], what="pass 2: detail")
    sep2 = g.node("LTXVSeparateAVLatent", (x2, y + 720), (360, 70), [], what="video / audio")
    crop2 = g.node("LTXVCropGuides", (x2, y + 830), (360, 100), [], what="removes the guide frames")
    vdec = g.node("VAEDecodeTiled", (x2, y + 970), (360, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 8)], what="decodes the frames (tiled)")
    adec = g.node("LTXVAudioVAEDecode", (x2, y + 1160), (360, 70), [], what="decodes the speech")
    g.link(gets["P1_VIDEO"], 0, ups, "samples")
    g.link(gets["UPSCALER"], 0, ups, "upscale_model")
    g.link(gets["VAE"], 0, ups, "vae")
    g.link(gets["P1_POS"], 0, ref2, "positive")
    g.link(gets["P1_NEG"], 0, ref2, "negative")
    g.link(gets["P1_AUDIO"], 0, ref2, "audio_latent")
    g.link(ref2, 0, guide2, "positive")
    g.link(ref2, 1, guide2, "negative")
    g.link(gets["VAE"], 0, guide2, "vae")
    g.link(ups, 0, guide2, "latent")
    g.link(gets["F2"], 0, guide2, "image")
    g.link(guide2, 2, cat2, "video_latent")
    g.link(ref2, 2, cat2, "audio_latent")
    g.link(gets["MODEL"], 0, cfg2, "model")
    g.link(guide2, 0, cfg2, "positive")
    g.link(guide2, 1, cfg2, "negative")
    g.link(gets["SEED"], 0, noise2, "noise_seed", "INT")
    g.link(noise2, 0, sca2, "noise")
    g.link(cfg2, 0, sca2, "guider")
    g.link(samp2, 0, sca2, "sampler")
    g.link(sig2, 0, sca2, "sigmas")
    g.link(cat2, 0, sca2, "latent_image")
    g.link(sca2, 0, sep2, "av_latent")
    g.link(guide2, 0, crop2, "positive")
    g.link(guide2, 1, crop2, "negative")
    g.link(sep2, 0, crop2, "latent")
    g.link(crop2, 2, vdec, "samples")
    g.link(gets["VAE"], 0, vdec, "vae")
    g.link(sep2, 1, adec, "samples")
    g.link(gets["AUDIO_VAE"], 0, adec, "audio_vae")
    return [ups, ref2, guide2, cat2, cfg2, noise2, samp2, sig2, sca2, sep2, crop2, vdec, adec,
            g.set_("NEW_FRAMES", vdec, 0, (x2, y + 1270)), g.set_("NEW_SPEECH", adec, 0, (x2 + 200, y + 1270))]


def ls_paste_body(g, x, y, gets):
    cut = g.node("ImageFromBatch", (x, y), (380, 100), [("batch_index", 0), ("length", 121)], what="generated frames, cut to the clip's count")
    unc = g.node("BatchUncrop", (x, y + 140), (380, 270), [("border_blending", 0.25), ("crop_rescale", 1.0), ("border_top", True), ("border_bottom", True),
                                                          ("border_left", True), ("border_right", True)], what="pastes the face back (soft border)")
    fsw = g.node("ComfySwitchNode", (x, y + 450), (380, 100), [("switch", False)], what="CROP TO FACE? pasted back : as generated")
    snd = g.node("ComfySwitchNode", (x, y + 590), (380, 100), [("switch", False)], what="RECORDED? recording : new speech")
    vid_ = g.node("CreateVideo", (x, y + 730), (380, 100), [("fps", 24.0)], what="the result video")
    x1 = x + 420
    sb = g.node("ResizeImageMaskNode", (x1, y), (360, 130), [("resize_type", "scale height"), ("resize_type.height", 540), ("scale_method", "area")], what="before, 540 high")
    sa = g.node("ResizeImageMaskNode", (x1, y + 170), (360, 130), [("resize_type", "scale height"), ("resize_type.height", 540), ("scale_method", "area")], what="after, 540 high")
    cmpf = g.node("ImageStitch", (x1, y + 340), (360, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                  what="before | after")
    cmpv = g.node("CreateVideo", (x1, y + 550), (360, 100), [("fps", 24.0)], what="comparison (new sound)")
    x2 = x1 + 400
    f_img = g.node("ImageFromBatch", (x2, y), (360, 100), [("batch_index", 0), ("length", 1)], what="frame 1")
    m_img = g.node("MaskToImage", (x2, y + 140), (360, 50), [], what="face masks → images")
    m_one = g.node("ImageFromBatch", (x2, y + 230), (360, 100), [("batch_index", 0), ("length", 1)], what="the mask of frame 1")
    m_msk = g.node("ImageToMask", (x2, y + 370), (360, 80), [("channel", "red")], what="→ mask")
    ov = g.node("ImageAndMaskPreview", (x2, y + 490), (360, 160), [("mask_opacity", 0.35), ("mask_color", "0, 255, 0"), ("pass_through", True)], what="the face in green")
    box = g.node("BboxVisualize", (x2, y + 690), (360, 100), [("line_width", 6), ("bbox_format", "xywh")], what="+ the crop box")
    first = g.node("ComfySwitchNode", (x2, y + 830), (360, 100), [("switch", False)], what="CROP TO FACE? box check : plain frame 1")
    g.link(gets["NEW_FRAMES"], 0, cut, "image")
    g.link(gets["N_FRAMES"], 0, cut, "length", "INT")
    g.link(gets["ORIGINALS"], 0, unc, "original_images")
    g.link(cut, 0, unc, "cropped_images")
    g.link(gets["BBOXES"], 0, unc, "bboxes")
    g.link(cut, 0, fsw, "on_false")
    g.link(unc, 0, fsw, "on_true")
    g.link(gets["CROP"], 0, fsw, "switch", "BOOLEAN")
    g.link(gets["NEW_SPEECH"], 0, snd, "on_false")
    g.link(gets["VOICE"], 0, snd, "on_true")
    g.link(gets["USE_REC"], 0, snd, "switch", "BOOLEAN")
    g.link(fsw, 0, vid_, "images")
    g.link(snd, 0, vid_, "audio")
    g.link(gets["FPS"], 0, vid_, "fps", "FLOAT")
    g.link(gets["ORIGINALS"], 0, sb, "input")
    g.link(fsw, 0, sa, "input")
    g.link(sb, 0, cmpf, "image1")
    g.link(sa, 0, cmpf, "image2")
    g.link(cmpf, 0, cmpv, "images")
    g.link(snd, 0, cmpv, "audio")
    g.link(gets["FPS"], 0, cmpv, "fps", "FLOAT")
    g.link(gets["ORIGINALS"], 0, f_img, "image")
    g.link(gets["FACE_MASKS"], 0, m_img, "mask")
    g.link(m_img, 0, m_one, "image")
    g.link(m_one, 0, m_msk, "image")
    g.link(f_img, 0, ov, "image")
    g.link(m_msk, 0, ov, "mask")
    g.link(ov, 0, box, "images")
    g.link(gets["BBOXES"], 0, box, "bboxes")
    g.link(f_img, 0, first, "on_false")
    g.link(box, 0, first, "on_true")
    g.link(gets["CROP"], 0, first, "switch", "BOOLEAN")
    return [cut, unc, fsw, snd, vid_, sb, sa, cmpf, cmpv, f_img, m_img, m_one, m_msk, ov, box, first,
            g.set_("RESULT", vid_, 0, (x, y + 870)), g.set_("COMPARE", cmpv, 0, (x1, y + 690)), g.set_("CROP_CHECK", first, 0, (x2, y + 970))]


def ls_result(g, x, y, num):
    gets = [g.get("RESULT", (x, 0)), g.get("COMPARE", (x, 660)), g.get("CROP_CHECK", (x, 1180))]
    sres = g.node("SaveVideo", (x + 270, 0), (900, 600), [("filename_prefix", "lipsync/dub"), ("format", "auto"), ("format.codec", "auto")], what="the result (saved)")
    scmp = g.node("SaveVideo", (x + 270, 660), (900, 460), [("filename_prefix", "lipsync/compare"), ("format", "auto"), ("format.codec", "auto")],
                  what="before | after (saved)")
    pchk = g.node("PreviewImage", (x + 270, 1180), (520, 420), [], what="the face crop box (frame 1; CROP TO FACE)")
    g.link(gets[0], 0, sres, "video")
    g.link(gets[1], 0, scmp, "video")
    g.link(gets[2], 0, pchk, "images")
    members = gets + [sres, scmp, pchk]
    g.group(f"{num} Result", members, G_RESULT)
    return members


def lipsync():
    rows = [("Actor clip", """**ACTOR CLIP**: one person talking, face visible and near-frontal, mouth not covered; one steady shot, 3–8 s; clean dialogue (the clip's sound is the voice to clone, so no music bed). The example is the **Dragon Hunter** saying *"The dragon is not dead. It is only sleeping."*

LTX needs 8n + 1 frames: it renders a few extra and they're cut off. The fps comes from the clip.""", 560,
             [("ACTOR_CLIP", "LoadVideo", 420, [("file", FACE_CLIP), ("upload", "image")], "one person talking", [("VIDEO", 0)])]),
            ("New line", """**NEW LINE**: the scene as it is, then **speaking in <language> saying: "<exact words>"**.

- Write the words **yourself**: it doesn't translate. Use the language's own script.
- About **as long as the original line**: longer and words get skipped, shorter and the speech drags.
- **Dub** example: *…speaking in French saying: "Réveillez les autres. Ce soir, on chasse le dragon."*
- In **recorded** mode, write the transcript of the recording here.

With the **PROMPT HELPER** on, type just the words (and the language): it looks at the first frame, writes the scene, and keeps your words exactly.""", 760,
             [("NEW_LINE", "PrimitiveStringMultiline", 240, [("value", LIPSYNC_PROMPT)], "the scene + the words", [("LINE", 0)])]),
            helper_row("Type just the words in quotes (*in French: \"Réveillez les autres. Ce soir, on chasse le dragon.\"*) and it **looks at the first frame**, describes the actor and the place, and keeps your words letter for letter. Off by default: the example line is already written.", default="Off"),
            ("Recorded voice", """**USE RECORDED AUDIO**: off = the text is spoken in the cloned voice. On = **RECORDING** is the soundtrack exactly as recorded, and only the lips are redrawn to match it. Any audio file; used from 0 s for the length of the clip.

Leave it on *no_audio.wav* in text mode (the node needs a file). *lipsync_hunter_voice.wav* is a sample: the Hunter saying *"Light the fires, and do not sleep until the sun is up."*""", 560,
             [("USE_RECORDED_AUDIO", "PrimitiveBoolean", 70, [("value", False)], "off = text, on = your recording", [("USE_REC", 0)]),
              ("RECORDING", "LoadAudio", 160, [("audio", "no_audio.wav"), ("audioUI", None), ("upload", "")], "your recording", None)]),
            ("Face crop and quality", """**CROP TO FACE**: for wide shots: the model works on a box around the face (so the lips get the resolution) and the result is pasted back with a soft border. **FACE ZOOM**: the box as a multiple of the face (1.8 keeps the chin and some hair). **TRACKING SMOOTHING**: lower = a steadier box.

**SIZE**: megapixels of the first pass; the output is about 4× this. **0.34** if you run out of memory, **0.22** for previews. **SEED**: another delivery.""", 620,
             [("CROP_TO_FACE", "PrimitiveBoolean", 70, [("value", False)], "for wide shots", [("CROP", 0)]),
              ("FACE_ZOOM", "PrimitiveFloat", 90, [("value", 1.8)], "× the face", [("ZOOM", 0)]),
              ("TRACKING_SMOOTHING", "PrimitiveFloat", 90, [("value", 0.3)], "0–1", [("SMOOTH", 0)]),
              ("SIZE", "PrimitiveFloat", 90, [("value", 0.52)], "megapixels, pass 1", None),
              ("SEED", "PrimitiveInt", 90, [("value", 43), ("control_after_generate", "fixed")], "another take", None)])]
    return house_workflow(
        rows, shot_hood(lipsync_loaders, helper=helper_text("lipsync_helper"), finish=False),
        [body_step("Frames, face crop, sizes", """The clip (or, with CROP TO FACE, a tracked box around the face) is sized for two passes from SIZE and its shape; LTX renders the next 8n + 1 frame count up, and the extras are cut off at the end.""",
                   ("VIDEO", "CROP", "ZOOM", "SMOOTH", "SIZE", "DETECTOR"), ls_frames_body),
         lambda g, x, y, n: prompt_step(g, x, y, title=f"{n} Write the line", image="FIRST_FRAME", canvas=False, prompt="LINE", out="FINAL_LINE",
                                        what_for="the line"),
         body_step("Voice source", "The voice to clone: the clip's own sound, or (USE RECORDED AUDIO on) your recording, trimmed to the clip.",
                   ("USE_REC", "RECORDING", "SECONDS", "SRC_AUDIO"), ls_voice_body, w=650),
         body_step("Pass 1: lips and speech (8 steps)", """The original frames are the **IC-LoRA guide** (identity, motion, background); the voice is encoded as **reference tokens**. Lips and a brand-new speech track are generated together at low resolution. In recorded mode the speech track is your recording, **frozen**, so only the lips move to it.""",
                   ("FINAL_LINE", "CLIP", "MODEL", "VAE", "AUDIO_VAE", "F1", "W1", "H1", "LENGTH", "FPS", "FPS_INT", "VOICE", "USE_REC", "SEED"), ls_pass1_body),
         body_step("Pass 2: 2× and refine (3 steps)", "The video is upscaled 2× in latent space and refined, with pass 1's speech as the voice; then frames and speech are decoded.",
                   ("P1_POS", "P1_NEG", "P1_VIDEO", "P1_AUDIO", "UPSCALER", "VAE", "MODEL", "F2", "SEED", "AUDIO_VAE"), ls_pass2_body, w=650),
         body_step("Paste back, soundtrack, videos", """With CROP TO FACE, the generated box goes back into the original frames with a soft border (a faint edge? raise *border_blending*). The soundtrack is the new speech or your recording; the before | after is made at 540 px high to save memory.""",
                   ("NEW_FRAMES", "NEW_SPEECH", "VOICE", "USE_REC", "CROP", "ORIGINALS", "BBOXES", "FPS", "FACE_MASKS", "N_FRAMES"), ls_paste_body),
         ls_result],
        """# LipSync · make an actor say a new line

Takes a clip of someone talking and makes them say **something else**: new lip movement **and** new audio, with the voice **cloned from the clip**. Same person, same shot, new words: rephrase a line, fix a fluffed take, or **dub** into another language.

Two ways to give the new line:
- **Text** (default): write the words; the model speaks them in the actor's voice.
- **Recorded audio**: your recording is kept exactly as is; only the lips are redrawn to match it.

## Read it left to right
1. **CONTROL PANEL**: the actor clip, the new line, the helper, a recording (optional), face crop and quality.
2. **① Frames → ② Write the line → ③ Voice source → ④ Pass 1 → ⑤ Pass 2 → ⑥ Paste back → ⑦ Result** (`output/lipsync/`).

About 5 min for 5 s (RTX 3090). It's generative: the whole frame is re-rendered, so tiny details shift. Check the before | after.""",
        next_note="""## Next →

- **Mix the room sound back**: the result has only the new speech; lay the original background under it in your editor.
- **Upscale**: **7-finish/upscale-video**.
- **Face masks for compositing the mouth area only**: **8-face-body/face-track**.""",
        built="""## How this was built

Lightricks' example **LTX-2.3 IC-LoRA Dub-It (two stages, distilled)** from the ComfyUI-LTXVideo pack, in the house layout and on **LTX-2.5** (the int8 transformer, Gemma 4 and VAEs shared with **4-video**). The Dub-It LoRA is from LTX-2.3; Lightricks run their 2.3 IC-LoRAs on 2.5 in their own examples.

**The A/B** (same clip, same line, RTX 3090): LTX-2.3 fp8 and LTX-2.5 int8 both said the new line word for word (checked with speech-to-text) and looked the same; 2.5 was faster and ~40 GB smaller on disk.

New here: the **prompt helper** (sees the first frame, keeps your words exactly), the result saved pasted back in face-crop mode, and a before | after video.

**Try this**: a French dub of the same line; SEED for another delivery; CROP TO FACE on a wide shot.""",
        license_="LTX-2.x Community License (LTX-2.5, Dub-It IC-LoRA): free commercial use under $10M yearly revenue. Apache 2.0 (MediaPipe).")


# ============================================================================
# FACE CAPTURE (Q-Spider GNM)
# ============================================================================

def fc_loaders(g, x, y):
    m = g.node("GNMModelLoader", (x, y), (440, 250), defaults("GNMModelLoader", landmark_preset="vit_large"), what="loads Google's face models and the GNM head")
    return [m, g.set_("HEAD_MODEL", m, 0, (x + 470, y + 10))]


def fc_frames_body(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (380, 140), [], what="frames, sound, fps")
    free = g.node("VRAM_Debug", (x, y + 180), (380, 200), [("empty_cache", True), ("gc_collect", True), ("unload_all_models", True)],
                  what="frees the GPU for Google's models")
    plate = g.node("GNMPlateLoader", (x + 420, y), (400, 280), defaults("GNMPlateLoader", input_mode="image_wire", exr_colorspace="srgb_passthrough"),
                   what="the frames, numbered from 1001")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(comps, 0, free, "image_pass")
    g.link(free, 1, plate, "images")
    g.link(comps, 2, plate, "sequence_fps", "FLOAT")
    return [comps, free, plate, g.set_("AUDIO", comps, 1, (x, y + 420)), g.set_("FPS", comps, 2, (x + 200, y + 420)), g.set_("PLATE", plate, 0, (x + 420, y + 420))]


def fc_capture_body(g, x, y, gets):
    solve = g.node("GNMSolveSequence", (x, y), (400, 260), defaults("GNMSolveSequence", output_resolution=1024), what="fits the 3D head to every frame")
    fit = g.node("GNMAdjustFit", (x + 440, y), (440, 700), defaults("GNMAdjustFit"), what="how strong, and a look at the fit")
    check = g.node("CreateVideo", (x, y + 300), (400, 100), [("fps", 24.0)], what="check video")
    g.link(gets["HEAD_MODEL"], 0, solve, "gnm_bundle")
    g.link(gets["PLATE"], 0, solve, "gnm_plate")
    g.link(solve, 0, fit, "gnm_sequence")
    g.link(solve, 1, fit, "gnm_bundle")
    g.link(gets["EXPRESSION"], 0, fit, "expression_strength", "FLOAT")
    g.link(fit, 2, check, "images")
    g.link(gets["AUDIO"], 0, check, "audio")
    g.link(gets["FPS"], 0, check, "fps", "FLOAT")
    return [solve, fit, check, g.set_("HEAD", fit, 0, (x, y + 440)), g.set_("CHECK_VIDEO", check, 0, (x + 200, y + 440))]


def fc_files_body(g, x, y, gets):
    exr = g.node("PrimitiveString", (x, y), (360, 70), [("value", "exr")], what="EXR on: every pass as EXR")
    mp4 = g.node("PrimitiveString", (x, y + 110), (360, 70), [("value", "none_mp4_only")], what="EXR off: only the videos")
    # KJNodes' switch: its output fits any setting. ComfyUI drops a wire from its own switch to a dropdown
    kind = g.node("LazySwitchKJ", (x, y + 220), (360, 100), [("switch", False)], what="EXR? sequences : videos only")
    out = g.node("GNMExportShot", (x + 400, y), (420, 560), defaults("GNMExportShot", pass_sequence_format="none_mp4_only", export_obj_sequence=True),
                 what="writes the passes, the curves and the 3D head")
    g.link(exr, 0, kind, "on_true")
    g.link(mp4, 0, kind, "on_false")
    g.link(gets["EXR"], 0, kind, "switch", "BOOLEAN")
    g.link(gets["HEAD"], 0, out, "gnm_evaluated")
    g.link(gets["SHOT_NAME"], 0, out, "shot_name", "STRING")
    g.link(kind, 0, out, "pass_sequence_format", "COMBO")
    return [exr, mp4, kind, out] + [g.set_(n, out, i, (x, y + 360 + k * 50)) for k, (n, i) in enumerate((("WIRE_FILE", 2), ("NORMALS_FILE", 4), ("PARTS_FILE", 6), ("SUMMARY", 8)))]


def fc_result(g, x, y, num):
    gets = [g.get(n, (x, i * 50)) for i, n in enumerate(("CHECK_VIDEO", "WIRE_FILE", "NORMALS_FILE", "PARTS_FILE", "SUMMARY"))]
    sv = g.node("SaveVideo", (x + 270, 0), (840, 520), [("filename_prefix", "face-capture/check"), ("format", "auto"), ("format.codec", "auto")],
                what="CHECK: the 3D head over the clip (saved)")
    seen = [g.node("GNMVideoPreview", (x + 1150 + i % 2 * 660, i // 2 * 440), (620, 400), [], what=w)
            for i, w in enumerate(("the mesh over the clip", "normals, for relighting", "the parts of the face, for mattes"))]
    txt = g.node("GNMExportSummary", (x + 270, 560), (840, 300), [], what="where the files are")
    g.link(gets[0], 0, sv, "video")
    for a, n in zip(gets[1:4], seen):
        g.link(a, 0, n, "video_path")
    g.link(gets[4], 0, txt, "summary")
    members = gets + [sv, *seen, txt]
    g.group(f"{num} Result (output/gnm_studio/)", members, G_RESULT)
    return members


def face_capture():
    rows = [("Your video", """**VIDEO**: one face, sharp and large in the frame; 3–10 s. Big expressions are fine: an open mouth, a frown, a raised brow. The example is the **Dragon Hunter's** battle cry.""", 480,
             [("VIDEO", "LoadVideo", 420, [("file", "capture_hunter.mp4"), ("upload", "image")], "a clip with a face", None)]),
            ("The performance", """**EXPRESSION**: **1** = as the actor did it, **1.5** = stronger, **0** = a still face that only turns.

There is no smoothing to set: all frames are fitted together, so the head doesn't jitter.""", 360,
             [("EXPRESSION", "PrimitiveFloat", 90, [("value", 1.0)], "0 still … 1.5 strong", None)]),
            ("The files", """**SHOT NAME**: the folder in `output/gnm_studio/`. The same name again **overwrites** it.

**EXR**: every pass also as an EXR sequence, for Nuke. The UV and depth passes are only exact as EXR. They are **large**: 9 GB for 5 s at 1280 × 736.""", 360,
             [("SHOT_NAME", "PrimitiveString", 70, [("value", "sh010_face")], "the folder's name", None),
              ("EXR", "PrimitiveBoolean", 90, [("value", False)], "EXR sequences too?", None)])]
    return house_workflow(
        rows, models_hood(fc_loaders),
        [body_step("Frames", "The video becomes frames, numbered from **1001** like a VFX plate. Other models leave the graphics card first: Google's need the room.",
                   ("VIDEO",), fc_frames_body),
         body_step("Capture the face (GNM)", """Google's landmark model finds the face, a second model guesses the head, and a fitter then matches **one 3D head** (GNM) to all frames together, so it doesn't jump. **Adjust Fit** shows it on your clip: play it in the node. Its *temporal_smooth* and *fit_mode* do nothing with this fitter.""",
                   ("PLATE", "HEAD_MODEL", "EXPRESSION", "AUDIO", "FPS"), fc_capture_body),
         body_step("Passes, curves and the 3D head", """Draws the head as passes (mask, normals, parts, UV, depth) and writes **68 face curves** (OpenXR names, CSV and JSON) and the moving **3D head** (OBJ + PC2, with a script that loads it in Blender).""",
                   ("HEAD", "SHOT_NAME", "EXR"), fc_files_body),
         fc_result],
        """# Face capture · a clip becomes a moving 3D head

Fits Google's **GNM** head to an actor's face, frame by frame: no markers, no depth camera. You get:

- a **check video**: the head over your clip;
- **passes** for compositing: mask (the head and shoulders, without the hair), normals, parts of the face, UV, depth;
- **68 face curves** (jaw, lips, brows, lids) to drive a character;
- the **moving 3D head** for Blender, Maya or Houdini.

## Read it left to right
1. **CONTROL PANEL**: VIDEO, the performance, the files.
2. **① Frames → ② Capture → ③ Passes, curves and the 3D head → ④ Result** (`output/gnm_studio/`).

4 to 6 minutes for 5 s (RTX 3090). Run the same clip again and the fit is remembered, so it's quicker. The first run also downloads Google's models (~3.5 GB).""",
        next_note="""## Next →

- **Only masks, in seconds**: **8-face-body/face-track**.
- **The whole body**: **8-face-body/body-capture**.""",
        built="""## How this was built

The nodes are **Q-Spider GNM**, around Google's GNM head and fitter.""",
        license_="Apache 2.0 (Q-Spider GNM, Google GNM).")


def build():
    return [(WORKFLOWS / "8-face-body/face-track/Face track (MediaPipe).json", face_track()),
            (WORKFLOWS / "8-face-body/face-capture/Face capture (Q-Spider GNM).json", face_capture()),
            (WORKFLOWS / "8-face-body/replace/Replace or animate a character (SCAIL-2).json", replace_character()),
            (WORKFLOWS / "8-face-body/wounds/Wounds and bruises on video (Bernini-R).json", wounds()),
            (WORKFLOWS / "8-face-body/body-capture/Body and face capture (SAM 3D Body).json", body_capture()),
            (WORKFLOWS / "8-face-body/lipsync/LipSync (LTX Dub-It).json", lipsync())]
