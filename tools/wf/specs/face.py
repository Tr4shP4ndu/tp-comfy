"""8-face-body: face tracking (MediaPipe), character replacement / motion transfer (SCAIL-2), wounds and bruises on video (Bernini-R), body and face capture (SAM 3D Body)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
FACE_CLIP = "face_clip.mp4"
M3 = [{"name": f"values.{c}", "type": "FLOAT,INT,BOOLEAN", "label": c, **({"shape": 7} if c == "a" else {})} for c in "abc"]
M1 = M3[:1]


def face_track():
    g = Graph()
    g.note((-660, -60), (600, 1150), """# Face track · landmarks and masks on every frame

Finds the face in every frame of a video (MediaPipe, 478 landmarks) and turns it into what VFX needs:

- a **check video** with the face mesh drawn on, to see how well it tracks;
- a **face mask** (video + PNG sequence): the whole face, grown and softened;
- a **skin mask**: the face *without* eyes and mouth: where makeup, bruises or blood go;
- a **features mask**: just eyes and lips.

No AI generation, so it takes seconds. The masks feed **8-face-body/wounds** and any compositing app.

## How to use it
1. **① Video**: a clip with a face.
2. **② Tracking**: how many faces, close-up or far.
3. **③ Mask**: grow and soften the edge.
4. **Run**. Saved to `output/face/`.""", title="START HERE")
    n1 = g.note((0, 0), (400, 300), """**The clip.** Faces should be visible and not tiny: about 1/10 of the frame or more.

Profile views and hands over the face lose the track for those frames (see *missing frames* below).""", title="Your video")
    vid = g.node("LoadVideo", (CX, 0), (560, 420), [("file", FACE_CLIP), ("upload", "image")], title="VIDEO", style=USER)
    s_vid = g.set_("VIDEO", vid, 0, (CX, 450))
    g.group("① Video", [n1, vid, s_vid], G_STEP)

    HY = 1640
    gv = g.get("VIDEO", (0, HY))
    comps = g.node("GetVideoComponents", (0, HY + 50), (340, 140), [], title="Video → frames, sound, fps")
    det = g.node("LoadMediaPipeFaceLandmarker", (0, HY + 230), (340, 70), [("model_name", "mediapipe_face_fp32.safetensors")],
                 models=hf("Comfy-Org/mediapipe", "detection/mediapipe_face_fp32.safetensors", "detection"))
    g.link(gv, 0, comps, "video")
    hood_sets = [g.set_("FRAMES", comps, 0, (0, HY + 340)), g.set_("AUDIO", comps, 1, (240, HY + 340)),
                 g.set_("FPS", comps, 2, (0, HY + 390)), g.set_("DETECTOR", det, 0, (240, HY + 390))]
    g.group("Frames + detector", [gv, comps, det] + hood_sets, G_HOOD)

    y = 600
    n2 = g.note((0, y), (400, 460), """These are the face detector's own settings, so they sit here as controls:

- **detector_variant**: *short* for close-ups and medium shots (within ~2 m), *full* for people farther away, *both* to try each.
- **num_faces**: how many faces to follow. 0 = all.
- **missing_frame_fallback**: when a frame loses the face (blur, a hand), *interpolate* fills it from the frames around it; *previous* holds the last one; *empty* leaves it blank.""", title="Tracking")
    gv0, gm0 = g.get("FRAMES", (CX, y)), g.get("DETECTOR", (CX + 280, y))
    lm = g.node("MediaPipeFaceLandmarker", (CX, y + 60), (560, 200), [("detector_variant", "short"), ("num_faces", 1), ("min_confidence", 0.5),
                                                                     ("missing_frame_fallback", "interpolate")], title="FACE TRACKER", style=USER)
    g.link(gv0, 0, lm, "image")
    g.link(gm0, 0, lm, "face_detection_model")
    s_lm = g.set_("LANDMARKS", lm, 0, (CX, y + 300))
    g.group("② Tracking", [n2, gv0, gm0, lm, s_lm], G_STEP)

    y = 1180
    n3 = g.note((0, y), (400, 300), """**GROW**: pixels added around the face outline (forehead and jaw edges are tight by default).

**SOFTEN**: blur of the mask edge, in pixels, so a comp or an edit blends in.

Both apply to the face and skin masks.""", title="Mask")
    grow = g.node("PrimitiveInt", (CX, y), (560, 80), [("value", 8)], title="GROW (pixels)", style=USER)
    soft = g.node("PrimitiveFloat", (CX, y + 120), (560, 80), [("value", 4.0)], title="SOFTEN (pixels)", style=USER)
    sets = [g.set_("GROW", grow, 0, (CX, y + 230)), g.set_("SOFTEN", soft, 0, (CX + 280, y + 230))]
    g.group("③ Mask", [n3, grow, soft] + sets, G_STEP)


    x = 540
    gl, gf, ga, gfps, gg, gs = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("LANDMARKS", "FRAMES", "AUDIO", "FPS", "GROW", "SOFTEN")))
    mesh = g.node("MediaPipeFaceMeshVisualize", (x + 260, HY), (360, 200), [("connections", "all"), ("color", "#00ff00"), ("thickness", 1), ("point_size", 1)],
                  title="Draw the mesh on the frames")
    check = g.node("CreateVideo", (x + 260, HY + 240), (360, 100), [("fps", 24.0)], title="Check video")
    face = g.node("MediaPipeFaceMask", (x + 260, HY + 380), (360, 90), [("regions", "all")], title="Face (whole oval)")
    feat = g.node("MediaPipeFaceMask", (x + 260, HY + 510), (360, 250), [("regions", "custom"), ("regions.face_oval", False), ("regions.lips", True),
                                                                         ("regions.left_eye", True), ("regions.right_eye", True), ("regions.irises", False)],
                  title="Features (eyes + lips)")
    g.link(gl, 0, mesh, "face_landmarks")
    g.link(gf, 0, mesh, "image")
    g.link(mesh, 0, check, "images")
    g.link(ga, 0, check, "audio")
    g.link(gfps, 0, check, "fps", "FLOAT")
    g.link(gl, 0, face, "face_landmarks")
    g.link(gl, 0, feat, "face_landmarks")

    gface = g.node("GrowMaskWithBlur", (x + 660, HY), (360, 300), [("expand", 8), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False),
                                                                   ("blur_radius", 4.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)],
                   title="Face: grow + soften")
    gfeat = g.node("GrowMaskWithBlur", (x + 660, HY + 340), (360, 300), [("expand", 6), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False),
                                                                         ("blur_radius", 2.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)],
                   title="Features: a little margin")
    skin = g.node("MaskComposite", (x + 660, HY + 680), (360, 150), [("x", 0), ("y", 0), ("operation", "subtract")], title="Skin = face − features")
    g.link(face, 0, gface, "mask")
    g.link(gg, 0, gface, "expand", "INT")
    g.link(gs, 0, gface, "blur_radius", "FLOAT")
    g.link(feat, 0, gfeat, "mask")
    g.link(gface, 0, skin, "destination")
    g.link(gfeat, 0, skin, "source")

    fimg = g.node("MaskToImage", (x + 1060, HY), (300, 50), [], title="Face mask as image")
    fvid = g.node("CreateVideo", (x + 1060, HY + 90), (300, 100), [("fps", 24.0)], title="Face mask video")
    simg = g.node("MaskToImage", (x + 1060, HY + 230), (300, 50), [], title="Skin mask as image")
    eimg = g.node("MaskToImage", (x + 1060, HY + 320), (300, 50), [], title="Features as image")
    g.link(gface, 0, fimg, "mask")
    g.link(fimg, 0, fvid, "images")
    g.link(gfps, 0, fvid, "fps", "FLOAT")
    g.link(skin, 0, simg, "mask")
    g.link(gfeat, 0, eimg, "mask")
    outs = [g.set_("CHECK_VIDEO", check, 0, (x + 1060, HY + 420)), g.set_("FACE_VIDEO", fvid, 0, (x + 1060, HY + 470)),
            g.set_("FACE_IMAGES", fimg, 0, (x + 1060, HY + 520)), g.set_("SKIN_IMAGES", simg, 0, (x + 1060, HY + 570)),
            g.set_("FEATURE_IMAGES", eimg, 0, (x + 1060, HY + 620))]
    g.group("Mesh and masks", [gl, gf, ga, gfps, gg, gs, mesh, check, face, feat, gface, gfeat, skin, fimg, fvid, simg, eimg] + outs, G_HOOD)

    RX = 1100
    r1, r2 = g.get("CHECK_VIDEO", (RX, 0)), g.get("FACE_VIDEO", (RX, 560))
    r3, r4, r5 = (g.get(n, (RX, 1120 + i * 50)) for i, n in enumerate(("FACE_IMAGES", "SKIN_IMAGES", "FEATURE_IMAGES")))
    sv1 = g.node("SaveVideo", (RX + 260, 0), (800, 520), [("filename_prefix", "face/check"), ("format", "auto"), ("format.codec", "auto")], title="CHECK: mesh on the face (saved)")
    sv2 = g.node("SaveVideo", (RX + 260, 560), (800, 520), [("filename_prefix", "face/mask"), ("format", "auto"), ("format.codec", "auto")], title="FACE MASK video (saved)")
    si1 = g.node("SaveImage", (RX + 260, 1120), (260, 320), [("filename_prefix", "face/face_seq/face")], title="FACE sequence")
    si2 = g.node("SaveImage", (RX + 530, 1120), (260, 320), [("filename_prefix", "face/skin_seq/skin")], title="SKIN sequence")
    si3 = g.node("SaveImage", (RX + 800, 1120), (260, 320), [("filename_prefix", "face/features_seq/features")], title="FEATURES sequence")
    for a, b, inp in ((r1, sv1, "video"), (r2, sv2, "video"), (r3, si1, "images"), (r4, si2, "images"), (r5, si3, "images")):
        g.link(a, 0, b, inp)
    g.group("④ Results", [r1, r2, r3, r4, r5, sv1, sv2, si1, si2, si3], G_RESULT)

    g.note((-660, HY - 60), (600, 560), """## Under the hood

- **MediaPipe Face Landmarker** (core ComfyUI) finds faces with BlazeFace, then fits a 478-point mesh: outline, brows, eyes, irises, nose, lips. It runs per frame; *interpolate* fills the frames where it lost the face.
- **Visualize** draws the mesh for checking. **Face Mask** fills regions of the mesh: the whole oval, or a custom set (eyes + lips here).
- **Grow Mask With Blur** (KJNodes) grows and softens a whole batch of masks at once.
- **Mask Composite (subtract)**: face minus features = skin only.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (MediaPipe).",
        "built_note": """## How this was built

The face nodes are new core ComfyUI nodes (*Detect Face Landmarks*, *Visualize Face Landmarks*, *Draw Face Mask*), the same detector the **lipsync** workflow uses to crop to the face. No template uses them yet, so this one was built from the node descriptions: landmarks → mesh for checking, landmarks → masks for work.

**Masks are just numbers per pixel**, so they combine with maths: *subtract* features from face = skin. *Add* would merge them; *multiply* keeps only the overlap.

**Try this**: *Features* set to lips only (a lipstick mask); GROW 30 and SOFTEN 15 for a mask that covers hair and ears too; *full* detector on a wide shot.""",
        "next_note": """## Next →

- **Bruises, blood, makeup on this face**: **8-face-body/wounds** (prompted edit), or comp in Nuke with the skin sequence.
- **Replace the whole person**: **8-face-body/replace**.
- **A matte of the whole body**: **6-mattes**.

Results: `output/face/`.""",
    }, hood_y=HY, right_x=RX + 1140)
    return g


REPLACE_PROMPT = ("A young East Asian woman with a short black bob, wearing a long bright yellow hooded raincoat, a green backpack and black rubber boots, "
                  "holds a clear umbrella at a rainy city crossing, laughs and turns to look at the camera. People walk past in the rain, wet street, soft overcast light.")


def replace_character():
    g = Graph()
    g.note((-660, -60), (600, 1300), """# Replace / animate a character · SCAIL-2

Give it a **video** (the motion) and a **picture of a character** (who you want to see).

- **REPLACE** on (default): the person in the video **becomes your character**. The background, the camera and the other people stay. This is character (or face) replacement.
- **REPLACE** off: **your character's picture comes to life** and moves the way the person in the video moves. This is motion transfer.

SCAIL-2 tracks the person in both (SAM 3.1), colours each body part so it knows what goes where, and redraws the shot with Wan 2.1 14B.

## How to use it
1. **① Motion**: the video with the performance.
2. **② Character**: a clear, full-body picture works best (a **5-sheets** character sheet frame is ideal).
3. **③ Mode and prompt**: REPLACE on/off, and describe the result.
4. **④ Quality**: size, FAST, seed.
5. **Run**: about 3.4 s of video (81 frames) per run.""", title="START HERE")
    n1 = g.note((0, 0), (400, 340), """**The performance.** One person, whole body or waist up, clearly visible. The first **81 frames** are used (3.4 s at 24 fps).

**WHO (video)**: the word SAM uses to find them: *person*, *woman*, *the man in the coat*.""", title="Motion")
    vid = g.node("LoadVideo", (CX, 0), (560, 420), [("file", FACE_CLIP), ("upload", "image")], title="MOTION VIDEO", style=USER)
    who_v = g.node("PrimitiveStringMultiline", (CX, 450), (560, 80), [("value", "woman")], title="WHO (video)", style=USER)
    sets1 = [g.set_("VIDEO", vid, 0, (CX, 570)), g.set_("WHO_VIDEO", who_v, 0, (CX + 280, 570))]
    g.group("① Motion", [n1, vid, who_v] + sets1, G_STEP)

    y = 720
    n2 = g.note((0, y), (400, 340), """**Who you want to see.** A full-body picture on a plain background is easiest: the character from **5-sheets** works well.

**WHO (picture)**: the word SAM uses to find them in this picture (usually *person*).""", title="Character")
    ref = g.node("LoadImage", (CX, y), (560, 420), [("image", "replace_character.jpg"), ("upload", "image")], title="CHARACTER", style=USER)
    who_r = g.node("PrimitiveStringMultiline", (CX, y + 450), (560, 80), [("value", "person")], title="WHO (picture)", style=USER)
    sets2 = [g.set_("CHARACTER", ref, 0, (CX, y + 570)), g.set_("WHO_PICTURE", who_r, 0, (CX + 280, y + 570))]
    g.group("② Character", [n2, ref, who_r] + sets2, G_STEP)

    y = 1440
    n3 = g.note((0, y), (400, 420), """**REPLACE**: on = swap the person in the video for your character (keeps the video's world). Off = animate the character's own picture with the video's motion.

**PROMPT**: describe the *result*: the character's look and what happens, plus the setting (the video's for REPLACE, the picture's for animate). The masks decide *where*; the prompt and picture decide *what it looks like*.""", title="Mode and prompt")
    mode = g.node("PrimitiveBoolean", (CX, y), (560, 70), [("value", True)], title="REPLACE (off: animate the picture)", style=USER)
    prompt = g.node("PrimitiveStringMultiline", (CX, y + 110), (560, 240), [("value", REPLACE_PROMPT)], title="PROMPT", style=USER)
    sets3 = [g.set_("REPLACE", mode, 0, (CX, y + 380)), g.set_("PROMPT", prompt, 0, (CX + 280, y + 380))]
    g.group("③ Mode and prompt", [n3, mode, prompt] + sets3, G_STEP)

    y = 2000
    n4 = g.note((0, y), (400, 380), """**HEIGHT**: output height in pixels; the width follows the video's shape. 512 is the model's home (fast, ~4 min); 720 is sharper and about twice as slow.

**FAST** (default on): Lightx2v distill LoRA, 6 steps. Off = 40 steps with real CFG: ~7× slower.

**SEED**: a different take.""", title="Quality")
    height = g.node("PrimitiveInt", (CX, y), (560, 80), [("value", 512)], title="HEIGHT", style=USER)
    fast = g.node("PrimitiveBoolean", (CX, y + 120), (560, 70), [("value", True)], title="FAST (6 steps)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 230), (560, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets4 = [g.set_("HEIGHT", height, 0, (CX, y + 360)), g.set_("FAST", fast, 0, (CX + 280, y + 360)), g.set_("SEED", seed, 0, (CX, y + 410))]
    g.group("④ Quality", [n4, height, fast, seed] + sets4, G_STEP)

    HY = 2560
    gv, gh = g.get("VIDEO", (0, HY)), g.get("HEIGHT", (0, HY + 50))
    comps = g.node("GetVideoComponents", (0, HY + 100), (340, 140), [], title="Video → frames")
    take = g.node("ImageFromBatch", (0, HY + 280), (340, 100), [("batch_index", 0), ("length", 81)], title="First 81 frames")
    size = g.node("GetImageSize", (0, HY + 420), (340, 100), [])
    wexp = g.node("ComfyMathExpression", (0, HY + 560), (340, 120), [("expression", "round(a / b * c / 32) * 32")], title="width (keeps the shape)", sockets=M3)
    hexp = g.node("ComfyMathExpression", (0, HY + 720), (340, 120), [("expression", "(a // 32) * 32")], title="height (multiple of 32)", sockets=M1)
    resize = g.node("ResizeImageMaskNode", (0, HY + 880), (340, 160), [("resize_type", "scale dimensions"), ("resize_type.width", 768), ("resize_type.height", 512),
                                                                      ("resize_type.crop", "center"), ("scale_method", "area")], title="Frames at the work size")
    g.link(gv, 0, comps, "video")
    g.link(comps, 0, take, "image")
    g.link(take, 0, size, "image")
    g.link(size, 0, wexp, "values.a", "INT")
    g.link(size, 1, wexp, "values.b", "INT")
    g.link(gh, 0, wexp, "values.c", "INT")
    g.link(gh, 0, hexp, "values.a", "INT")
    g.link(take, 0, resize, "input")
    g.link(wexp, 1, resize, "resize_type.width", "INT")
    g.link(hexp, 1, resize, "resize_type.height", "INT")
    hs = [g.set_("FRAMES", resize, 0, (0, HY + 1080)), g.set_("AUDIO", comps, 1, (240, HY + 1080)), g.set_("FPS", comps, 2, (0, HY + 1130))]
    g.group("Frames", [gv, gh, comps, take, size, wexp, hexp, resize] + hs, G_HOOD)

    x = 520
    gf, gc, gwv, gwp, grp = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "CHARACTER", "WHO_VIDEO", "WHO_PICTURE", "REPLACE")))
    sam = g.node("CheckpointLoaderSimple", (x + 260, HY), (360, 100), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    tv = g.node("CLIPTextEncode", (x + 260, HY + 140), (360, 90), [("text", "")], title="word (video)")
    tp = g.node("CLIPTextEncode", (x + 260, HY + 270), (360, 90), [("text", "")], title="word (picture)")
    trv = g.node("SAM3_VideoTrack", (x + 260, HY + 400), (360, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)], title="Track the performer")
    trp = g.node("SAM3_VideoTrack", (x + 260, HY + 640), (360, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)], title="Find the character")
    colors = g.node("SCAIL2ColoredMask", (x + 260, HY + 880), (360, 160), [("object_indices", ""), ("sort_by", "left_to_right"), ("replacement_mode", True)],
                    title="Coloured identity masks")
    g.link(sam, 1, tv, "clip")
    g.link(gwv, 0, tv, "text", "STRING")
    g.link(sam, 1, tp, "clip")
    g.link(gwp, 0, tp, "text", "STRING")
    g.link(gf, 0, trv, "images")
    g.link(sam, 0, trv, "model")
    g.link(tv, 0, trv, "conditioning")
    g.link(gc, 0, trp, "images")
    g.link(sam, 0, trp, "model")
    g.link(tp, 0, trp, "conditioning")
    g.link(trv, 0, colors, "driving_track_data")
    g.link(trp, 0, colors, "ref_track_data")
    g.link(grp, 0, colors, "replacement_mode", "BOOLEAN")
    ms = [g.set_("POSE_MASK", colors, 0, (x + 260, HY + 1080)), g.set_("REF_MASK", colors, 1, (x + 520, HY + 1080))]
    g.group("Track · SAM 3.1 in both", [gf, gc, gwv, gwp, grp, sam, tv, tp, trv, trp, colors] + ms, G_HOOD)

    x = 1320
    gets = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "CHARACTER", "POSE_MASK", "REF_MASK", "PROMPT", "REPLACE", "FAST", "SEED"))}
    unet = g.node("UNETLoader", (x + 260, HY), (380, 90), [("unet_name", "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  title="SCAIL-2 (Wan 2.1 14B, int8)", models=hf("Comfy-Org/SCAIL-2", "diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors", "diffusion_models"))
    dpo = g.node("LoraLoaderModelOnly", (x + 260, HY + 130), (380, 90), [("lora_name", "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors"), ("strength_model", 1.0)],
                 title="DPO LoRA (quality)", models=hf("Comfy-Org/SCAIL-2", "loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors", "loras"))
    lx = g.node("LoraLoaderModelOnly", (x + 260, HY + 260), (380, 90), [("lora_name", "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"), ("strength_model", 0.8)],
                title="Lightx2v LoRA (speed)", models=hf("Kijai/WanVideo_comfy", "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "loras"))
    msw = g.node("ComfySwitchNode", (x + 260, HY + 390), (380, 100), [("switch", True)], title="FAST? +speed LoRA : quality only")
    shift = g.node("ModelSamplingSD3", (x + 260, HY + 530), (380, 70), [("shift", 5.0)])
    clip = g.node("CLIPLoader", (x + 260, HY + 640), (380, 110), [("clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), ("type", "wan"), ("device", "default")],
                  models=hf("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"))
    pos = g.node("CLIPTextEncode", (x + 260, HY + 790), (380, 90), [("text", "")], title="Prompt")
    neg = g.node("CLIPTextEncode", (x + 260, HY + 920), (380, 90), [("text", "")], title="Negative (empty)")
    cv = g.node("CLIPVisionLoader", (x + 260, HY + 1050), (380, 60), [("clip_name", "clip_vision_h.safetensors")],
                models=hf("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/clip_vision/clip_vision_h.safetensors", "clip_vision"))
    cve = g.node("CLIPVisionEncode", (x + 260, HY + 1150), (380, 80), [("crop", "none")], title="Character, as CLIP vision")
    vae = g.node("VAELoader", (x + 260, HY + 1270), (380, 60), [("vae_name", "Wan2_1_VAE_bf16.safetensors")],
                 models=hf("Kijai/WanVideo_comfy", "Wan2_1_VAE_bf16.safetensors", "vae"))
    g.link(unet, 0, dpo, "model")
    g.link(dpo, 0, lx, "model")
    g.link(dpo, 0, msw, "on_false")
    g.link(lx, 0, msw, "on_true")
    g.link(gets["FAST"], 0, msw, "switch", "BOOLEAN")
    g.link(msw, 0, shift, "model")
    g.link(clip, 0, pos, "clip")
    g.link(gets["PROMPT"], 0, pos, "text", "STRING")
    g.link(clip, 0, neg, "clip")
    g.link(cv, 0, cve, "clip_vision")
    g.link(gets["CHARACTER"], 0, cve, "image")

    x2 = x + 680
    size2 = g.node("GetImageSize", (x2, HY), (340, 100), [])
    scail = g.node("WanSCAILToVideo", (x2, HY + 140), (340, 470), [("width", 768), ("height", 512), ("length", 81), ("batch_size", 1), ("pose_strength", 1.0),
                                                                  ("pose_start", 0.0), ("pose_end", 1.0), ("video_frame_offset", 0), ("previous_frame_count", 5),
                                                                  ("replacement_mode", True)], title="SCAIL-2 conditioning")
    steps_q = g.node("PrimitiveInt", (x2, HY + 650), (160, 80), [("value", 40)], title="steps (quality)")
    steps_f = g.node("PrimitiveInt", (x2 + 180, HY + 650), (160, 80), [("value", 6)], title="steps (fast)")
    cfg_q = g.node("PrimitiveFloat", (x2, HY + 770), (160, 80), [("value", 5.0)], title="cfg (quality)")
    cfg_f = g.node("PrimitiveFloat", (x2 + 180, HY + 770), (160, 80), [("value", 1.0)], title="cfg (fast)")
    ssw = g.node("ComfySwitchNode", (x2, HY + 890), (340, 100), [("switch", True)], title="FAST? 6 : 40 steps")
    csw = g.node("ComfySwitchNode", (x2, HY + 1030), (340, 100), [("switch", True)], title="FAST? cfg 1 : 5")
    g.link(gets["FRAMES"], 0, size2, "image")
    g.link(pos, 0, scail, "positive")
    g.link(neg, 0, scail, "negative")
    g.link(vae, 0, scail, "vae")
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

    x3 = x2 + 380
    sched = g.node("BasicScheduler", (x3, HY), (340, 130), [("scheduler", "simple"), ("steps", 6), ("denoise", 1.0)])
    sel = g.node("KSamplerSelect", (x3, HY + 170), (340, 60), [("sampler_name", "euler")])
    samp = g.node("SamplerCustom", (x3, HY + 270), (340, 260), [("add_noise", True), ("noise_seed", 7), ("control_after_generate", "fixed"), ("cfg", 1.0)])
    dec = g.node("VAEDecode", (x3, HY + 570), (340, 50), [])
    out = g.node("CreateVideo", (x3, HY + 660), (340, 100), [("fps", 24.0)], title="Result video")
    gfps2 = g.get("FPS", (x3, HY + 800))
    stitch = g.node("ImageStitch", (x3, HY + 850), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                    title="Before | after")
    cmp = g.node("CreateVideo", (x3, HY + 1050), (340, 100), [("fps", 24.0)], title="Compare video")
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
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, out, "images")
    g.link(gfps2, 0, out, "fps", "FLOAT")
    g.link(gets["FRAMES"], 0, stitch, "image1")
    g.link(dec, 0, stitch, "image2")
    g.link(stitch, 0, cmp, "images")
    g.link(gfps2, 0, cmp, "fps", "FLOAT")
    rs = [g.set_("RESULT", out, 0, (x3, HY + 1190)), g.set_("COMPARE", cmp, 0, (x3, HY + 1240))]
    g.group("Model · SCAIL-2 (Wan 2.1 14B)", list(gets.values()) + [unet, dpo, lx, msw, shift, clip, pos, neg, cv, cve, vae, size2, scail, steps_q, steps_f, cfg_q, cfg_f,
                                                                   ssw, csw, sched, sel, samp, dec, out, gfps2, stitch, cmp] + rs, G_HOOD)

    RX = 1100
    r1, r2 = g.get("RESULT", (RX, 0)), g.get("COMPARE", (RX, 700))
    sv1 = g.node("SaveVideo", (RX + 260, 0), (900, 640), [("filename_prefix", "face/replaced"), ("format", "auto"), ("format.codec", "auto")], title="RESULT (saved)")
    sv2 = g.node("SaveVideo", (RX + 260, 700), (900, 400), [("filename_prefix", "face/replaced_compare"), ("format", "auto"), ("format.codec", "auto")],
                 title="BEFORE | AFTER (saved)")
    g.link(r1, 0, sv1, "video")
    g.link(r2, 0, sv2, "video")
    g.group("⑤ Result", [r1, r2, sv1, sv2], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Frames**: the first 81 frames, resized to HEIGHT with the video's shape (multiples of 32).
- **Track**: SAM 3.1 finds the performer in every frame and the character in the picture. **SCAIL-2 Coloured Mask** paints each identity's body parts in matching colours: that's how the model knows which part of the character goes where. In REPLACE the video's background is white (keep it); in animate it's black (use the picture's world).
- **Model**: Wan 2.1 14B fine-tuned as SCAIL-2, with a DPO LoRA (quality) and, when FAST, the Lightx2v LoRA (6 steps, no CFG). It's conditioned on the prompt, the frames (pose), the masks and the character (pixels + CLIP vision).
- One sampling pass → decode → video, and a before | after video side by side.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (SCAIL-2, Wan 2.1), SAM License (SAM 3.1).",
        "built_note": """## How this was built

ComfyUI's template **SCAIL-2 Character Replacement (int8)**, unpacked from its two subgraphs: this is the *Base* one (segment 1). The template's *Extend* subgraph continues a clip in 76-frame steps from the last 5 frames (`previous_frames`, `video_frame_offset`): for longer shots, open the template and chain extends.

Changed: the size follows the video's shape, REPLACE drives both the mask colours and the model, FAST switches LoRA + steps + cfg together, and there's a before | after video.

**Try this**: REPLACE off with the same prompt rewritten for the picture's setting (a grey studio); WHO *umbrella* to see what happens when the word finds the wrong thing; HEIGHT 720.""",
        "next_note": """## Next →

- **Matte the new character**: **6-mattes**.
- **Upscale the result**: **7-finish/upscale-video**.
- **Change details** (a bruise, blood): **8-face-body/wounds**.

Results: `output/face/`.""",
    }, hood_y=HY, right_x=RX + 1240)
    return g


WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
                "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
TASKS = [("Edit", "You are a helpful assistant specialized in video editing."),
         ("Edit from the first frame", "You are a helpful assistant specialized in video editing on content propagation."),
         ("Change the action", "You are a helpful assistant for editing. You may need to adjust the subject's action or position."),
         ("Change the style", "You are a helpful assistant for editing. You might need to adjust the video's style, lighting, colors, textures, "
                              "and the subject's pose or action.")]
WOUND_PROMPT = ("Give the woman a realistic swollen dark purple and blue bruise on her left cheekbone, like she was punched, and a small bleeding cut "
                "through her right eyebrow with a little dried blood. Realistic skin, natural injury makeup. Keep her face, expression, hair, clothes, umbrella, "
                "motion, the background and the lighting exactly the same.")


def wounds():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# Wounds, bruises, blood · a prompted edit on video

Describe a change and Bernini-R makes it **through the whole clip**, following the face as it moves: bruises, cuts, blood, dirt, sweat, makeup, scars.

**ONLY CHANGE THE FACE** (default on) pastes the edit back **inside a tracked face mask** (MediaPipe, like **face-track**), so nothing else in the shot can drift: the background, hair and clothes stay the original pixels.

## How to use it
1. **① Video**: a clip with a face. The first 81 frames (3.4 s) are used.
2. **② The edit**: say what to add *and* what to keep.
3. **③ Limit and quality**: face-only on/off, size, FAST, seed.
4. **Run**: about 3–4 minutes. Saved to `output/face/`.

For a **still image**, use **2-edit/edit** with a painted mask: same idea, seconds instead of minutes.""", title="START HERE")
    n1 = g.note((0, 0), (400, 300), """**The clip.** Faces that stay fairly visible edit best. A result from **4-video** or **8-face-body/replace** works too.""", title="Your video")
    vid = g.node("LoadVideo", (CX, 0), (560, 420), [("file", FACE_CLIP), ("upload", "image")], title="VIDEO", style=USER)
    s_vid = g.set_("VIDEO", vid, 0, (CX, 450))
    g.group("① Video", [n1, vid, s_vid], G_STEP)

    y = 600
    n2 = g.note((0, y), (400, 560), """**EDIT**: what to add, *where* (left cheek, above the right eyebrow: the person's left/right) and **what must stay the same**. Bernini follows the instruction literally, so say "keep … the same".

**TASK** tells the model which kind of edit it is:
- **Edit**: add, remove or change something.
- **Edit from the first frame** (default): the change is decided on frame 1 and carried through: the steadiest for marks on skin.
- **Change the action** / **Change the style**: moves or restyles the subject (not for wounds).

The tasks are the lines of **TASKS** on the right: add your own line and option to experiment.""", title="The edit")
    task = g.node("CustomCombo", (CX, y), (560, 150), [("choice", TASKS[1][0]), ("index", 1)] + [(f"option{i + 1}", n) for i, (n, _) in enumerate(TASKS)]
                  + [(f"option{len(TASKS) + 1}", "")], title="TASK", style=USER)
    edit = g.node("PrimitiveStringMultiline", (CX, y + 190), (560, 240), [("value", WOUND_PROMPT)], title="EDIT", style=USER)
    lib = g.node("PrimitiveStringMultiline", (CX + 600, y), (420, 430), [("value", "\n".join(f"{n}:: {s}" for n, s in TASKS))], title="TASKS (name:: system prompt)")
    sets2 = [g.set_("TASK", task, 0, (CX, y + 460)), g.set_("EDIT", edit, 0, (CX + 280, y + 460)), g.set_("TASKS", lib, 0, (CX + 600, y + 460))]
    g.group("② The edit", [n2, task, edit, lib] + sets2, G_STEP)

    y = 1320
    n3 = g.note((0, y), (400, 420), """**ONLY CHANGE THE FACE**: on = the edit is kept only inside the tracked face (grown by FACE MARGIN pixels, soft edge). Off = the whole frame is Bernini's output (for edits on clothes, hands, the scene).

**HEIGHT**: 480 (fast) to 720; the width follows the video.

**FAST** (default on): Lightx2v LoRA, 6 steps, no CFG, ~6 min on a 3090. Off = 40 steps with CFG 5: tested at 73 min for this clip with no visible gain, so leave it on.""", title="Limit and quality")
    only = g.node("PrimitiveBoolean", (CX, y), (560, 70), [("value", True)], title="ONLY CHANGE THE FACE", style=USER)
    margin = g.node("PrimitiveInt", (CX, y + 110), (560, 80), [("value", 24)], title="FACE MARGIN (pixels)", style=USER)
    height = g.node("PrimitiveInt", (CX, y + 230), (560, 80), [("value", 480)], title="HEIGHT", style=USER)
    fast = g.node("PrimitiveBoolean", (CX, y + 350), (560, 70), [("value", True)], title="FAST (6 steps)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 460), (560, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets3 = [g.set_("ONLY_FACE", only, 0, (CX, y + 590)), g.set_("MARGIN", margin, 0, (CX + 280, y + 590)), g.set_("HEIGHT", height, 0, (CX, y + 640)),
             g.set_("FAST", fast, 0, (CX + 280, y + 640)), g.set_("SEED", seed, 0, (CX, y + 690))]
    g.group("③ Limit and quality", [n3, only, margin, height, fast, seed] + sets3, G_STEP)

    HY = 2160
    gv, gh = g.get("VIDEO", (0, HY)), g.get("HEIGHT", (0, HY + 50))
    comps = g.node("GetVideoComponents", (0, HY + 100), (340, 140), [], title="Video → frames")
    take = g.node("ImageFromBatch", (0, HY + 280), (340, 100), [("batch_index", 0), ("length", 81)], title="First 81 frames")
    size = g.node("GetImageSize", (0, HY + 420), (340, 100), [])
    wexp = g.node("ComfyMathExpression", (0, HY + 560), (340, 120), [("expression", "round(a / b * c / 16) * 16")], title="width (keeps the shape)", sockets=M3)
    hexp = g.node("ComfyMathExpression", (0, HY + 720), (340, 120), [("expression", "(a // 16) * 16")], title="height (multiple of 16)", sockets=M1)
    resize = g.node("ResizeImageMaskNode", (0, HY + 880), (340, 160), [("resize_type", "scale dimensions"), ("resize_type.width", 720), ("resize_type.height", 480),
                                                                      ("resize_type.crop", "center"), ("scale_method", "area")], title="Frames at the work size")
    g.link(gv, 0, comps, "video")
    g.link(comps, 0, take, "image")
    g.link(take, 0, size, "image")
    g.link(size, 0, wexp, "values.a", "INT")
    g.link(size, 1, wexp, "values.b", "INT")
    g.link(gh, 0, wexp, "values.c", "INT")
    g.link(gh, 0, hexp, "values.a", "INT")
    g.link(take, 0, resize, "input")
    g.link(wexp, 1, resize, "resize_type.width", "INT")
    g.link(hexp, 1, resize, "resize_type.height", "INT")
    hs = [g.set_("FRAMES", resize, 0, (0, HY + 1080)), g.set_("AUDIO", comps, 1, (240, HY + 1080)), g.set_("FPS", comps, 2, (0, HY + 1130))]
    g.group("Frames", [gv, gh, comps, take, size, wexp, hexp, resize] + hs, G_HOOD)

    x = 520
    gt, ge, gl = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("TASK", "EDIT", "TASKS")))
    pat = g.node("StringReplace", (x + 260, HY), (360, 160), [("string", "^NAME:: (.*)$"), ("find", "NAME"), ("replace", "")], title="Pattern for the chosen task")
    pick = g.node("RegexExtract", (x + 260, HY + 200), (360, 250), [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", False),
                                                                     ("multiline", True), ("dotall", False), ("group_index", 1)], title="Its system prompt")
    full = g.node("StringConcatenate", (x + 260, HY + 490), (360, 160), [("string_a", ""), ("string_b", ""), ("delimiter", " ")], title="System prompt + your edit")
    g.link(gt, 0, pat, "replace", "STRING")
    g.link(gl, 0, pick, "string", "STRING")
    g.link(pat, 0, pick, "regex_pattern", "STRING")
    g.link(pick, 0, full, "string_a", "STRING")
    g.link(ge, 0, full, "string_b", "STRING")
    s_full = g.set_("FULL_PROMPT", full, 0, (x + 260, HY + 690))
    g.group("Prompt", [gt, ge, gl, pat, pick, full, s_full], G_HOOD)

    x = 1220
    gets = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "FULL_PROMPT", "FAST", "SEED"))}
    hi = g.node("UNETLoader", (x + 260, HY), (400, 90), [("unet_name", "wan2.2_bernini_r_high_noise_fp8_scaled.safetensors"), ("weight_dtype", "default")],
                title="Bernini-R high noise (layout)", models=hf("Comfy-Org/Bernini-R", "diffusion_models/wan2.2_bernini_r_high_noise_fp8_scaled.safetensors", "diffusion_models"))
    lo = g.node("UNETLoader", (x + 260, HY + 130), (400, 90), [("unet_name", "wan2.2_bernini_r_low_noise_fp8_scaled.safetensors"), ("weight_dtype", "default")],
                title="Bernini-R low noise (detail)", models=hf("Comfy-Org/Bernini-R", "diffusion_models/wan2.2_bernini_r_low_noise_fp8_scaled.safetensors", "diffusion_models"))
    LX = "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors"
    lhi = g.node("LoraLoaderModelOnly", (x + 260, HY + 260), (400, 90), [("lora_name", LX), ("strength_model", 3.0)], title="Lightx2v on high (3.0)",
                 models=hf("Kijai/WanVideo_comfy", f"Lightx2v/{LX}", "loras"))
    llo = g.node("LoraLoaderModelOnly", (x + 260, HY + 390), (400, 90), [("lora_name", LX), ("strength_model", 1.5)], title="Lightx2v on low (1.5)")
    shi = g.node("ComfySwitchNode", (x + 260, HY + 520), (400, 100), [("switch", True)], title="FAST? high + LoRA : high")
    slo = g.node("ComfySwitchNode", (x + 260, HY + 660), (400, 100), [("switch", True)], title="FAST? low + LoRA : low")
    clip = g.node("CLIPLoader", (x + 260, HY + 800), (400, 110), [("clip_name", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"), ("type", "wan"), ("device", "default")],
                  models=hf("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders"))
    pos = g.node("CLIPTextEncode", (x + 260, HY + 950), (400, 90), [("text", "")], title="Prompt")
    neg = g.node("CLIPTextEncode", (x + 260, HY + 1080), (400, 120), [("text", WAN_NEGATIVE)], title="Negative (Wan's standard list)")
    vae = g.node("VAELoader", (x + 260, HY + 1240), (400, 60), [("vae_name", "Wan2_1_VAE_bf16.safetensors")],
                 models=hf("Kijai/WanVideo_comfy", "Wan2_1_VAE_bf16.safetensors", "vae"))
    for a, b in ((hi, lhi), (lo, llo)):
        g.link(a, 0, b, "model")
    g.link(hi, 0, shi, "on_false")
    g.link(lhi, 0, shi, "on_true")
    g.link(lo, 0, slo, "on_false")
    g.link(llo, 0, slo, "on_true")
    g.link(gets["FAST"], 0, shi, "switch", "BOOLEAN")
    g.link(gets["FAST"], 0, slo, "switch", "BOOLEAN")
    g.link(clip, 0, pos, "clip")
    g.link(gets["FULL_PROMPT"], 0, pos, "text", "STRING")
    g.link(clip, 0, neg, "clip")

    x2 = x + 700
    size2 = g.node("GetImageSize", (x2, HY), (340, 100), [])
    BC = [("width", 720), ("height", 480), ("length", 81), ("batch_size", 1), ("ref_max_size", 848)]
    BS = [{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING"}, {"name": "vae", "type": "VAE"},
          {"name": "source_video", "type": "IMAGE", "shape": 7}, {"name": "reference_video", "type": "IMAGE", "shape": 7},
          {"name": "reference_images.reference_image_0", "type": "IMAGE", "shape": 7, "label": "reference_image_0"}]
    cond = g.node("BerniniConditioning", (x2, HY + 140), (340, 260), BC, title="Bernini conditioning (source video)", sockets=BS)
    st = {}
    for i, (k, v, ty) in enumerate((("steps (quality)", 40, "PrimitiveInt"), ("steps (fast)", 6, "PrimitiveInt"), ("split at (quality)", 20, "PrimitiveInt"),
                                    ("split at (fast)", 3, "PrimitiveInt"), ("cfg (quality)", 5.0, "PrimitiveFloat"), ("cfg (fast)", 1.0, "PrimitiveFloat"))):
        st[k] = g.node(ty, (x2 + (i % 2) * 180, HY + 440 + (i // 2) * 110), (160, 80), [("value", v)], title=k)
    sw = {}
    for j, (name, a, b) in enumerate((("FAST? 6 : 40 steps", "steps (quality)", "steps (fast)"), ("FAST? split 3 : 20", "split at (quality)", "split at (fast)"),
                                      ("FAST? cfg 1 : 5", "cfg (quality)", "cfg (fast)"))):
        sw[name] = g.node("ComfySwitchNode", (x2, HY + 790 + j * 140), (340, 100), [("switch", True)], title=name)
        g.link(st[a], 0, sw[name], "on_false")
        g.link(st[b], 0, sw[name], "on_true")
        g.link(gets["FAST"], 0, sw[name], "switch", "BOOLEAN")
    g.link(gets["FRAMES"], 0, size2, "image")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(vae, 0, cond, "vae")
    g.link(gets["FRAMES"], 0, cond, "source_video")
    g.link(size2, 0, cond, "width", "INT")
    g.link(size2, 1, cond, "height", "INT")
    g.link(size2, 2, cond, "length", "INT")

    x3 = x2 + 380
    sched = g.node("BasicScheduler", (x3, HY), (340, 130), [("scheduler", "simple"), ("steps", 6), ("denoise", 1.0)])
    split = g.node("SplitSigmas", (x3, HY + 170), (340, 80), [("step", 3)], title="High steps | low steps")
    sel = g.node("KSamplerSelect", (x3, HY + 290), (340, 60), [("sampler_name", "res_multistep")])
    s1 = g.node("SamplerCustom", (x3, HY + 390), (340, 260), [("add_noise", True), ("noise_seed", 7), ("control_after_generate", "fixed"), ("cfg", 1.0)],
                title="1 · high noise: the layout")
    s2 = g.node("SamplerCustom", (x3, HY + 690), (340, 260), [("add_noise", False), ("noise_seed", 0), ("control_after_generate", "fixed"), ("cfg", 1.0)],
                title="2 · low noise: the detail")
    dec = g.node("VAEDecode", (x3, HY + 990), (340, 50), [])
    g.link(lo, 0, sched, "model")
    g.link(sw["FAST? 6 : 40 steps"], 0, sched, "steps", "INT")
    g.link(sched, 0, split, "sigmas")
    g.link(sw["FAST? split 3 : 20"], 0, split, "step", "INT")
    for s, model, sig in ((s1, shi, 0), (s2, slo, 1)):
        g.link(model, 0, s, "model")
        g.link(cond, 0, s, "positive")
        g.link(cond, 1, s, "negative")
        g.link(sel, 0, s, "sampler")
        g.link(split, sig, s, "sigmas")
        g.link(sw["FAST? cfg 1 : 5"], 0, s, "cfg", "FLOAT")
    g.link(cond, 2, s1, "latent_image")
    g.link(gets["SEED"], 0, s1, "noise_seed", "INT")
    g.link(s1, 0, s2, "latent_image")
    g.link(s2, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    s_ed = g.set_("EDITED", dec, 0, (x3, HY + 1080))
    g.group("Model · Bernini-R (Wan 2.2, two experts)", list(gets.values()) + [hi, lo, lhi, llo, shi, slo, clip, pos, neg, vae, size2, cond] + list(st.values())
            + list(sw.values()) + [sched, split, sel, s1, s2, dec, s_ed], G_HOOD)

    x4 = x3 + 420
    gf, ged, go, gm, ga, gfps = (g.get(n, (x4, HY + i * 50)) for i, n in enumerate(("FRAMES", "EDITED", "ONLY_FACE", "MARGIN", "AUDIO", "FPS")))
    det = g.node("LoadMediaPipeFaceLandmarker", (x4 + 260, HY), (360, 70), [("model_name", "mediapipe_face_fp32.safetensors")],
                 models=hf("Comfy-Org/mediapipe", "detection/mediapipe_face_fp32.safetensors", "detection"))
    lm = g.node("MediaPipeFaceLandmarker", (x4 + 260, HY + 110), (360, 200), [("detector_variant", "short"), ("num_faces", 1), ("min_confidence", 0.5),
                                                                             ("missing_frame_fallback", "interpolate")], title="Track the face")
    fm = g.node("MediaPipeFaceMask", (x4 + 260, HY + 350), (360, 90), [("regions", "all")], title="Face mask")
    grow = g.node("GrowMaskWithBlur", (x4 + 260, HY + 480), (360, 300), [("expand", 24), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False),
                                                                         ("blur_radius", 8.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)],
                   title="Grow + soften")
    paste = g.node("ImageCompositeMasked", (x4 + 260, HY + 820), (360, 160), [("x", 0), ("y", 0), ("resize_source", False)], title="Edit inside the face only")
    osw = g.node("ComfySwitchNode", (x4 + 660, HY), (340, 100), [("switch", True)], title="ONLY FACE? pasted : whole frame")
    out = g.node("CreateVideo", (x4 + 660, HY + 140), (340, 100), [("fps", 24.0)], title="Result video")
    stitch = g.node("ImageStitch", (x4 + 660, HY + 280), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                    title="Before | after")
    cmp = g.node("CreateVideo", (x4 + 660, HY + 480), (340, 100), [("fps", 24.0)], title="Compare video")
    g.link(det, 0, lm, "face_detection_model")
    g.link(gf, 0, lm, "image")
    g.link(lm, 0, fm, "face_landmarks")
    g.link(fm, 0, grow, "mask")
    g.link(gm, 0, grow, "expand", "INT")
    g.link(gf, 0, paste, "destination")
    g.link(ged, 0, paste, "source")
    g.link(grow, 0, paste, "mask")
    g.link(ged, 0, osw, "on_false")
    g.link(paste, 0, osw, "on_true")
    g.link(go, 0, osw, "switch", "BOOLEAN")
    g.link(osw, 0, out, "images")
    g.link(gfps, 0, out, "fps", "FLOAT")
    g.link(gf, 0, stitch, "image1")
    g.link(osw, 0, stitch, "image2")
    g.link(stitch, 0, cmp, "images")
    g.link(gfps, 0, cmp, "fps", "FLOAT")
    rs = [g.set_("RESULT", out, 0, (x4 + 660, HY + 620)), g.set_("COMPARE", cmp, 0, (x4 + 660, HY + 670))]
    g.group("Keep it on the face", [gf, ged, go, gm, ga, gfps, det, lm, fm, grow, paste, osw, out, stitch, cmp] + rs, G_HOOD)

    RX = 1700
    r1, r2 = g.get("RESULT", (RX, 0)), g.get("COMPARE", (RX, 700))
    sv1 = g.node("SaveVideo", (RX + 260, 0), (900, 640), [("filename_prefix", "face/wounds"), ("format", "auto"), ("format.codec", "auto")], title="RESULT (saved)")
    sv2 = g.node("SaveVideo", (RX + 260, 700), (900, 400), [("filename_prefix", "face/wounds_compare"), ("format", "auto"), ("format.codec", "auto")],
                 title="BEFORE | AFTER (saved)")
    g.link(r1, 0, sv1, "video")
    g.link(r2, 0, sv2, "video")
    g.group("④ Result", [r1, r2, sv1, sv2], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Frames**: the first 81, at HEIGHT with the video's shape (multiples of 16).
- **Prompt**: the TASK's system prompt (picked from the TASKS list with a regex) + your EDIT. Bernini-R was trained with these task lines in front of the instruction.
- **Model**: Wan 2.2 has two experts: **high noise** decides the layout in the first steps, **low noise** paints the detail in the rest (SplitSigmas cuts the schedule between them). The source video enters as in-context frames through **Bernini Conditioning**.
- **Keep it on the face**: MediaPipe tracks the face in the original frames; the edited frames are pasted back only inside that mask.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (Bernini-R, Wan 2.2), Apache 2.0 (MediaPipe).",
        "built_note": """## How this was built

ComfyUI's template **Bernini-R Video Editing**, unpacked: the two-expert Wan 2.2 sampler, the turbo switches and the task-line picker (the template does it by line number; here by name, so you can add tasks). Reference images and reference video (outfit swaps, inserting a clip) are left out to keep it about edits; open the template for those.

Added: the face-only paste-back with the **face-track** nodes, so a local edit can't change the rest of the shot.

**Try this**: EDIT "add light stubble and a black eye"; ONLY CHANGE THE FACE off and compare the background; TASK *Edit from the first frame*.""",
        "next_note": """## Next →

- **Upscale it**: **7-finish/upscale-video**.
- **A still version**: **2-edit/edit** with a painted mask.
- **Masks for compositing the effect by hand**: **8-face-body/face-track** (skin mask).

Results: `output/face/`.""",
    }, hood_y=HY, right_x=RX + 1240)
    return g


def body_capture():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# Body and face capture · SAM 3D Body

Motion capture from an ordinary clip, no suit, no markers. For one person it gives:

- an animated **3D body (GLB)**: a skinned mesh with 127 bones and **72 face shapes** (smile, blink, jaw, brows) keyed on every frame. Open it in Blender, Maya, Houdini, Unreal;
- **BVH** mocap: the skeleton only, the standard file for retargeting onto any character;
- a **check video**: the mesh over the clip, to see how well it fits;
- a **face render**: the mesh with face regions coloured, to check the expressions.

## How to use it
1. **① Video**: a clip with the person visible (full body is best; half body works).
2. **② Who and how**: the word for who to follow, and how strong the face expressions are.
3. **Run**. ~80 s for 5 s at 24 fps (RTX 3090). Files in `output/body/`.""", title="START HERE")
    n1 = g.note((0, 0), (400, 320), """**The clip.** One person moving is the easy case. Keep it short (5-10 s); hands and face must be visible for fingers and expressions.

Use your own footage, or results from **4-video**.""", title="Your video")
    vid = g.node("LoadVideo", (CX, 0), (560, 420), [("file", FACE_CLIP), ("upload", "image")], title="VIDEO", style=USER)
    s_vid = g.set_("VIDEO", vid, 0, (CX, 450))
    g.group("① Video", [n1, vid, s_vid], G_STEP)

    y = 600
    n2 = g.note((0, y), (400, 520), """**WHO**: a word for the person to capture (*woman*, *man in a suit*, *child*). SAM 3.1 tracks them through the clip so other people don't get mixed in.

**EXPRESSION**: how strongly the face shapes follow the face. **1** = as measured; **1.5** for more readable acting on a stylised character; **0** = neutral face.

**SMOOTHING**: removes jitter from the body motion. **1** = default; **0** = raw; higher = calmer but softer motion.""", title="Who and how")
    who = g.node("PrimitiveString", (CX, y), (560, 70), [("value", "woman")], title="WHO", style=USER)
    expr = g.node("PrimitiveFloat", (CX, y + 110), (560, 80), [("value", 1.0)], title="EXPRESSION", style=USER)
    smooth = g.node("PrimitiveFloat", (CX, y + 230), (560, 80), [("value", 1.0)], title="SMOOTHING", style=USER)
    sets2 = [g.set_("WHO", who, 0, (CX, y + 350)), g.set_("EXPRESSION", expr, 0, (CX + 280, y + 350)), g.set_("SMOOTHING", smooth, 0, (CX, y + 400))]
    g.group("② Who and how", [n2, who, expr, smooth] + sets2, G_STEP)

    HY = 1340
    gv, gw = g.get("VIDEO", (0, HY)), g.get("WHO", (0, HY + 50))
    comps = g.node("GetVideoComponents", (260, HY), (340, 140), [], title="Video → frames, fps")
    ckpt = g.node("CheckpointLoaderSimple", (260, HY + 180), (340, 100), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                  models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    txt = g.node("CLIPTextEncode", (260, HY + 320), (340, 110), [("text", "")], title="The word (SAM's text model)")
    trk = g.node("SAM3_VideoTrack", (260, HY + 470), (340, 160), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)], title="Track the person")
    det = g.node("UNETLoader", (640, HY), (380, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")], title="Person detector (RT-DETR)",
                 models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
    box = g.node("RTDETR_detect", (640, HY + 130), (380, 130), [("threshold", 0.5), ("class_name", "person"), ("max_detections", 100)], title="Boxes around people")
    moge = g.node("LoadMoGeModel", (640, HY + 300), (380, 60), [("model_name", "moge_2_vitl_normal_fp16.safetensors")],
                  models=hf("Comfy-Org/MoGe", "geometry_estimation/moge_2_vitl_normal_fp16.safetensors", "geometry_estimation"))
    mg = g.node("MoGeInference", (640, HY + 400), (380, 230), [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True),
                                                             ("apply_mask", True), ("refine_steps", 3)], title="Scene geometry (MoGe 2)")
    fov = g.node("MoGeGeometryToFOV", (640, HY + 670), (380, 100), [("axis", "vertical"), ("unit", "degrees")], title="→ the lens's field of view")
    g.link(gv, 0, comps, "video")
    g.link(ckpt, 1, txt, "clip")
    g.link(gw, 0, txt, "text", "STRING")
    g.link(comps, 0, trk, "images")
    g.link(ckpt, 0, trk, "model")
    g.link(txt, 0, trk, "conditioning")
    g.link(det, 0, box, "model")
    g.link(comps, 0, box, "image")
    g.link(moge, 0, mg, "moge_model")
    g.link(comps, 0, mg, "image")
    g.link(mg, 0, fov, "moge_geometry")
    hsets = [g.set_("FRAMES", comps, 0, (260, HY + 670)), g.set_("FPS", comps, 2, (260, HY + 720)), g.set_("TRACK", trk, 0, (260, HY + 770)),
             g.set_("BOXES", box, 0, (640, HY + 810)), g.set_("FOV", fov, 0, (640, HY + 860))]
    g.group("Find the person and the lens", [gv, gw, comps, ckpt, txt, trk, det, box, moge, mg, fov] + hsets, G_HOOD)

    x = 1160
    gf, gt, gb, gfo, ge, gsm = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "TRACK", "BOXES", "FOV", "EXPRESSION", "SMOOTHING")))
    body = g.node("SAM3DBody_Loader", (x + 260, HY), (380, 60), [("model_file", "sam_3d_body_dinov3_int8_convrot.safetensors")], title="SAM 3D Body",
                  models=hf("Comfy-Org/sam-3d-body", "detection/sam_3d_body_dinov3_int8_convrot.safetensors", "detection"))
    pred = g.node("SAM3DBody_Predict", (x + 260, HY + 100), (380, 150), [("run_hand_refinement", True), ("fov", 0.0), ("batch_size", 64)], title="Body + hands, every frame")
    face = g.node("SAM3DBody_FaceExpression", (x + 260, HY + 290), (380, 250), [("strength", 1.0), ("mouth_strength", 1.0), ("eye_strength", 2.0), ("brow_strength", 2.0),
                                                                              ("input_threshold", 0.02), ("blendshape_smooth_window", 7)], title="+ face expressions (MediaPipe)")
    sm = g.node("SAM3DBody_Smooth", (x + 260, HY + 580), (380, 160), [("strength", 1.0), ("method", "gaussian"), ("window", 7), ("rotation_threshold_degrees", 15.0)],
                title="Smooth the motion")
    g.link(body, 0, pred, "sam3d_body_model")
    g.link(gf, 0, pred, "image")
    g.link(gfo, 0, pred, "fov", "FLOAT")
    g.link(gt, 0, pred, "track_data")
    g.link(gb, 0, pred, "bboxes")
    g.link(body, 0, face, "sam3d_body_model")
    g.link(pred, 0, face, "mhr_pose_data")
    g.link(gf, 0, face, "image")
    g.link(ge, 0, face, "strength", "FLOAT")
    g.link(face, 0, sm, "mhr_pose_data")
    g.link(gsm, 0, sm, "strength", "FLOAT")
    psets = [g.set_("POSE", sm, 0, (x + 260, HY + 780)), g.set_("BODY_MODEL", body, 0, (x + 260, HY + 830))]
    g.group("Capture · SAM 3D Body", [gf, gt, gb, gfo, ge, gsm, body, pred, face, sm] + psets, G_HOOD)

    x2 = 1900
    gp, gbm, gf2, gfps = (g.get(n, (x2, HY + i * 50)) for i, n in enumerate(("POSE", "BODY_MODEL", "FRAMES", "FPS")))
    over = g.node("SAM3DBody_Render", (x2 + 260, HY), (380, 230), [("width", 0), ("height", 0), ("render_style", "mesh"), ("render_style.shader", "default"),
                  ("render_style.opacity", 0.6), ("render_style.person_palette_falloff", 0.6), ("render_style.region", "full_body")], title="Mesh over the clip")
    ov_v = g.node("CreateVideo", (x2 + 260, HY + 270), (380, 100), [("fps", 24.0)], title="Check video")
    fr = g.node("SAM3DBody_Render", (x2 + 260, HY + 410), (380, 280), [("width", 0), ("height", 0), ("render_style", "mesh"), ("render_style.shader", "rainbow_face_semantic"),
                ("render_style.shader.rainbow_tilt_z", -35.0), ("render_style.shader.rainbow_tilt_x", 0.0), ("render_style.opacity", 1.0),
                ("render_style.person_palette_falloff", 0.6), ("render_style.region", "full_body")], title="Mesh alone, face regions coloured")
    fr_v = g.node("CreateVideo", (x2 + 260, HY + 730), (380, 100), [("fps", 24.0)], title="Face render video")
    glb = g.node("BuildPoseFile", (x2 + 680, HY), (380, 230), [("format", "glb"), ("format.mesh_style", "body_mesh"), ("format.mesh_style.bone_vis", "off"),
                 ("format.mesh_style.shader", "default"), ("format.bone_smooth_window", 0), ("fps", 24.0), ("camera_translation", "off"), ("track_index", -1)],
                 title="Animated body (GLB)")
    bvh = g.node("BuildPoseFile", (x2 + 680, HY + 270), (380, 170), [("format", "bvh"), ("format.units", "cm"), ("fps", 24.0), ("camera_translation", "off"),
                 ("track_index", -1)], title="Skeleton mocap (BVH)")
    g.link(gp, 0, over, "pose_data")
    g.link(gf2, 0, over, "background")
    g.link(over, 0, ov_v, "images")
    g.link(gfps, 0, ov_v, "fps", "FLOAT")
    g.link(gp, 0, fr, "pose_data")
    g.link(fr, 0, fr_v, "images")
    g.link(gfps, 0, fr_v, "fps", "FLOAT")
    for n in (glb, bvh):
        g.link(gp, 0, n, "pose_data")
        g.link(gbm, 0, n, "sam3d_body_model")
        g.link(gfps, 0, n, "fps", "FLOAT")
    osets = [g.set_("CHECK_VIDEO", ov_v, 0, (x2 + 680, HY + 480)), g.set_("FACE_VIDEO", fr_v, 0, (x2 + 680, HY + 530)),
             g.set_("GLB", glb, 0, (x2 + 680, HY + 580)), g.set_("BVH", bvh, 0, (x2 + 680, HY + 630))]
    g.group("Renders and files", [gp, gbm, gf2, gfps, over, ov_v, fr, fr_v, glb, bvh] + osets, G_HOOD)

    RX = 1100
    r1, r2 = g.get("CHECK_VIDEO", (RX, 0)), g.get("FACE_VIDEO", (RX, 560))
    r3, r4 = g.get("GLB", (RX + 1120, 0)), g.get("BVH", (RX + 1120, 560))
    sv1 = g.node("SaveVideo", (RX + 260, 0), (800, 520), [("filename_prefix", "body/check"), ("format", "auto"), ("format.codec", "auto")], title="CHECK: mesh over the clip (saved)")
    sv2 = g.node("SaveVideo", (RX + 260, 560), (800, 520), [("filename_prefix", "body/face_render"), ("format", "auto"), ("format.codec", "auto")],
                 title="FACE: expressions on the mesh (saved)")
    s3d = g.node("Save3DAdvanced", (RX + 1380, 0), (640, 520), [("filename_prefix", "body/body"), ("viewport_state", ""), ("width", 1024), ("height", 1024)],
                 title="3D BODY (GLB, saved; drag to orbit)")
    sbv = g.node("Save3DAdvanced", (RX + 1380, 560), (640, 300), [("filename_prefix", "body/mocap"), ("viewport_state", ""), ("width", 1024), ("height", 1024)],
                 title="MOCAP (BVH, saved)")
    g.link(r1, 0, sv1, "video")
    g.link(r2, 0, sv2, "video")
    g.link(r3, 0, s3d, "model_3d")
    g.link(r4, 0, sbv, "model_3d")
    g.group("③ Results", [r1, r2, r3, r4, sv1, sv2, s3d, sbv], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Find the person**: SAM 3.1 tracks WHO through the clip; RT-DETR draws boxes around people; MoGe 2 measures the scene to get the lens's **field of view**, so the 3D body sits at the right scale and perspective.
- **SAM 3D Body** (Meta) fits a full parametric body (MHR: 127 bones, hands included) to every frame.
- **Face expression**: SAM 3D Body doesn't read faces, so MediaPipe's face landmarks are turned into the 72 face shapes.
- **Smooth**: a Gaussian filter over time, so the motion doesn't jitter.
- **Build Pose File** writes the result as an animated GLB (mesh + bones + face shapes) or a BVH (bones only).""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "SAM License (SAM 3D Body, SAM 3.1), MIT (MoGe), Apache 2.0 (MediaPipe, RT-DETR).",
        "built_note": """## How this was built

ComfyUI's template **SAM 3D Body** in the house layout. Changed: the int8 body model (2 GB instead of 2.8), **one** tracked person by word, two exports instead of SCAIL sticks: the **body mesh GLB with face shapes** (for 3D apps) and **BVH** (for retargeting), and the check renders.

**Save 3D (Advanced)** also shows the GLB in a 3D viewer right in the node: drag to orbit, scroll to zoom.

**Try this**: EXPRESSION 1.5; SMOOTHING 0 vs 2 (watch the hands); in *Mesh over the clip* set shader *normals*; in *Animated body* set *camera_translation* to *absolute* to keep the walk through space.""",
        "next_note": """## Next →

- **Blender**: *File → Import → glTF* for the body (face shapes are under *Shape Keys*), or *Import → BVH* and retarget to your rig.
- **Drive a generated character with this motion**: **8-face-body/replace** (animate mode).
- **Face masks for compositing**: **8-face-body/face-track**.

Results: `output/body/`.""",
    }, hood_y=HY, right_x=RX + 2060)
    return g


def build():
    return [(WORKFLOWS / "8-face-body/face-track/Face track (MediaPipe).json", face_track()),
            (WORKFLOWS / "8-face-body/replace/Replace or animate a character (SCAIL-2).json", replace_character()),
            (WORKFLOWS / "8-face-body/wounds/Wounds and bruises on video (Bernini-R).json", wounds()),
            (WORKFLOWS / "8-face-body/body-capture/Body and face capture (SAM 3D Body).json", body_capture())]
