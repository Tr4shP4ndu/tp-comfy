"""3-passes: utility passes for VFX and AI (depth, geometry/normals, lines, pose, segmentation, Marigold normals/albedo)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

STREET = "passes_street.jpg"
G_PASS = "#3f7f7f"


def save_png(g, pos, name, size=(440, 330), title=None, mode=0):
    return g.node("SaveImage", pos, size, [("filename_prefix", f"passes/{name}")], title=title or f"{name}.png", mode=mode)


def save_exr(g, pos, name, size=(440, 330), mode=0):
    """32-bit float, linear (data passes: no colour transform)."""
    return g.node("SaveImageAdvanced", pos, size,
                  [("filename_prefix", f"passes/{name}"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                   ("format.input_color_space", "linear")], title=f"{name}.exr (32-bit float, for Nuke)", mode=mode)


def build_passes():
    g = Graph()
    X, CX = 0, 430

    g.note((-660, -60), (600, 1180), """# Passes · depth, normals, lines, pose, masks

One image in, the **utility passes** out: the extra images VFX and AI pipelines use to understand a picture's shape, outlines, people and objects.

| Pass | Model | What it's for |
|---|---|---|
| **Depth** | Depth Anything 3 | fog, defocus, relight, 2.5D camera moves, depth-guided AI |
| **Geometry** | MoGe 3 | metric depth, surface normals, a 3D point cloud / mesh |
| **Lines** | Canny (core) | edges for line-guided AI (ControlNet), roto reference |
| **Pose** | SDPose | body, hands, face skeleton: motion transfer, pose-guided AI |
| **Segment** | SAM 3.1 | a mask of anything you name: "person", "umbrella", "car" |
| **Normals / albedo** | Marigold v2 | relighting: surface direction and colour without lighting |

## How to use it
1. **① Source image**: load your picture (a library result: right-click → swap in *Load Image (from Outputs)*).
2. **② What to segment**: type the thing SAM should cut out.
3. Press **Run**. Each pass appears in its own group and is saved to `output/passes/`.

Depth and normals are also written as **32-bit float EXR** (linear) for Nuke / Resolve / Blender.

**Marigold** is off by default (its model is 20 GB and slower): right-click its group → **Set Group Nodes to Always** to switch it on.""", title="START HERE")

    # ① Source image
    n1 = g.note((X, 0), (400, 360), """**Source image.** Any photo or render.

- Click **choose file to upload**, or drag an image onto the node.
- To use a result from another workflow: double-click the canvas → **Load Image (from Outputs)**, and connect it in place of this one.

Passes work at any size; the models resize internally and give the result back at the original size.""", title="Your image")
    load = g.node("LoadImage", (CX, 0), (520, 420), [("image", STREET), ("upload", "image")], title="SOURCE IMAGE", style=USER)
    s_img = g.set_("IMAGE", load, 0, (CX, 450))
    g.group("① Source image", [n1, load, s_img], G_STEP)

    # ② What to segment
    y = 640
    n2 = g.note((X, y), (400, 260), """**What to segment.** One word or a short phrase: *person*, *umbrella*, *car*, *the woman's coat*. SAM 3.1 finds every match.

**THRESHOLD**: lower finds more (and more false hits), higher is stricter.""", title="Segmentation prompt")
    seg = g.node("PrimitiveStringMultiline", (CX, y), (520, 120), [("value", "person")], title="SEGMENT", style=USER)
    thr = g.node("PrimitiveFloat", (CX, y + 160), (520, 80), [("value", 0.5)], title="THRESHOLD", style=USER)
    s_seg = g.set_("SEGMENT", seg, 0, (CX, y + 270))
    s_thr = g.set_("THRESHOLD", thr, 0, (CX + 260, y + 270))
    g.group("② What to segment", [n2, seg, thr, s_seg, s_thr], G_STEP)

    PX = 1100   # pass groups: two columns
    COLW = 1500

    def pass_group(col, row_y, title, note_text, build_nodes, h_note=420):
        x = PX + col * COLW
        note = g.note((x, row_y), (400, h_note), note_text, title="What it's for")
        nodes = build_nodes(x + 430, row_y)
        g.group(title, [note] + nodes, G_PASS)

    # --- Depth Anything 3
    def depth(x, y):
        gi = g.get("IMAGE", (x, y))
        load_m = g.node("LoadDA3Model", (x, y + 50), (340, 90), [("model_name", "depth_anything_3_mono_large.safetensors"), ("weight_dtype", "default")],
                        models=hf("Comfy-Org/Depth-Anything-3", "geometry_estimation/depth_anything_3_mono_large.safetensors", "geometry_estimation"))
        inf = g.node("DA3Inference", (x, y + 180), (340, 130), [("resolution", 1008), ("resize_method", "upper_bound_resize"), ("mode", "mono")],
                     title="Depth Anything 3 (resolution 1008)")
        rnd = g.node("DA3Render", (x, y + 350), (340, 110), [("output", "depth"), ("output.normalization", "v2_style"), ("output.apply_sky_clip", False)],
                     title="Render: depth (near = white)")
        png = save_png(g, (x + 380, y), "depth_da3")
        exr = save_exr(g, (x + 380, y + 380), "depth_da3")
        g.link(load_m, 0, inf, "da3_model")
        g.link(gi, 0, inf, "image")
        g.link(inf, 0, rnd, "da3_geometry")
        g.link(rnd, 0, png, "images")
        g.link(rnd, 0, exr, "images")
        return [gi, load_m, inf, rnd, png, exr]
    pass_group(0, 0, "Depth · Depth Anything 3", """**Depth**: how far each pixel is. White = near, black = far.

In VFX: **fog and atmosphere** (more haze further away), **depth of field** (ZDefocus in Nuke), **relighting** falloff, a **2.5D camera move** (project the image on its own depth).

In AI: a **depth-guided** generation keeps this exact layout while changing everything else (see **3-passes/use-the-passes**).

Depth Anything 3 is fast and sharp. This depth is *relative* (0–1 for the whole frame); for real distances use MoGe below.""", depth)

    # --- MoGe 3
    def moge(x, y):
        gi = g.get("IMAGE", (x, y))
        load_m = g.node("LoadMoGeModel", (x, y + 50), (340, 60), [("model_name", "moge_3_vitg_fp16.safetensors")],
                        models=hf("Comfy-Org/MoGe", "geometry_estimation/moge_3_vitg_fp16.safetensors", "geometry_estimation"))
        inf = g.node("MoGeInference", (x, y + 150), (340, 230),
                     [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True), ("apply_mask", True),
                      ("refine_steps", 3)], title="MoGe 3 (geometry)")
        normals = g.node("MoGeRender", (x, y + 420), (340, 60), [("output", "normal_opengl")], title="Render: normals (OpenGL)")
        mdepth = g.node("MoGeRender", (x, y + 520), (340, 60), [("output", "depth")], title="Render: depth")
        png = save_png(g, (x + 380, y), "normals_moge")
        exr = save_exr(g, (x + 380, y + 380), "normals_moge")
        dexr = save_exr(g, (x + 380, y + 760), "depth_moge")
        g.link(load_m, 0, inf, "moge_model")
        g.link(gi, 0, inf, "image")
        g.link(inf, 0, normals, "moge_geometry")
        g.link(inf, 0, mdepth, "moge_geometry")
        g.link(normals, 0, png, "images")
        g.link(normals, 0, exr, "images")
        g.link(mdepth, 0, dexr, "images")
        return [gi, load_m, inf, normals, mdepth, png, exr, dexr]
    pass_group(1, 0, "Geometry · MoGe 3", """**Geometry**: MoGe 3 estimates the scene in 3D.

- **Normals**: the direction each surface faces, as colour (red = x, green = y, blue = z, OpenGL convention). In Nuke/Blender: **relight** the image with new lights.
- **Depth**: a second opinion on depth, from the same 3D estimate (normalised 0–1 here, like Depth Anything's).

MoGe's real strength is **3D**: it recovers the camera's field of view and a metric point cloud you can turn into a mesh (**Convert MoGe Point Map to Mesh**, see the *MoGe: Perspective Geometry* template) for camera projection and matching CG to the plate.""", moge)

    # --- Lines + Pose
    def lines(x, y):
        gi = g.get("IMAGE", (x, y))
        canny = g.node("Canny", (x, y + 50), (340, 110), [("low_threshold", 0.2), ("high_threshold", 0.5)], title="Detect Edges (Canny)")
        png = save_png(g, (x + 380, y), "lines_canny")
        g.link(gi, 0, canny, "image")
        g.link(canny, 0, png, "images")
        return [gi, canny, png]
    pass_group(0, 1250, "Lines · Canny", """**Lines**: the outlines of everything, as white lines on black.

In AI: **line-guided** generation (ControlNet / IC-LoRA "canny") keeps the drawing and repaints everything else: restyle a shot, turn a sketch into a render.

In VFX: a quick reference for roto and for matching edges.

**low / high threshold**: lower = more, finer lines; higher = only strong edges.""", lines, h_note=360)

    def pose(x, y):
        gi = g.get("IMAGE", (x, y))
        ckpt = g.node("CheckpointLoaderSimple", (x, y + 50), (340, 100), [("ckpt_name", "sdpose_wholebody_fp16.safetensors")],
                      models=hf("Comfy-Org/SDPose", "checkpoints/sdpose_wholebody_fp16.safetensors", "checkpoints"))
        resize = g.node("ResizeImageMaskNode", (x, y + 190), (340, 130), [("resize_type", "scale longer dimension"), ("resize_type.longer_size", 1024),
                                                                          ("scale_method", "area")], title="Resize (long side 1024)")
        det_m = g.node("UNETLoader", (x, y + 800), (340, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")],
                       title="Person detector (RT-DETR v4)",
                       models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
        det = g.node("RTDETR_detect", (x, y + 940), (340, 130), [("threshold", 0.4), ("class_name", "person"), ("max_detections", 10)],
                     title="Find people (boxes)")
        ext = g.node("SDPoseKeypointExtractor", (x, y + 360), (340, 100), [("batch_size", 16)])
        draw = g.node("SDPoseDrawKeypoints", (x, y + 500), (340, 250),
                      [("draw_body", True), ("draw_hands", True), ("draw_face", True), ("draw_feet", True), ("stick_width", 4),
                       ("face_point_size", 2), ("score_threshold", 0.5), ("draw_head", True)])
        png = save_png(g, (x + 380, y), "pose_sdpose")
        g.link(gi, 0, resize, "input")
        g.link(ckpt, 0, ext, "model")
        g.link(ckpt, 2, ext, "vae")
        g.link(resize, 0, ext, "image")
        g.link(det_m, 0, det, "model")
        g.link(resize, 0, det, "image")
        g.link(det, 0, ext, "bboxes")
        g.link(ext, 0, draw, "keypoints")
        g.link(draw, 0, png, "images")
        return [gi, ckpt, resize, det_m, det, ext, draw, png]
    pass_group(1, 1250, "Pose · SDPose", """**Pose**: a stick-figure skeleton of every person: body, hands, face and feet (*whole-body*). A detector (RT-DETR) first finds each person, then SDPose reads their pose.

In AI: **pose-guided** generation and **motion transfer**: drive a new character with this pose (Wan Animate, MiniMax H3 ControlNet, LTX IC-LoRA), frame by frame for video.

In VFX: a reference for body tracking and roto.""", pose, h_note=360)

    # --- Segment (SAM 3.1)
    def segment(x, y):
        gi = g.get("IMAGE", (x, y))
        gs = g.get("SEGMENT", (x, y + 50))
        gt = g.get("THRESHOLD", (x, y + 100))
        ckpt = g.node("CheckpointLoaderSimple", (x, y + 150), (340, 100), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                      models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
        txt = g.node("CLIPTextEncode", (x, y + 290), (340, 100), [("text", "")], title="What to find")
        det = g.node("SAM3_Detect", (x, y + 430), (340, 160), [("threshold", 0.5), ("refine_iterations", 2), ("individual_masks", False)])
        as_img = g.node("MaskToImage", (x, y + 630), (340, 50), [])
        cut = g.node("JoinImageWithAlpha", (x, y + 720), (340, 70), [], title="Cut-out (alpha = mask)")
        png = save_png(g, (x + 380, y), "mask_sam3")
        cut_png = save_png(g, (x + 380, y + 380), "cutout_sam3", title="cutout_sam3.png (RGBA)")
        g.link(ckpt, 1, txt, "clip")
        g.link(gs, 0, txt, "text", "STRING")
        g.link(ckpt, 0, det, "model")
        g.link(gi, 0, det, "image")
        g.link(txt, 0, det, "conditioning")
        g.link(gt, 0, det, "threshold", "FLOAT")
        g.link(det, 0, as_img, "mask")
        g.link(as_img, 0, png, "images")
        g.link(gi, 0, cut, "image")
        g.link(det, 0, cut, "alpha")
        g.link(cut, 0, cut_png, "images")
        return [gi, gs, gt, ckpt, txt, det, as_img, cut, png, cut_png]
    pass_group(0, 2600, "Segment · SAM 3.1", """**Segment**: a mask of whatever you typed in **SEGMENT**, plus a cut-out with that mask as alpha.

In VFX: a fast **garbage matte / roto start** (refine edges later in **6-mattes**), isolating an element to grade or replace.

In AI: tells an edit or inpaint exactly **where** to work (see **2-edit/edit**, Masked mode).

SAM 3.1 understands words: *person*, *umbrella*, *traffic light*, *the red car*.""", segment, h_note=400)

    # --- Marigold v2 (muted by default)
    def marigold(x, y):
        nodes = []
        unet = g.node("UNETLoader", (x, y + 50), (340, 90), [("unet_name", "qwen_image_edit_2509_int8_convrot.safetensors"), ("weight_dtype", "default")],
                      title="Base model (Qwen Edit 2509)", mode=2,
                      models=hf("Comfy-Org/marigold-v2-0", "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", "diffusion_models"))
        gi = g.get("IMAGE", (x, y))
        nodes += [gi, unet]
        for k, kind in enumerate(("normals", "albedo")):
            yy = y + 180 + k * 700
            lora_file = {"normals": "marigold_v2_normals.safetensors", "albedo": "marigold_v2_albedo.safetensors"}[kind]
            lora = g.node("LoraLoaderModelOnly", (x, yy), (340, 90), [("lora_name", lora_file), ("strength_model", 1.0)], title=f"Marigold {kind} LoRA",
                          mode=2, models=hf("Comfy-Org/marigold-v2-0", f"loras/{lora_file}", "loras"))
            shift = g.node("ModelSamplingAuraFlow", (x, yy + 130), (340, 80), [("shift", 1.73), ("sampling", "img_to_img_velocity")], mode=2)
            cond = g.node("ConditioningLoader", (x, yy + 250), (340, 60), [("conditioning_name", f"marigold_v2_{kind}_conditioning.safetensors")], mode=2,
                          models=hf("Comfy-Org/marigold-v2-0", f"embeddings/marigold_v2_{kind}_conditioning.safetensors", "embeddings"))
            vae = g.node("VAELoader", (x, yy + 350), (340, 60), [("vae_name", f"marigold_v2_{kind}_vae.safetensors")], mode=2,
                         models=hf("Comfy-Org/marigold-v2-0", f"vae/marigold_v2_{kind}_vae.safetensors", "vae"))
            enc = g.node("VAEEncode", (x, yy + 450), (340, 50), [], mode=2)
            guider = g.node("BasicGuider", (x + 380, yy), (300, 60), [], mode=2)
            noise = g.node("DisableNoise", (x + 380, yy + 100), (300, 40), [], mode=2)
            sampler = g.node("KSamplerSelect", (x + 380, yy + 180), (300, 60), [("sampler_name", "euler")], mode=2)
            sigmas = g.node("ManualSigmas", (x + 380, yy + 280), (300, 80), [("sigmas", "0.5, 0")], title="One step (sigma 0.5 → 0)", mode=2)
            sca = g.node("SamplerCustomAdvanced", (x + 380, yy + 400), (300, 120), [], mode=2)
            dec = g.node("VAEDecode", (x + 720, yy), (300, 50), [], mode=2)
            post = g.node("MarigoldV2PostProcess", (x + 720, yy + 90), (300, 60), [("prediction", kind)], mode=2)
            png = save_png(g, (x + 720, yy + 190), f"{kind}_marigold", size=(400, 300), mode=2)
            if kind == "normals":
                out = save_exr(g, (x + 1140, yy + 190), "normals_marigold", size=(360, 300), mode=2)
            g.link(unet, 0, lora, "model")
            g.link(lora, 0, shift, "model")
            g.link(shift, 0, guider, "model")
            g.link(cond, 0, guider, "conditioning")
            g.link(gi, 0, enc, "pixels")
            g.link(vae, 0, enc, "vae")
            g.link(noise, 0, sca, "noise")
            g.link(guider, 0, sca, "guider")
            g.link(sampler, 0, sca, "sampler")
            g.link(sigmas, 0, sca, "sigmas")
            g.link(enc, 0, sca, "latent_image")
            g.link(sca, 0, dec, "samples")
            g.link(vae, 0, dec, "vae")
            g.link(dec, 0, post, "image")
            g.link(post, 0, png, "images")
            nodes += [lora, shift, cond, vae, enc, guider, noise, sampler, sigmas, sca, dec, post, png]
            if kind == "normals":
                g.link(post, 0, out, "images")
                nodes.append(out)
        return nodes
    pass_group(1, 2600, "Normals & albedo · Marigold v2 (off: right-click → Set Group Nodes to Always)", """**Marigold v2** (off by default: 20 GB model, ~13 s): right-click this group's title → **Set Group Nodes to Always** to switch it on.

- **Normals**: like MoGe's, often finer on small surface detail.
- **Albedo**: the surface colour *without* light and shadow. In VFX: **relighting** (albedo × new lighting) and texture extraction.

Built on the Qwen Image Edit 2509 model with Marigold's LoRAs: one sampling step from the image itself (no random noise), which is why it's deterministic.""", marigold, h_note=500)

    spec = {
        "license": "Apache 2.0 (Depth Anything 3, Marigold v2), MIT (MoGe 3, SDPose), SAM License (SAM 3.1).",
        "built_note": """## How this was built

Each pass group is one of ComfyUI's **Image Tools** templates, unpacked from its subgraph and given a shared input:

- **Depth Anything 3** (*Depth Estimation: Depth Anything 3*): LoadDA3Model → DA3Inference (resolution raised 504 → 1008 for sharper edges) → DA3Render (*v2_style* normalisation).
- **MoGe 3** (*Geometry Estimation: MoGe 3*): LoadMoGeModel → MoGeInference → two MoGeRender nodes (normals, depth).
- **Canny**: a core node, no model.
- **SDPose** (*Pose Detection: SDPose Multi-Person*): RT-DETR finds the people (boxes), the SDPose checkpoint (MODEL + VAE) reads each one's keypoints → draw.
- **SAM 3.1** (*Image Segmentation: SAM3*): the checkpoint gives MODEL and CLIP; your word is encoded with that CLIP → SAM3 Detect → mask.
- **Marigold v2** (*Surface Normal / Albedo Estimation*): Qwen Edit 2509 + LoRA, conditioning from a file, DisableNoise + ManualSigmas = one deterministic step.

The source image reaches every group through one named link (**IMAGE**).

**Try this**: DA3 resolution 1008 → 504 (faster, softer); SEGMENT *umbrella*; MoGe render *depth_colored*.""",
        "next_note": """## Next →

- **Use the passes**: restyle the same composition from depth / lines / pose: **3-passes/use-the-passes**.
- **Refine the SAM mask** into a hair-accurate matte: **6-mattes**.
- **Change what's in the mask**: **2-edit/edit** (Masked mode).
- EXR files: `output/passes/*.exr`, 32-bit float, linear.""",
    }
    add_teaching_notes(g, spec, hood_y=3800, right_x=PX + 2 * COLW + 40)
    return g


def use_the_passes():
    g = Graph()
    X, CX = 0, 430
    g.note((-660, -60), (600, 1150), """# Use the passes

What passes are **for**, in two demos:

**1 · Re-imagine a shot with a guide (AI).** A *ControlNet* makes the image model follow a guide image while it draws from your prompt. Pick the guide:
- **Depth**: keeps the 3D layout: where things are and how far away.
- **Lines**: keeps every outline: the closest match to the original drawing.
- **Pose**: keeps only the people's poses; everything else is new.

**2 · Depth fog (VFX, no AI).** Fog that thickens with distance, made from the depth pass with plain compositing nodes: the same thing Nuke does with a depth channel.

## How to use it
1. **① Source image**: any picture with a clear composition.
2. **② Guide and prompt**: pick GUIDE, write what the *new* image should be, set STRENGTH.
3. **③ Fog**: FOG AMOUNT and colour.
4. **Run**. Saved to `output/use-the-passes/`.""", title="START HERE")

    n1 = g.note((X, 0), (400, 360), """**Source image.** Its composition is what gets kept. The default is the street photo from **3-passes/passes**.

Use your own: **choose file to upload**, or swap in **Load Image (from Outputs)**.""", title="Your image")
    load = g.node("LoadImage", (CX, 0), (520, 400), [("image", STREET), ("upload", "image")], title="SOURCE IMAGE", style=USER)
    s_img = g.set_("IMAGE", load, 0, (CX, 430))
    g.group("① Source image", [n1, load, s_img], G_STEP)

    y = 580
    n2 = g.note((X, y), (400, 560), """**GUIDE**: which pass steers the new image (see START HERE).

**PROMPT**: describe the *new* image. Keep the same subjects in roughly the same places; change style, time of day, world, materials.

**STRENGTH**: how strictly the guide is followed. **0.8** is a good start; 1.0 = very strict; 0.5 = loose. Pose usually wants 1.0.""",
               title="Guide and prompt")
    guide = g.node("CustomCombo", (CX, y), (520, 150), [("choice", "Depth"), ("index", 0), ("option1", "Depth"), ("option2", "Lines"),
                                                         ("option3", "Pose"), ("option4", "")], title="GUIDE", style=USER)
    prompt = g.node("PrimitiveStringMultiline", (CX, y + 190), (520, 200),
                    [("value", "A rainy crossing in a neon-lit cyberpunk city at night, pink and cyan signs reflecting on the wet street, "
                               "a young woman in the foreground holding a glowing transparent umbrella, crowds walking away, cinematic, photorealistic.")],
                    title="PROMPT", style=USER)
    strength = g.node("PrimitiveFloat", (CX, y + 430), (520, 80), [("value", 0.8)], title="STRENGTH", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 550), (520, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    s_g = g.set_("GUIDE", guide, 1, (CX, y + 680))
    s_p = g.set_("PROMPT", prompt, 0, (CX + 260, y + 680))
    s_s = g.set_("STRENGTH", strength, 0, (CX, y + 730))
    s_seed = g.set_("SEED", seed, 0, (CX + 260, y + 730))
    g.group("② Guide and prompt", [n2, guide, prompt, strength, seed, s_g, s_p, s_s, s_seed], G_STEP)

    y = 1460
    n3 = g.note((X, y), (400, 280), """**FOG AMOUNT**: 0 = none, 1 = the far distance fully fogged.

**FOG COLOUR**: click the swatch. Pale blue-grey reads as haze; warm orange as dust; dark blue as night mist.""", title="Depth fog")
    amount = g.node("PrimitiveFloat", (CX, y), (520, 80), [("value", 0.7)], title="FOG AMOUNT", style=USER)
    colour = g.node("PrimitiveInt", (CX, y + 120), (520, 90), [("value", 0xB8C4D0), ("control_after_generate", "fixed")], title="FOG COLOUR", style=USER)
    s_a = g.set_("FOG_AMOUNT", amount, 0, (CX, y + 250))
    s_c = g.set_("FOG_COLOUR", colour, 0, (CX + 260, y + 250))
    g.group("③ Depth fog", [n3, amount, colour, s_a, s_c], G_STEP)

    # ---- guides (lazy: only the chosen one is computed, except depth which the fog also uses)
    HY = 2550
    gi = g.get("IMAGE", (0, HY))
    da3m = g.node("LoadDA3Model", (0, HY + 50), (340, 90), [("model_name", "depth_anything_3_mono_large.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Depth-Anything-3", "geometry_estimation/depth_anything_3_mono_large.safetensors", "geometry_estimation"))
    da3 = g.node("DA3Inference", (0, HY + 180), (340, 130), [("resolution", 1008), ("resize_method", "upper_bound_resize"), ("mode", "mono")])
    depth = g.node("DA3Render", (0, HY + 350), (340, 110), [("output", "depth"), ("output.normalization", "v2_style"), ("output.apply_sky_clip", False)],
                   title="Depth guide")
    canny = g.node("Canny", (380, HY + 50), (340, 110), [("low_threshold", 0.15), ("high_threshold", 0.4)], title="Lines guide")
    ckpt = g.node("CheckpointLoaderSimple", (380, HY + 200), (340, 100), [("ckpt_name", "sdpose_wholebody_fp16.safetensors")],
                  models=hf("Comfy-Org/SDPose", "checkpoints/sdpose_wholebody_fp16.safetensors", "checkpoints"))
    resize = g.node("ResizeImageMaskNode", (380, HY + 340), (340, 130), [("resize_type", "scale longer dimension"), ("resize_type.longer_size", 1024),
                                                                          ("scale_method", "area")])
    det_m = g.node("UNETLoader", (760, HY + 50), (340, 90), [("unet_name", "rt_detr_v4-x-hgnet_fp16.safetensors"), ("weight_dtype", "default")],
                   models=hf("Comfy-Org/SDPose", "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors", "diffusion_models"))
    det = g.node("RTDETR_detect", (760, HY + 180), (340, 130), [("threshold", 0.4), ("class_name", "person"), ("max_detections", 10)])
    ext = g.node("SDPoseKeypointExtractor", (760, HY + 350), (340, 100), [("batch_size", 16)])
    draw = g.node("SDPoseDrawKeypoints", (760, HY + 490), (340, 250),
                  [("draw_body", True), ("draw_hands", True), ("draw_face", True), ("draw_feet", True), ("stick_width", 4),
                   ("face_point_size", 2), ("score_threshold", 0.5), ("draw_head", True)], title="Pose guide")
    gg = g.get("GUIDE", (1140, HY))
    m_sockets = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}, {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "label": "b"}]
    is_depth = g.node("ComfyMathExpression", (1140, HY + 50), (320, 110), [("expression", "a == 0")], title="GUIDE is Depth?", sockets=m_sockets)
    is_lines = g.node("ComfyMathExpression", (1140, HY + 200), (320, 110), [("expression", "a == 1")], title="GUIDE is Lines?", sockets=m_sockets)
    sw_lp = g.node("ComfySwitchNode", (1140, HY + 350), (320, 100), [("switch", False)], title="Lines? lines : pose")
    sw_d = g.node("ComfySwitchNode", (1140, HY + 490), (320, 100), [("switch", False)], title="Depth? depth : (lines or pose)")
    fit = g.node("ImageScaleToTotalPixels", (1140, HY + 630), (320, 160), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)],
                 title="Guide → 1 MP")
    g.link(da3m, 0, da3, "da3_model")
    g.link(gi, 0, da3, "image")
    g.link(da3, 0, depth, "da3_geometry")
    g.link(gi, 0, canny, "image")
    g.link(gi, 0, resize, "input")
    g.link(det_m, 0, det, "model")
    g.link(resize, 0, det, "image")
    g.link(ckpt, 0, ext, "model")
    g.link(ckpt, 2, ext, "vae")
    g.link(resize, 0, ext, "image")
    g.link(det, 0, ext, "bboxes")
    g.link(ext, 0, draw, "keypoints")
    g.link(gg, 0, is_depth, "values.a")
    g.link(gg, 0, is_lines, "values.a")
    g.link(draw, 0, sw_lp, "on_false")
    g.link(canny, 0, sw_lp, "on_true")
    g.link(is_lines, 2, sw_lp, "switch", "BOOLEAN")
    g.link(sw_lp, 0, sw_d, "on_false")
    g.link(depth, 0, sw_d, "on_true")
    g.link(is_depth, 2, sw_d, "switch", "BOOLEAN")
    g.link(sw_d, 0, fit, "image")
    s_guide = g.set_("GUIDE_IMAGE", fit, 0, (1140, HY + 830))
    s_depth = g.set_("DEPTH", depth, 0, (0, HY + 500))
    g.group("Guides: depth, lines, pose (only the chosen one runs)",
            [gi, da3m, da3, depth, canny, ckpt, resize, det_m, det, ext, draw, gg, is_depth, is_lines, sw_lp, sw_d, fit, s_guide, s_depth], G_HOOD)

    # ---- Z-Image-Turbo + Fun Union ControlNet
    MX = 1560
    unet = g.node("UNETLoader", (MX, HY), (400, 90), [("unet_name", "z_image_turbo_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors", "diffusion_models"))
    patch = g.node("ModelPatchLoader", (MX, HY + 130), (400, 60), [("name", "Z-Image-Turbo-Fun-Controlnet-Union.safetensors")], title="ControlNet (Fun Union)",
                   models=[{"name": "Z-Image-Turbo-Fun-Controlnet-Union.safetensors", "directory": "model_patches",
                            "url": "https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union.safetensors"}])
    clip = g.node("CLIPLoader", (MX, HY + 230), (400, 110), [("clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("type", "lumina2"), ("device", "default")],
                  models=hf("Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (MX, HY + 380), (400, 60), [("vae_name", "ae.safetensors")], models=hf("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae"))
    gguide, gp, gst, gsd = (g.get(n, (MX + 440, HY + i * 50)) for i, n in enumerate(("GUIDE_IMAGE", "PROMPT", "STRENGTH", "SEED")))
    ctrl = g.node("QwenImageDiffsynthControlnet", (MX + 700, HY), (360, 160), [("strength", 0.8)], title="Apply the guide to the model")
    shift = g.node("ModelSamplingAuraFlow", (MX + 700, HY + 200), (360, 80), [("shift", 3.0), ("sampling", "flow")])
    enc = g.node("CLIPTextEncode", (MX + 700, HY + 320), (360, 100), [("text", "")], title="Encode prompt")
    zero = g.node("ConditioningZeroOut", (MX + 700, HY + 460), (360, 50), [])
    size = g.node("GetImageSize", (MX + 700, HY + 550), (360, 90), [], title="Guide size")
    latent = g.node("EmptySD3LatentImage", (MX + 700, HY + 680), (360, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)])
    ks = g.node("KSampler", (MX + 1100, HY), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0),
                                                           ("sampler_name", "res_multistep"), ("scheduler", "simple"), ("denoise", 1.0)], title="Sample · 8 steps")
    dec = g.node("VAEDecode", (MX + 1100, HY + 340), (360, 50), [])
    g.link(unet, 0, ctrl, "model")
    g.link(patch, 0, ctrl, "model_patch")
    g.link(vae, 0, ctrl, "vae")
    g.link(gguide, 0, ctrl, "image")
    g.link(gst, 0, ctrl, "strength", "FLOAT")
    g.link(ctrl, 0, shift, "model")
    g.link(clip, 0, enc, "clip")
    g.link(gp, 0, enc, "text", "STRING")
    g.link(enc, 0, zero, "conditioning")
    g.link(gguide, 0, size, "image")
    g.link(size, 0, latent, "width", "INT")
    g.link(size, 1, latent, "height", "INT")
    g.link(shift, 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gsd, 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    s_new = g.set_("NEW_IMAGE", dec, 0, (MX + 1100, HY + 430))
    g.group("Model · Z-Image-Turbo + Fun Union ControlNet", [unet, patch, clip, vae, gguide, gp, gst, gsd, ctrl, shift, enc, zero, size, latent, ks, dec, s_new], G_HOOD)

    # ---- depth fog: plain compositing
    FX = 3100
    fi, fd, fa, fc = (g.get(n, (FX, HY + i * 50)) for i, n in enumerate(("IMAGE", "DEPTH", "FOG_AMOUNT", "FOG_COLOUR")))
    to_mask = g.node("ImageToMask", (FX + 260, HY), (320, 80), [("channel", "red")], title="Depth → mask (near = white)")
    inv = g.node("InvertMask", (FX + 260, HY + 120), (320, 50), [], title="Invert (far = white)")
    isz = g.node("GetImageSize", (FX + 260, HY + 210), (320, 90), [])
    solid = g.node("SolidMask", (FX + 260, HY + 340), (320, 130), [("value", 0.7), ("width", 512), ("height", 512)], title="FOG AMOUNT everywhere")
    mul = g.node("MaskComposite", (FX + 260, HY + 510), (320, 160), [("x", 0), ("y", 0), ("operation", "multiply")], title="far × amount")
    fog = g.node("EmptyImage", (FX + 620, HY), (320, 160), [("width", 512), ("height", 512), ("batch_size", 1), ("color", 0xB8C4D0)], title="Fog colour plate")
    comp = g.node("ImageCompositeMasked", (FX + 620, HY + 200), (320, 160), [("x", 0), ("y", 0), ("resize_source", False)], title="Fog over the image")
    g.link(fd, 0, to_mask, "image")
    g.link(to_mask, 0, inv, "mask")
    g.link(fi, 0, isz, "image")
    g.link(fa, 0, solid, "value", "FLOAT")
    g.link(isz, 0, solid, "width", "INT")
    g.link(isz, 1, solid, "height", "INT")
    g.link(inv, 0, mul, "destination")
    g.link(solid, 0, mul, "source")
    g.link(isz, 0, fog, "width", "INT")
    g.link(isz, 1, fog, "height", "INT")
    g.link(fc, 0, fog, "color", "INT")
    g.link(fi, 0, comp, "destination")
    g.link(fog, 0, comp, "source")
    g.link(mul, 0, comp, "mask")
    s_fog = g.set_("FOGGED", comp, 0, (FX + 620, HY + 400))
    g.group("Depth fog (compositing, no AI)", [fi, fd, fa, fc, to_mask, inv, isz, solid, mul, fog, comp, s_fog], G_HOOD)

    # ---- results
    RX = 1460
    r_new, r_src, r_new2, r_guide, r_fog = (g.get(n, (RX, yy)) for n, yy in
                                            (("NEW_IMAGE", 0), ("IMAGE", 760), ("NEW_IMAGE", 810), ("GUIDE_IMAGE", 1440), ("FOGGED", 1440 + 480)))
    save = g.node("SaveImage", (RX + 260, 0), (900, 700), [("filename_prefix", "use-the-passes/guided")], title="NEW IMAGE (saved)")
    cmp_ = g.node("ImageCompare", (RX + 260, 760), (900, 620), [], title="Source / new image (drag)")
    pv = g.node("PreviewImage", (RX + 260, 1440), (440, 440), [], title="The guide it followed")
    fsave = g.node("SaveImage", (RX + 720, 1440), (440, 440), [("filename_prefix", "use-the-passes/fog")], title="Depth fog (saved)")
    g.link(r_new, 0, save, "images")
    g.link(r_src, 0, cmp_, "image_a")
    g.link(r_new2, 0, cmp_, "image_b")
    g.link(r_guide, 0, pv, "images")
    g.link(r_fog, 0, fsave, "images")
    g.group("④ Results", [r_new, r_src, r_new2, r_guide, r_fog, save, cmp_, pv, fsave], G_RESULT)

    g.note((-660, HY - 60), (600, 520), """## Under the hood

- **Guides**: the three passes from *3-passes/passes*. Two math nodes turn the GUIDE dropdown into yes/no answers and two **lazy switches** pass only the chosen guide on, so the others don't run. The guide is scaled to 1 megapixel, which also sets the new image's size.
- **Model**: Z-Image-Turbo with the **Fun Union ControlNet**, a *model patch* that makes it follow a guide image (depth, lines, pose, and more) at STRENGTH.
- **Depth fog**: depth → mask, inverted so far = white, multiplied by FOG AMOUNT, then a flat fog colour is composited through it.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (Z-Image-Turbo, Fun Union ControlNet, Depth Anything 3), MIT (SDPose).",
        "built_note": """## How this was built

The model part is ComfyUI's template **Z-Image-Turbo Fun Union ControlNet**, unpacked:

- **ModelPatchLoader** loads the ControlNet; **QwenImageDiffsynthControlnet** applies it to the model together with the guide image and STRENGTH. (The template uses the bf16 model; the int8 one here works the same and is half the size.)
- **GetImageSize → EmptySD3LatentImage**: the new image takes the guide's size.
- The rest is the normal Z-Image pipeline (8 steps, cfg 1).

The guides are the groups from **3-passes/passes**; the fog uses only core compositing nodes (Tutorial 06's toolkit).

**Try this**: GUIDE *Lines* + PROMPT *a watercolor painting of …*; STRENGTH 0.5 vs 1.0; GUIDE *Pose* with a completely different scene; FOG COLOUR warm orange.""",
        "next_note": """## Next →

- **Make it move**: **4-video** (image to video, with depth/pose control).
- **More passes**: **3-passes/passes**.
- **Edit details** of the new image: **2-edit/edit**.

Results: `output/use-the-passes/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


def build():
    return [(WORKFLOWS / "3-passes/passes/Passes - depth, normals, lines, pose, masks.json", build_passes()),
            (WORKFLOWS / "3-passes/use-the-passes/Use the passes - guided images and depth fog.json", use_the_passes())]
