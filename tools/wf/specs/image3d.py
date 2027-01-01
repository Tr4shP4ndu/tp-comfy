"""11-3d/image-to-3d, in the house layout: one picture (or one FLUX 3 Klein draws from a prompt) → a textured, watertight
3D model: GLB for games and 3D viewers, STL and a coloured OBJ for 3D printing.

After bentay85's ComfyUI-3DPrintNodes workflow (pixal3d-direct3d-ultratex, MIT), same pipeline and settings: cut out →
Crop Image to Mask (Native Size) → MoGe 3 (camera FOV and normals) → Pixal3D on TRELLIS.2 (coarse shape) → Direct3D-V3
(fine geometry, 1024, optional 1536) → Remesh (solid) → Decimate → Clean Mesh (watertight) → UV unwrap → UltraTex on
FLUX.2 Klein base 9B (6 views painted, baked to a 4K texture). Here in bf16 throughout (the original: int8), Direct3D-V3
1.1 in place of 1.0, BiRefNet v2, and switches in place of bypassed nodes."""
from blocks import (FLUX3_SAMPLER, FLUX3_STEPS, G_FLOW, HELPER_MODES, MATH1, body_step, combo, flow_note, flux3_loaders, helper_loader,
                    helper_row, helper_text, house_workflow, library_text, models_hood, prompt_step)
from wf import G_RESULT, WORKFLOWS, hf

P3D, D3D, UT, MOGE, BIREF = "Comfy-Org/Pixal3D", "Comfy-Org/Direct3D-v3", "Comfy-Org/UltraTex", "Comfy-Org/MoGe", "Comfy-Org/BiRefNet-v2"
MODES = ["3D from my picture", "Create the picture first (FLUX 3 Klein)"]
DETAILS = ["1024 (about 2 min)", "1536 (finer, slower)"]
FILE = "Image to 3D (Pixal3D, Direct3D-V3, UltraTex).json"
LICENSE = ("Pixal3D, TRELLIS.2, Direct3D-V3, MoGe: MIT; DINOv3 (their image encoders, and BiRefNet v2): Meta DINOv3 License; "
           "UltraTex on FLUX.2 Klein base 9B: FLUX Non-Commercial License (the texture step: non-commercial only); FLUX 3 [klein] License "
           "(CREATE only); Apache 2.0 (Qwen); 3DPrintNodes: MIT.")

SUBJECTS = [
    ("Your own words only", ""),
    ("Dragon skull (prop)", "A huge horned dragon skull as a museum piece: long snout, rows of curved yellowed teeth, deep eye sockets, two thick black horns swept back, "
     "cracked ivory bone with moss in the cracks, resting on a low black stone plinth."),
    ("Dragon on a ruin (diorama)", "A hand-painted resin diorama: a black dragon crouching on a broken gothic stone tower, claws gripping the stones, one wing raised, the "
     "glow of fire in its open mouth, on a round base of black rock with patches of snow."),
    ("Dragon Hunter (figure)", "A hand-painted resin figure of a dragon hunter: white braided hair, black claw-shaped war paint around the eyes, a necklace of big teeth, a "
     "dragon-skull shoulder guard, dark leather armour with silver plates and a white fur cloak, standing upright on a round base of black rock."),
    ("Bone Oracle's mask (prop)", "A ceremonial mask carved from pale bone: an eyeless face, a crown of antlers and small ribs, engraved spirals filled with gold, standing upright on a short black "
     "metal stand."),
]
PICKERS = [("SUBJECT", SUBJECTS, 0)]


def switch(g, pos, what, on_true, on_false, when, slot_t=0, slot_f=0, when_slot=0, w=360):
    s = g.node("ComfySwitchNode", pos, (w, 100), [("switch", False)], what=what)
    g.link(on_true, slot_t, s, "on_true")
    g.link(on_false, slot_f, s, "on_false")
    g.link(when, when_slot, s, "switch", "BOOLEAN")
    return s


def preview3d(g, pos, mesh, what):
    f = g.node("MeshToFile3D", pos, (300, 60), [], what="mesh → 3D file")
    g.link(mesh, 0, f, "mesh")
    p = g.node("Preview3DAdvanced", (pos[0], pos[1] + 100), (560, 560), [("viewport_state", ""), ("width", 1024), ("height", 1024)], what=what)
    g.link(f, 0, p, "model_3d")
    return [f, p]


# ============================================================================
# Loaders
# ============================================================================

def loaders(g, x, y):
    m = flux3_loaders(g, x, y)                       # CREATE: FLUX 3 Klein draws the picture (MODEL, CLIP, VAE)
    m += helper_loader(g, x, g.bottom(m) + 80)       # HELPER_CLIP, QWEN_HELPER_CLIP
    y1 = g.bottom(m) + 120
    rows = [
        ("UNETLoader", [("unet_name", "pixal3d_bf16.safetensors"), ("weight_dtype", "default")], "loads Pixal3D (bf16), the coarse shape",
         hf(P3D, "diffusion_models/pixal3d_bf16.safetensors", "diffusion_models"), "P3D_MODEL"),
        ("VAELoader", [("vae_name", "trellis_2_shape_vae_bf16.safetensors")], "loads TRELLIS.2's shape VAE (structure and shape decode)",
         hf(P3D, "vae/trellis_2_shape_vae_bf16.safetensors", "vae"), "SHAPE_VAE"),
        ("CLIPVisionLoader", [("clip_name", "dino_v3_L_naf_fp32.safetensors")], "loads DINOv3 L, Pixal3D's eyes",
         hf(P3D, "clip_vision/dino_v3_L_naf_fp32.safetensors", "clip_vision"), "P3D_VISION"),
        ("UNETLoader", [("unet_name", "direct3d_v3_1.1_1024_bf16.safetensors"), ("weight_dtype", "default")], "loads Direct3D-V3 1.1 at 1024 (bf16)",
         hf(D3D, "diffusion_models/direct3d_v3_1.1_1024_bf16.safetensors", "diffusion_models"), "D3D_1024"),
        ("UNETLoader", [("unet_name", "direct3d_v3_1.1_1536_bf16.safetensors"), ("weight_dtype", "default")], "loads Direct3D-V3 1.1 at 1536 (DETAIL 1536 only)",
         hf(D3D, "diffusion_models/direct3d_v3_1.1_1536_bf16.safetensors", "diffusion_models"), "D3D_1536"),
        ("CLIPVisionLoader", [("clip_name", "dino_v3_vit_h_bf16.safetensors")], "loads DINOv3 H, Direct3D-V3's eyes",
         hf(D3D, "clip_vision/dino_v3_vit_h_bf16.safetensors", "clip_vision"), "D3D_VISION"),
        ("LoadMoGeModel", [("model_name", "moge_3_vitg_fp16.safetensors")], "loads MoGe 3 (camera FOV and surface normals)",
         hf(MOGE, "geometry_estimation/moge_3_vitg_fp16.safetensors", "geometry_estimation"), "MOGE"),
        ("LoadBackgroundRemovalModel", [("bg_removal_name", "birefnet_v2_dis5k_bf16.safetensors")], "loads BiRefNet v2 (cuts the object out)",
         hf(BIREF, "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal"), "BG_MODEL"),
        ("VAELoader", [("vae_name", "ultratex_flux2_vae_fp32.safetensors")], "loads the UltraTex VAE (clean 2K views)",
         hf(UT, "vae/ultratex_flux2_vae_fp32.safetensors", "vae"), "TEX_VAE"),
        ("ConditioningLoader", [("conditioning_name", "flux-2-klein-9b_empty_prompt.safetensors")], "the pre-encoded empty prompt (no text encoder needed)",
         hf(UT, "embeddings/flux-2-klein-9b_empty_prompt.safetensors", "embeddings"), "TEX_EMPTY"),
    ]
    for i, (t, w, what, models, key) in enumerate(rows):
        n = g.node(t, (x, y1 + i * 130), (440, 90), w, what=what, models=models)
        m += [n, g.set_(key, n, 0, (x + 470, y1 + i * 130 + 10))]
    ty = g.bottom(m) + 80
    unet = g.node("UNETLoader", (x, ty), (440, 90), [("unet_name", "flux-2-klein-base-9b_bf16.safetensors"), ("weight_dtype", "default")],
                  what="loads FLUX.2 Klein base 9B (bf16), UltraTex's painter", models=hf(UT, "diffusion_models/flux-2-klein-base-9b_bf16.safetensors", "diffusion_models"))
    sparse = g.node("BlockSparseAttention", (x, ty + 140), (440, 300),
                    [("selection", "sla"), ("selection.keep_percent", 20.0), ("start_percent", 0.0), ("end_percent", 1.0), ("dense_blocks", ""),
                     ("min_tokens", 12288), ("extra_tokens", 256), ("sink_conditioning", "exact_kv_and_rows"), ("verbose", False)],
                    what="sparse attention, as UltraTex was trained (faster on 6 views at once)")
    distill = g.node("LoraLoaderModelOnly", (x, ty + 480), (440, 90),
                     [("lora_name", "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"), ("strength_model", 0.5)],
                     what="the distillation LoRA at 0.5: 4 steps", models=hf(UT, "loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors", "loras"))
    albedo = g.node("LoraLoaderModelOnly", (x, ty + 620), (440, 90),
                    [("lora_name", "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"), ("strength_model", 1.0)],
                    what="the UltraTex albedo LoRA: Klein paints textures", models=hf(UT, "loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors", "loras"))
    g.link(unet, 0, sparse, "model")
    g.link(sparse, 0, distill, "model")
    g.link(distill, 0, albedo, "model")
    return m + [unet, sparse, distill, albedo, g.set_("TEX_MODEL", albedo, 0, (x + 470, ty + 630))]


# ============================================================================
# ① Prepare: MODE, DETAIL, TEXTURE as yes/no answers
# ============================================================================

def prepare(g, x, y0, gets):
    create = g.node("ComfyMathExpression", (x, y0), (360, 110), [("expression", "a == 1")], what="CREATE the picture first?", sockets=MATH1)
    g.link(gets["MODE"], 0, create, "values.a", "INT")
    fine = g.node("ComfyMathExpression", (x, y0 + 150), (360, 110), [("expression", "a == 1")], what="DETAIL 1536?", sockets=MATH1)
    g.link(gets["DETAIL"], 0, fine, "values.a", "INT")
    res = g.node("ComfyMathExpression", (x, y0 + 300), (360, 110), [("expression", "1024 + a * 512")], what="the remesh grid: 1024 or 1536", sockets=MATH1)
    g.link(gets["DETAIL"], 0, res, "values.a", "INT")
    return [create, fine, res, g.set_("IS_CREATE", create, 2, (x + 390, y0 + 10)), g.set_("IS_1536", fine, 2, (x + 390, y0 + 160)),
            g.set_("REMESH_RES", res, 1, (x + 390, y0 + 310))]


prepare_step = body_step("Prepare", """**MODE**, **DETAIL** and the remesh grid become yes/no answers and numbers for the switches further on: what isn't picked doesn't run.""",
                         ["MODE", "DETAIL"], prepare, h=160)


# ============================================================================
# ② Describe it (CREATE only)
# ============================================================================

def describe_step(g, x, y, num):
    return prompt_step(g, x, y, pickers=["SUBJECT"], title=f"{num} Describe it (CREATE)", canvas=False, what_for="FLUX 3 Klein")


# ============================================================================
# ③ The picture: yours, or drawn; cut out and cropped
# ============================================================================

def picture(g, x, y0, gets):
    enc = g.node("CLIPTextEncode", (x, y0), (380, 160), [("text", "")], what="FLUX 3 Klein reads the prompt (CREATE)")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_PROMPT"], 0, enc, "text", "STRING")
    zero = g.node("ConditioningZeroOut", (x, y0 + 200), (380, 60), [], what="empty negative (CFG 1)")
    g.link(enc, 0, zero, "conditioning")
    lat = g.node("EmptyFlux2LatentImage", (x, y0 + 300), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="a square canvas, 1 MP")
    ks = g.node("KSampler", (x, y0 + 470), (380, 300),
                [("seed", 42), ("control_after_generate", "fixed"), ("steps", FLUX3_STEPS), ("cfg", 1.0), ("sampler_name", FLUX3_SAMPLER),
                 ("scheduler", "simple"), ("denoise", 1.0)], what=f"draws it ({FLUX3_STEPS} steps)")
    g.link(gets["MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    dec = g.node("VAEDecode", (x, y0 + 810), (380, 60), [], what="latent → pixels")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    cx = x + 420
    src = switch(g, (cx, y0), "CREATE? the drawing : your picture", dec, gets["IMAGE"], gets["IS_CREATE"], w=380)
    cut = g.node("RemoveBackground", (cx, y0 + 140), (380, 110), [("resolution", 1024)], what="BiRefNet v2 finds the object (a mask)")
    g.link(gets["BG_MODEL"], 0, cut, "bg_removal_model")
    g.link(src, 0, cut, "image")
    crop = g.node("CropImageToMaskNative", (cx, y0 + 290), (380, 190), [("aspect_ratio", 1.0), ("pad_factor", 1.1), ("grow_mask", 0), ("background", "#000000")],
                  what="a square around it at full size, on black (what all three models see)")
    g.link(src, 0, crop, "images")
    g.link(cut, 0, crop, "masks")
    p1 = g.node("PreviewImage", (cx + 420, y0), (420, 420), [], what="what the 3D models see")
    p2 = g.node("MaskPreview", (cx + 420, y0 + 460), (420, 420), [], what="its mask")
    g.link(crop, 0, p1, "images")
    g.link(crop, 1, p2, "mask")
    return [enc, zero, lat, ks, dec, src, cut, crop, p1, p2, g.set_("CROP", crop, 0, (cx, y0 + 520)), g.set_("CROP_MASK", crop, 1, (cx, y0 + 570))]


picture_step = body_step("The picture", """**3D from my picture**: your **IMAGE**. **Create the picture first**: FLUX 3 Klein draws the description of ② (one object, whole, on white). Either way *BiRefNet v2* cuts the object out and *Crop Image to Mask (Native Size)* cuts a square around it at full resolution, on black: Pixal3D, Direct3D-V3 and MoGe all resize it themselves, so they see exactly the same framing.""",
                         ["IMAGE", "IS_CREATE", "FINAL_PROMPT", "SEED", "MODEL", "CLIP", "VAE", "BG_MODEL"], picture)


# ============================================================================
# ④ Read it: MoGe 3 → the camera FOV and the normals
# ============================================================================

def read(g, x, y0, gets):
    inf = g.node("MoGeInference", (x, y0), (380, 250), [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True),
                                                          ("apply_mask", True), ("refine_steps", 3)], what="measures the picture's geometry")
    g.link(gets["MOGE"], 0, inf, "moge_model")
    g.link(gets["CROP"], 0, inf, "image")
    fov = g.node("MoGeGeometryToFOV", (x, y0 + 290), (380, 110), [("axis", "horizontal"), ("unit", "degrees")], what="the camera's field of view")
    g.link(inf, 0, fov, "moge_geometry")
    nrm = g.node("MoGeRender", (x, y0 + 440), (380, 90), [("output", "normal_opengl")], what="the surface normals (for Direct3D-V3)")
    g.link(inf, 0, nrm, "moge_geometry")
    prev = g.node("PreviewImage", (x + 420, y0), (420, 420), [], what="the normals")
    g.link(nrm, 0, prev, "images")
    return [inf, fov, nrm, prev, g.set_("FOV", fov, 0, (x, y0 + 570)), g.set_("NORMALS", nrm, 0, (x, y0 + 620))]


read_step = body_step("Read it", """*MoGe 3* measures the picture: the **camera's field of view** (Pixal3D builds the shape for that camera, and the texture views orbit it) and the **surface normals** (Direct3D-V3 refines the shape with them).""",
                      ["MOGE", "CROP"], read, h=180)


# ============================================================================
# ⑤ Coarse shape: Pixal3D on TRELLIS.2
# ============================================================================

def coarse(g, x, y0, gets):
    cond = g.node("Pixal3DConditioning", (x, y0), (380, 130), [("camera_angle_x", 49.13)], what="Pixal3D sees the picture, for MoGe's camera")
    g.link(gets["P3D_VISION"], 0, cond, "clip_vision_model")
    g.link(gets["CROP"], 0, cond, "image")
    g.link(gets["FOV"], 0, cond, "camera_angle_x", "FLOAT")
    chains = []
    for k, (start, rescale) in enumerate(((0.667, 0.7), (0.769, 0.5))):
        o = g.node("CFGOverride", (x, y0 + 170 + k * 290), (380, 130), [("cfg", 1.0), ("start_percent", start), ("end_percent", 1.0)],
                   what=f"CFG 1 for the last {round((1 - start) * 100)}% of the steps (as the original pipeline)")
        r = g.node("RescaleCFG", (x, y0 + 340 + k * 290), (380, 80), [("multiplier", rescale)], what=f"rescale CFG {rescale}")
        g.link(gets["P3D_MODEL"], 0, o, "model")
        g.link(o, 0, r, "model")
        chains.append((o, r))
    ms = g.node("ModelSamplingSD3", (x, y0 + 760), (380, 80), [("shift", 5.0)], what="shift 5 (the structure)")
    g.link(chains[0][1], 0, ms, "model")
    cx = x + 420
    empty = g.node("EmptyTrellis2LatentStructure", (cx, y0), (380, 80), [("batch_size", 1)], what="an empty structure")
    ks1 = g.node("KSampler", (cx, y0 + 120), (380, 300), [("seed", 777), ("control_after_generate", "fixed"), ("steps", 12), ("cfg", 7.5),
                                                          ("sampler_name", "euler"), ("scheduler", "normal"), ("denoise", 1.0)], what="the structure: 12 steps")
    g.link(ms, 0, ks1, "model")
    g.link(cond, 0, ks1, "positive")
    g.link(cond, 1, ks1, "negative")
    g.link(empty, 0, ks1, "latent_image")
    g.link(gets["SEED"], 0, ks1, "seed", "INT")
    vox = g.node("VaeDecodeStructureTrellis2", (cx, y0 + 460), (380, 110), [("resolution", "32")], what="→ a 32³ voxel grid")
    g.link(ks1, 0, vox, "samples")
    g.link(gets["SHAPE_VAE"], 0, vox, "vae")
    stage = g.node("Trellis2ShapeStage", (cx, y0 + 610), (380, 90), [], what="the shape stage starts from it")
    g.link(cond, 0, stage, "positive")
    g.link(cond, 1, stage, "negative")
    g.link(vox, 0, stage, "voxel")
    dx = cx + 420
    ks2 = g.node("KSampler", (dx, y0), (380, 300), [("seed", 777), ("control_after_generate", "fixed"), ("steps", 20), ("cfg", 7.5),
                                                    ("sampler_name", "euler"), ("scheduler", "normal"), ("denoise", 1.0)], what="the shape: 20 steps")
    g.link(chains[1][1], 0, ks2, "model")
    g.link(stage, 0, ks2, "positive")
    g.link(stage, 1, ks2, "negative")
    g.link(stage, 2, ks2, "latent_image")
    g.link(gets["SEED"], 0, ks2, "seed", "INT")
    dec = g.node("VaeDecodeShapeTrellis", (dx, y0 + 340), (380, 90), [], what="→ the coarse mesh")
    g.link(ks2, 0, dec, "samples")
    g.link(gets["SHAPE_VAE"], 0, dec, "vae")
    pv = preview3d(g, (dx, y0 + 470), dec, "the coarse shape (Pixal3D)")
    return [cond, *[n for c in chains for n in c], ms, empty, ks1, vox, stage, ks2, dec, *pv, g.set_("COARSE", dec, 0, (dx + 330, y0 + 480))]


coarse_step = body_step("Coarse shape (Pixal3D)", """*Pixal3D* (on TRELLIS.2) builds the shape **for the camera MoGe found**, so it lines up with the picture: first a 32³ structure (12 steps), then the surface (20 steps). CFG 7.5, dropping to 1 near the end with a rescale, as the original pipeline.""",
                        ["P3D_MODEL", "P3D_VISION", "SHAPE_VAE", "CROP", "FOV", "SEED"], coarse, h=180)


# ============================================================================
# ⑥ Fine shape: Direct3D-V3 → remesh → decimate → watertight
# ============================================================================

def fine(g, x, y0, gets):
    cond = g.node("Direct3DV3Conditioning", (x, y0), (380, 170), [("resolution", "1024")], what="Direct3D-V3 sees the coarse mesh, the normals and the mask")
    g.link(gets["D3D_VISION"], 0, cond, "clip_vision")
    g.link(gets["COARSE"], 0, cond, "mesh")
    g.link(gets["NORMALS"], 0, cond, "front_image")
    g.link(gets["CROP_MASK"], 0, cond, "front_mask")
    ks = g.node("KSampler", (x, y0 + 210), (380, 300), [("seed", 777), ("control_after_generate", "fixed"), ("steps", 15), ("cfg", 4.0),
                                                        ("sampler_name", "lcm"), ("scheduler", "simple"), ("denoise", 1.0)], what="refines it at 1024: 15 steps")
    g.link(gets["D3D_1024"], 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(cond, 1, ks, "negative")
    g.link(cond, 2, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    up = g.node("Direct3DV3UpsampleStage", (x, y0 + 550), (380, 110), [("resolution", "1536")], what="DETAIL 1536: up to 1536")
    g.link(cond, 0, up, "positive")
    g.link(ks, 0, up, "samples")
    ks2 = g.node("KSampler", (x, y0 + 700), (380, 300), [("seed", 777), ("control_after_generate", "fixed"), ("steps", 15), ("cfg", 4.0),
                                                         ("sampler_name", "lcm"), ("scheduler", "simple"), ("denoise", 1.0)], what="refines it at 1536: 15 steps")
    g.link(gets["D3D_1536"], 0, ks2, "model")
    g.link(up, 0, ks2, "positive")
    g.link(up, 1, ks2, "negative")
    g.link(up, 2, ks2, "latent_image")
    g.link(gets["SEED"], 0, ks2, "seed", "INT")
    cx = x + 420
    pick = switch(g, (cx, y0), "DETAIL 1536? : 1024", ks2, ks, gets["IS_1536"], w=380)
    dec = g.node("Direct3DV3Decode", (cx, y0 + 140), (380, 60), [], what="→ the fine mesh")
    g.link(pick, 0, dec, "samples")
    remesh = g.node("RemeshMesh", (cx, y0 + 240), (380, 330),
                    [("resolution", 1024), ("sign_mode", "solid"), ("sign_mode.fill", 20.0), ("sign_mode.qef", False), ("band", 1.0), ("project_back", 0.0),
                     ("fix_poles", False), ("smooth_iters", 0), ("drop_small_components", 0.01), ("precluster_max_verts", 20000000)],
                    what="one solid, holes up to FILL closed, pieces below SMALL PARTS dropped")
    g.link(dec, 0, remesh, "mesh")
    g.link(gets["REMESH_RES"], 0, remesh, "resolution", "INT")
    g.link(gets["FILL"], 0, remesh, "sign_mode.fill", "FLOAT")
    g.link(gets["SMALL_PARTS"], 0, remesh, "drop_small_components", "FLOAT")
    dec2 = g.node("DecimateMesh", (cx, y0 + 610), (380, 110), [("target_face_count", 700000), ("placement_mode", "midpoint")], what="down to FACES triangles")
    g.link(remesh, 0, dec2, "mesh")
    g.link(gets["FACES"], 0, dec2, "target_face_count", "INT")
    clean = g.node("CleanMesh", (cx, y0 + 760), (380, 80), [("weld_tolerance", 1e-5)], what="watertight: every edge shared by exactly two faces")
    g.link(dec2, 0, clean, "mesh")
    dx = cx + 420
    pv = preview3d(g, (dx, y0), dec, "the fine shape (Direct3D-V3)")
    pv2 = preview3d(g, (dx, y0 + 720), clean, "cleaned, watertight (no colour yet)")
    return [cond, ks, up, ks2, pick, dec, remesh, dec2, clean, *pv, *pv2, g.set_("SOLID", clean, 0, (cx, y0 + 880))]


fine_step = body_step("Fine shape (Direct3D-V3) and watertight", """*Direct3D-V3 1.1* refines the coarse shape into fine geometry at **1024** (**DETAIL 1536** adds a second pass: finer, slower). Its output is never clean enough to print, so *Remesh* rebuilds it as **one solid** (closing holes up to **FILL**, dropping loose bits below **SMALL PARTS**), *Decimate* brings it to **FACES** triangles and *Clean Mesh* makes it **watertight**: every edge shared by exactly two faces, as a slicer wants.""",
                      ["D3D_1024", "D3D_1536", "D3D_VISION", "COARSE", "NORMALS", "CROP_MASK", "IS_1536", "REMESH_RES", "FILL", "SMALL_PARTS", "FACES", "SEED"],
                      fine, h=220)


# ============================================================================
# ⑦ Texture: UltraTex paints 6 views, baked to TEXTURE SIZE
# ============================================================================

def texture(g, x, y0, gets):
    cam = g.node("Pixal3DCameraInfo", (x, y0), (380, 110), [("fov", 49.13), ("multi_view", False)], what="the camera Pixal3D assumed")
    g.link(gets["FOV"], 0, cam, "fov", "FLOAT")
    orbit = g.node("CreateCameraOrbit", (x, y0 + 150), (380, 200), [("count", 4), ("yaw", 360.0), ("pitch", 0.0), ("poles", "top and bottom")],
                   what="6 views: front, right, back, left, top, bottom")
    g.link(cam, 0, orbit, "camera_info")
    uv = g.node("UnwrapMesh", (x, y0 + 390), (380, 170), [("segmenter", "pec"), ("resolution", 4096), ("padding", 1), ("weld_distance", 0.0)],
                what="UV unwrap for a TEXTURE SIZE texture")
    g.link(gets["SOLID"], 0, uv, "mesh")
    g.link(gets["TEXTURE_SIZE"], 0, uv, "resolution", "INT")
    rend = g.node("RenderMesh", (x, y0 + 600), (380, 170), [("mode", "world normal"), ("width", 1024), ("height", 1024), ("background", "#ffffff")],
                  what="renders the 6 views' normals at VIEW SIZE")
    g.link(uv, 0, rend, "mesh")
    g.link(orbit, 0, rend, "camera_info")
    g.link(gets["VIEW_SIZE"], 0, rend, "width", "INT")
    g.link(gets["VIEW_SIZE"], 0, rend, "height", "INT")
    ref = g.node("ImageScale", (x, y0 + 810), (380, 150), [("upscale_method", "lanczos"), ("width", 1024), ("height", 1024), ("crop", "disabled")],
                 what="the picture at VIEW SIZE (the reference)")
    g.link(gets["CROP"], 0, ref, "image")
    g.link(gets["VIEW_SIZE"], 0, ref, "width", "INT")
    g.link(gets["VIEW_SIZE"], 0, ref, "height", "INT")
    cx = x + 420
    cond = g.node("UltraTexConditioning", (cx, y0), (380, 200), [("extra_views", "off")], what="UltraTex: the normals, the masks and your picture as the front",
                  sockets=[{"name": "conditioning", "type": "CONDITIONING"}, {"name": "vae", "type": "VAE"}, {"name": "normals", "type": "IMAGE"},
                           {"name": "masks", "type": "MASK"}, {"name": "reference", "type": "IMAGE"}, {"name": "reference_mask", "type": "MASK", "shape": 7}])
    g.link(gets["TEX_EMPTY"], 0, cond, "conditioning")
    g.link(gets["TEX_VAE"], 0, cond, "vae")
    g.link(rend, 0, cond, "normals")
    g.link(rend, 1, cond, "masks")
    g.link(ref, 0, cond, "reference")
    g.link(gets["CROP_MASK"], 0, cond, "reference_mask")
    lat = g.node("EmptyFlux2LatentImage", (cx, y0 + 240), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 6)], what="6 empty views")
    g.link(gets["VIEW_SIZE"], 0, lat, "width", "INT")
    g.link(gets["VIEW_SIZE"], 0, lat, "height", "INT")
    ks = g.node("KSampler", (cx, y0 + 410), (380, 300), [("seed", 1), ("control_after_generate", "fixed"), ("steps", 4), ("cfg", 1.0),
                                                         ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="paints the 6 views: 4 steps")
    g.link(gets["TEX_MODEL"], 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(cond, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    dec = g.node("VAEDecode", (cx, y0 + 750), (380, 60), [], what="→ the painted views")
    g.link(ks, 0, dec, "samples")
    g.link(gets["TEX_VAE"], 0, dec, "vae")
    dx = cx + 420
    bake = g.node("BakeTextureFromViews", (dx, y0), (380, 170), [("resolution", 4096), ("blend_exponent", 4.0), ("fill_unseen", True)],
                  what="bakes the views onto the UVs")
    g.link(uv, 0, bake, "mesh")
    g.link(dec, 0, bake, "images")
    g.link(gets["TEXTURE_SIZE"], 0, bake, "resolution", "INT")
    g.link(orbit, 0, bake, "camera_info")
    apply_ = g.node("ApplyTextureToMesh", (dx, y0 + 210), (380, 90), [], what="the mesh with its colour")
    g.link(uv, 0, apply_, "mesh")
    g.link(bake, 0, apply_, "base_color")
    views = g.node("PreviewImage", (dx + 420, y0), (420, 420), [], what="the painted views")
    tex = g.node("PreviewImage", (dx + 420, y0 + 460), (420, 420), [], what="the texture")
    g.link(dec, 0, views, "images")
    g.link(bake, 0, tex, "images")
    final = switch(g, (dx, y0 + 340), "TEXTURE on? coloured : the plain solid", apply_, gets["SOLID"], gets["TEXTURE"], w=380)
    return [cam, orbit, uv, rend, ref, cond, lat, ks, dec, bake, apply_, views, tex, final, g.set_("ALBEDO", bake, 0, (dx, y0 + 480)),
            g.set_("FINAL_MESH", final, 0, (dx, y0 + 530))]


texture_step = body_step("Texture (UltraTex, TEXTURE on)", """*UltraTex* (SIGGRAPH Asia 2026) turns FLUX.2 Klein base 9B into a texture painter: it renders the solid's normals from **6 views** (4 around, top, bottom) at **VIEW SIZE**, paints all six at once with your picture as the front (4 steps), and *Bake Texture From Views* projects them onto the UV map at **TEXTURE SIZE**. **TEXTURE off** skips all of it (a plain mesh to print in one colour).""",
                         ["SOLID", "CROP", "CROP_MASK", "FOV", "TEXTURE", "TEXTURE_SIZE", "VIEW_SIZE", "TEX_MODEL", "TEX_VAE", "TEX_EMPTY", "SEED"], texture, h=200)


# ============================================================================
# ⑧ Result: GLB, STL, coloured OBJ
# ============================================================================

def result_step(g, x, y, num):
    names = ["FINAL_MESH", "SOLID", "PRINT_SIZE", "COLOURS"]
    gets = {n: g.get(n, (x, 270 + i * 50)) for i, n in enumerate(names)}
    bx = x + 270
    glb = g.node("SaveGLB", (bx, 270), (700, 700), [("filename_prefix", "3d/image-to-3d")], what="the GLB (games, Blender, 3D viewers): output/3d/")
    g.link(gets["FINAL_MESH"], 0, glb, "mesh")
    stl = g.node("SaveMeshSTL", (bx, 1010), (380, 150), [("filename_prefix", "3d/image-to-3d"), ("y_up_to_z_up", True), ("size_mm", 100.0)],
                 what="the STL to print in one colour, PRINT SIZE mm tall/wide")
    g.link(gets["SOLID"], 0, stl, "mesh")
    g.link(gets["PRINT_SIZE"], 0, stl, "size_mm", "FLOAT")
    obj = g.node("SaveMeshOBJ", (bx, 1200), (380, 260), [("filename_prefix", "3d/image-to-3d"), ("y_up_to_z_up", True), ("max_colors", 8), ("color_smoothing", 5),
                                                         ("min_region_mm2", 25.0), ("size_mm", 100.0), ("color_detail_mm", 0.4)],
                 what="the OBJ + MTL in COLOURS flat colours (multi-filament printing)")
    g.link(gets["FINAL_MESH"], 0, obj, "mesh")
    g.link(gets["PRINT_SIZE"], 0, obj, "size_mm", "FLOAT")
    g.link(gets["COLOURS"], 0, obj, "max_colors", "INT")
    note = flow_note(g, x, 0, 970, """Saved in **output/3d/**: the **GLB** (textured, for games, Blender and 3D viewers; drag it in the viewer above), the **STL** (geometry only, scaled so the longest side is **PRINT SIZE** mm, Z up for slicers) and the **OBJ + MTL** with the texture reduced to **COLOURS** flat colours, one per filament (experimental).""", h=220)
    members = [note, *gets.values(), glb, stl, obj]
    g.group(f"{num} Result", members, G_RESULT)
    return members


# ============================================================================
# The workflow
# ============================================================================

def image3d_workflow():
    rows = [
        ("Your picture", """**MODE**:
- **3D from my picture**: **IMAGE** becomes a 3D model. One object or figure, whole, on a plain background, seen **at eye level** (a view from above makes the model lean), works best: a product shot, a figurine, a prop, a character in a clear pose. The background is cut away for you. Glass comes out opaque.
- **Create the picture first**: FLUX 3 Klein draws it from **PROMPT** (on white, whole, at eye level), then it becomes 3D.

The example: the black dragon of 3-passes/layers, turned into a painted statue in **2-edit/edit** (Qwen Image 2.1, *Everything new*: *a collectible painted resin diorama of this dragon on a broken tower…*). `statue_knight.png` is a second one, the black Knight. Any character you have works the same way.""", 700,
         [("MODE", "CustomCombo", 110, combo(MODES, 0), "your picture, or draw one first", [("MODE", 1)]),
          ("IMAGE", "LoadImage", 440, [("image", "statue_dragon.png"), ("upload", "image")], "the picture to turn into 3D", [("IMAGE", 0)])]),
        ("What to create (CREATE)", """**PROMPT**: the object to draw: what it is, its shape, materials and colours. The helper adds *whole, centred, on white, no shadows* for you.

**SUBJECT**: ready-made ideas: a dragon skull, a dragon on a ruined tower, the Dragon Hunter as a figure, the Bone Oracle's mask. Their words are added to yours.""", 560,
         [("PROMPT", "PrimitiveStringMultiline", 200, [("value", "")], "the object to draw (CREATE)", None),
          ("SUBJECT", "CustomCombo", 110, combo([n for n, _ in SUBJECTS]), "adds its words to the prompt", None)]),
        helper_row("Type *a dragon skull* and it writes the picture a 3D model needs: one object, whole, on white, at eye level. Only used in **Create the picture first**.", "Local"),
        ("The shape", """**DETAIL**: **1024** (about 2 minutes) or **1536** (a second refining pass: finer, slower).

**FACES**: how many triangles the model keeps (700 000 = fine detail; 200 000 for games, smaller files).

**FILL**: the biggest opening the remesh closes. **20** for whole objects and figures; about **5** for busts and things cut off at the bottom (at 20 their open base stays open, a paper-thin shell).

**SMALL PARTS**: loose bits smaller than this are dropped (floaters). Set **0** if thin details (a chain, a flag) go missing.""", 760,
         [("DETAIL", "CustomCombo", 110, combo(DETAILS, 0), "1024 or 1536", [("DETAIL", 1)]),
          ("FACES", "PrimitiveInt", 70, [("value", 700000)], "triangles to keep", None),
          ("FILL", "PrimitiveFloat", 70, [("value", 20.0)], "20 whole objects, 5 busts", None),
          ("SMALL_PARTS", "PrimitiveFloat", 70, [("value", 0.01)], "0 keeps every piece", None)]),
        ("The texture", """**TEXTURE**: on = UltraTex paints the colour (about 2 more minutes); off = a plain model (enough for one-colour printing).

**TEXTURE SIZE**: the texture map's pixels (4096 = 4K).

**VIEW SIZE**: the size of each of the 6 painted views (1024; 2048 is sharper and much slower).""", 520,
         [("TEXTURE", "PrimitiveBoolean", 70, [("value", True)], "on = paint the colour", None),
          ("TEXTURE_SIZE", "PrimitiveInt", 70, [("value", 4096)], "pixels of the texture", None),
          ("VIEW_SIZE", "PrimitiveInt", 70, [("value", 1024)], "pixels of each view", None)]),
        ("For printing", """**PRINT SIZE**: the longest side in millimetres, for the STL and the OBJ.

**COLOURS**: the OBJ's flat colours, one per filament you print with (0–15; with TEXTURE off it has one).

**SEED**: same number = same model; change it for another take.""", 520,
         [("PRINT_SIZE", "PrimitiveFloat", 70, [("value", 100.0)], "millimetres, longest side", None),
          ("COLOURS", "PrimitiveInt", 70, [("value", 8)], "filament colours (OBJ)", None),
          ("SEED", "PrimitiveInt", 100, [("value", 777), ("control_after_generate", "fixed")], "same number = same model", None)])]
    return house_workflow(
        rows,
        models_hood(loaders, texts=[
            ("HELPER_INSTRUCTIONS", helper_text("image_to_3d_helper"), "HELPER INSTRUCTIONS: what the helper is told (one object, whole, on white)"),
            ("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per subject, SUBJECT · Name:: the words")]),
        [prepare_step, describe_step, picture_step, read_step, coarse_step, fine_step, texture_step, result_step],
        """# Image to 3D · Pixal3D, Direct3D-V3, UltraTex

One picture becomes a **textured, watertight 3D model**: a **GLB** for games, Blender and 3D viewers, an **STL** and a coloured **OBJ** ready for a 3D printer's slicer. Or let FLUX 3 Klein **draw the picture first** from a prompt.

Three models in a row: **Pixal3D** builds the coarse shape for the picture's own camera, **Direct3D-V3** refines it into fine geometry, and **UltraTex** paints a 4K texture from six views. In between, the mesh is rebuilt as one solid and made watertight (every edge shared by exactly two faces), which a slicer needs and these models never give on their own.

**~42 GB** of models, all bf16 (`make install W=11-3d/image-to-3d`). About **4–5 minutes** on a 3090 with the texture.

## Read it left to right
1. **CONTROL PANEL**: your picture (or a prompt), the shape, the texture, printing.
2. **① Prepare** → **② Describe it** (CREATE only) → **③ The picture** (cut out, cropped) → **④ Read it** (MoGe: camera and normals) → **⑤ Coarse shape** → **⑥ Fine shape and watertight** → **⑦ Texture** → **⑧ Result** (`output/3d/`).

## Look at it
Each step has a **3D preview**: drag to turn it. The GLB opens in Blender, Windows 3D Viewer, or online viewers; the STL in any slicer (Bambu Studio, Orca, PrusaSlicer, Cura).""",
        next_note="""## Next →

- **A better picture first**: **1-create** (a figurine or product on white), or **2-edit/edit** to put a character in a pose.
- **Animate a character** as sprites: **10-game/sprite-animation**.
- **New light on the picture**: **2-edit/studio-light**.""",
        built="""## How this was built

From bentay85's *ComfyUI-3DPrintNodes* workflow *pixal3d-direct3d-ultratex* (MIT), same pipeline and settings: Pixal3D (12 + 20 steps, CFG 7.5 with CFG Override and Rescale CFG), Direct3D-V3 at 1024 (15 steps, lcm), Remesh *solid* fill 20 → Decimate 700 000 → *Clean Mesh*, UltraTex (sparse attention, distillation LoRA 0.5 + albedo LoRA, 4 steps, 6 views at 1024, a 4K bake). Kept from the pack: *Clean Mesh*, *Crop Image to Mask (Native Size)*, *Pixal3D Camera Info*, *Save Mesh as STL / OBJ*.

Changed: every model in **bf16** (the original: int8), **Direct3D-V3 1.1** (newer than its 1.0), **BiRefNet v2**; the bypassed 1536 stage is the **DETAIL** switch (the remesh grid follows it, as its note asked by hand); **TEXTURE** off skips UltraTex; the Preview nodes it used as pass-throughs are direct links. Added: the STL and the coloured OBJ for printing, **PRINT SIZE**, **COLOURS**, and **Create the picture first** with the prompt helper and ready-made subjects.

**Try this**: FILL 5 for a bust; SMALL PARTS 0 if a thin part disappears; FACES 200 000 for a game asset; DETAIL 1536 for a print.""",
        license_=LICENSE)


def build():
    return [(WORKFLOWS / "11-3d/image-to-3d" / FILE, image3d_workflow())]
