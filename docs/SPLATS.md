# Gaussian splats: what runs in ComfyUI and what runs in Blender

A **Gaussian splat** is a 3D scene made of hundreds of thousands of soft coloured dots. It looks like a photo from every side, but it's hard to edit, light or print. A **mesh** (`11-3d/image-to-3d`) is the opposite: it's a solid surface for games, 3D printing and modelling.

| You have | You want | Use | Runs in |
|---|---|---|---|
| **one picture** of a person, creature or object | a splat of it, from every side | `11-3d/image-to-splat` (H3 Image to Splat) | **ComfyUI** |
| **your own video or photos**, filmed around something | a splat of the real place or thing | **SkySplat** | **Blender 5.0+** |
| **a splat** (any `.ply`) | to cut one thing out, or remove it | **SAM3 Splat Segmentation** | **Blender 5.3** for the screen, **ComfyUI** for the AI |

SkySplat and SAM3 Splat Segmentation are Blender add-ons with no ComfyUI nodes, so there's no workflow for them here. We haven't tried either yet: what follows comes from their own instructions (read on 2026-12-27).

## H3 Image to Splat (in this repo)

Two files, run in order:

1. **1 Image to splat**: MiniMax H3 puts your subject in an empty grey space and films it from four heights. A splat is then trained on that footage.
2. **2 Polish the splat** (optional): the orbits are redrawn at 2 megapixels and the splat is trained again.

**Before the first run**, on the GPU machine:

```bash
sudo pacman -S cuda                      # Manjaro/Arch: the CUDA compiler, about 6 GB
make install W=11-3d/image-to-splat      # node packs and models
```

Then restart ComfyUI. The first run also builds the trainer and downloads VGGT-1B (5 GB).

- **Time**: the author measured 18–22 minutes per file on an RTX 5090 with 32 GB. We haven't run it on the RTX 3090 (24 GB): expect much longer, and it may run out of memory.
- **Licence**: VGGT-1B, which finds the cameras, is **non-commercial** (CC-BY-NC 4.0).
- The back, the top and the underside are **invented** by the model. For a real object, film it and use SkySplat.

Source: [ComfyUI-H3-Splat](https://github.com/tazmannner/ComfyUI-H3-Splat) by tazmannner (MIT).

## SkySplat: your own footage → a splat (Blender)

A Blender add-on by kyjohnso (MIT) with its own node editor. It takes frames from your videos and photos, **COLMAP** works out where the camera was, and **Brush** trains the splat.

**You need** Blender 5.0 or newer (**5.3** to see the splat inside Blender) and COLMAP (on a Mac: `brew install colmap`; it isn't in Manjaro's own repositories). Brush comes with the add-on; on Mac and Linux you have to make it executable (the README has the commands).

**The steps**, in the SkySplat node editor (**Shift+A → SkySplat**):

1. **Video** → **Frame Extract**, or **Frames Folder** for photos. **Merge Frames** puts several videos and photos into one splat.
2. **COLMAP Reconstruct**. If the scene comes out tilted, fix it with **Transform COLMAP**.
3. **Brush Dataset** → **Brush Train** → **Splat Output** (the `.ply`) → **Load Splat**.

**Filming tips** (general advice for this kind of capture): walk slowly all the way round, at two or three heights, with lots of overlap. Keep the light and exposure the same. Avoid motion blur, moving people, mirrors and glass.

It also makes an animated Blender camera that matches your video, useful for adding CG to the shot.

Links: [skysplat.org](https://skysplat.org) · [GitHub](https://github.com/kyjohnso/skysplat_blender)

## SAM3 Splat Segmentation: cut things out of a splat (Blender + ComfyUI)

A Blender 5.3 add-on by chrisrogers3d (MIT). Type a word (*excavator*) or click on the splat, and it marks the dots that belong to that thing. You can then move, hide, delete or export it as its own object. Useful for taking a tripod or a passer-by out of a scan.

ComfyUI does the AI part with its built-in SAM 3 nodes, so **your GPU machine can do the work while Blender runs on another computer**.

**You need** Blender 5.3, ComfyUI 0.37 or newer, and `sam3.1_multiplex_fp16.safetensors` (1.75 GB, from [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1)) in `models/checkpoints`. This repo's `6-mattes` workflows already download it, into a `sam` subfolder: set the add-on's **Checkpoint** field to `sam/sam3.1_multiplex_fp16.safetensors`.

**The steps**:

1. Install the release file `splat_sam3_seg-<version>.zip` (not GitHub's *Source code* zip: Blender can't load that one).
2. In **Settings > ComfyUI**, change the address from `http://127.0.0.1:8188` to yours: `http://<GPU machine>:7860` with this repo. The button next to it tests the connection.
3. Select the splat, press **N**, open **SAM3 Splat**. Under **Segments** press **+**, choose **Text**, type the word, press **Segment Splat**.
4. Fix mistakes with positive and negative clicks, then **Extract**.

There's also a [version that runs in Chrome or Edge](https://chrisrogers3d.graphics/sam3splatwebgpu/), with no Blender or ComfyUI.

Link: [GitHub](https://github.com/chrisrogers3d/sam3_3d_blender53_splat)

## Using them together

- **Picture → splat → Blender**: run `11-3d/image-to-splat`, then bring `splat_upright.ply` into Blender 5.3.
- **Real place + invented character**: film the place (SkySplat), make the character here, and put both in one Blender scene.
- **Clean up a scan**: SkySplat first, then SAM3 Splat Segmentation to remove what shouldn't be there.
- **Splat → mesh**: ComfyUI's own *Get Splat* → *Extract Mesh from Splat*.
