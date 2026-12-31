# /// script
# requires-python = "==3.11.*"
# dependencies = ["bpy==5.0.*", "pillow", "imageio-ffmpeg"]
# ///
"""Render a 3D animation as the pose video that 10-game/sprite-animation follows (FOLLOW ANIMATION).

  uv run tools/rig/render_rig.py CHARACTER.glb --list
  uv run tools/rig/render_rig.py CHARACTER.glb Punch_Cross out/punch [--seconds 1] [--room 1.4] [--size 640] [--facing right]
  uv run tools/rig/render_rig.py CHARACTER.glb Sitting_Idle_Loop out/sit --still [--at 0.5] [--facing three-quarter]

No Blender install needed: uv fetches Blender's Python module (bpy) the first time (~400 MB).
Reads .glb / .gltf / .fbx with a Quaternius (DEF-…) or Mixamo (mixamorig:…) skeleton.

Writes:
  out/punch.mp4       the pose video: an OpenPose-style skeleton on black, 24 fps, a length MiniMax H3 accepts (17k + 5 frames,
                      at least 39: a short move plays slower, which the sprite frames can speed up again)
  out/punch_pose.png  the first pose as a grey figure on magenta: put your character in this pose in 2-edit/edit-ideogram
                      (IMAGE = this, REFERENCE 1 = your character, PRESET "Character from REFERENCE 1 in this pose")

The camera is orthographic, level and side-on, and the first pose is framed exactly as the sprite workflow frames your
character (Crop Image to Mask: the figure's box, times ROOM, centred in a square), so the skeleton lands on the character
when ROOM and VIDEO SIZE match the workflow's.

--still writes only OUT_pose.png and OUT_skeleton.png: one moment of the move (--at, 0 = its start, 1 = its end) as a clay
mannequin on grey and as an OpenPose skeleton, 1024 px, seen from --facing front, three-quarter, right or left. The
skeleton is the pose picture for 2-edit/edit-ideogram (PRESET "Person into this scene, in this pose": IMAGE = the scene,
REFERENCE 1 = who, REFERENCE 2 = OUT_skeleton.png); with the mannequin, the person took on its padded shoulders.
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import bpy
import imageio_ffmpeg
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image, ImageDraw

FPS = 24
# OpenPose's 18 points from each rig's bones: (bone, "head" or "tail")
BONES = {
    "quaternius": {"neck": "DEF-neck", "head": "DEF-head", "r_shoulder": "DEF-upper_arm.R", "r_elbow": "DEF-forearm.R", "r_wrist": "DEF-hand.R",
                   "l_shoulder": "DEF-upper_arm.L", "l_elbow": "DEF-forearm.L", "l_wrist": "DEF-hand.L", "r_hip": "DEF-thigh.R", "r_knee": "DEF-shin.R",
                   "r_ankle": "DEF-foot.R", "l_hip": "DEF-thigh.L", "l_knee": "DEF-shin.L", "l_ankle": "DEF-foot.L"},
    "mixamo": {"neck": "mixamorig:Neck", "head": "mixamorig:Head", "r_shoulder": "mixamorig:RightArm", "r_elbow": "mixamorig:RightForeArm",
               "r_wrist": "mixamorig:RightHand", "l_shoulder": "mixamorig:LeftArm", "l_elbow": "mixamorig:LeftForeArm", "l_wrist": "mixamorig:LeftHand",
               "r_hip": "mixamorig:RightUpLeg", "r_knee": "mixamorig:RightLeg", "r_ankle": "mixamorig:RightFoot", "l_hip": "mixamorig:LeftUpLeg",
               "l_knee": "mixamorig:LeftLeg", "l_ankle": "mixamorig:LeftFoot"},
}
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLOURS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170),
           (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def grid(frames):
    """The nearest length MiniMax H3 takes: 17k + 5, at least 39. The model works in steps of 17 frames, so a 22-frame clip
    is only two of them: too few for a punch to happen (we got a character standing still)."""
    return max(39, 17 * round((frames - 5) / 17) + 5)


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.suffix.lower() == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    scene = bpy.context.scene
    arm = next((o for o in scene.objects if o.type == "ARMATURE"), None)
    # only the meshes the skeleton moves (files often carry props or markers too)
    meshes = [o for o in scene.objects if o.type == "MESH" and arm is not None
              and (o.parent == arm or any(md.type == "ARMATURE" and md.object == arm for md in o.modifiers))]
    if arm is None or not meshes:
        sys.exit("✗ no armature with a mesh in this file")
    names = set(arm.pose.bones.keys())
    rig = next((k for k, m in BONES.items() if set(m.values()) <= names), None)
    if rig is None:
        sys.exit(f"✗ unknown skeleton (not Quaternius or Mixamo). Its bones: {', '.join(sorted(names)[:40])}")
    return scene, arm, meshes, BONES[rig]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("animation", nargs="?")
    ap.add_argument("out", nargs="?", type=Path, help="output path without extension (writes OUT.mp4 and OUT_pose.png)")
    ap.add_argument("--list", action="store_true", help="list the animations and their lengths")
    ap.add_argument("--seconds", type=float, help="length of the clip (default: the animation's own, at least 1.6 s; loops repeat to about 2 s)")
    ap.add_argument("--room", type=float, default=1.4, help="ROOM in the sprite workflow (default 1.4)")
    ap.add_argument("--size", type=int, default=640, help="VIDEO SIZE in the sprite workflow (default 640)")
    ap.add_argument("--facing", choices=("right", "left", "front", "three-quarter"), default=None,
                    help="where the camera stands (default: right for a video, three-quarter for --still)")
    ap.add_argument("--still", action="store_true", help="only a pose picture of one moment (for 2-edit/edit-ideogram)")
    ap.add_argument("--at", type=float, default=0.0, help="--still: the moment, 0 = the start of the move, 1 = its end")
    a = ap.parse_args()
    if a.facing is None:
        a.facing = "three-quarter" if a.still else "right"
    if a.still:
        a.size = a.size if a.size != 640 else 1024
        a.room = a.room if a.room != 1.4 else 1.3

    scene, arm, meshes, bones = load(a.file)
    if a.list or not a.animation:
        for act in sorted(bpy.data.actions, key=lambda x: x.name):
            f0, f1 = act.frame_range
            print(f"{act.name:32s} {(f1 - f0) / scene.render.fps:5.2f} s")
        return
    if a.out is None:
        sys.exit("✗ give an output path, e.g. out/punch")
    act = bpy.data.actions.get(a.animation)
    if act is None:
        sys.exit(f"✗ no animation '{a.animation}' (see --list)")
    ad = arm.animation_data or arm.animation_data_create()
    ad.action = act
    if getattr(act, "slots", None) and len(act.slots):
        ad.action_slot = act.slots[0]
    f0, f1 = act.frame_range
    clip_s = (f1 - f0) / scene.render.fps
    loop = "loop" in act.name.lower()
    if loop:
        cycles = max(1, round((a.seconds or 2.0) / clip_s))
        frames = grid(cycles * clip_s * FPS) if not a.seconds else grid(a.seconds * FPS)
    else:
        cycles = 0
        frames = grid((a.seconds or clip_s) * FPS)

    def src(i):
        t = i / (frames - 1)
        if loop:   # the last frame lands back on the first pose
            return f0 + ((t * cycles) % 1.0) * (f1 - f0) if i < frames - 1 else f0
        return f0 + t * (f1 - f0)

    def go(i):
        f = f0 + min(max(a.at, 0.0), 1.0) * (f1 - f0) if a.still else src(i)
        scene.frame_set(int(f), subframe=f - int(f))

    # camera: orthographic, level, from the character's side
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    scene.collection.objects.link(cam)
    scene.camera = cam
    az = math.radians({"right": 90, "left": -90, "front": 0, "three-quarter": 35}[a.facing])   # glTF/FBX characters face -Y in Blender
    look = Vector((-math.sin(az), -math.cos(az), 0.0))       # from the camera towards the character is -look
    cam.rotation_euler = (math.pi / 2, 0, math.atan2(look.x, -look.y))
    bpy.context.view_layer.update()
    right = cam.matrix_world.to_3x3() @ Vector((1, 0, 0))
    up = Vector((0, 0, 1))

    # frame the FIRST pose like Crop Image to Mask: square = the figure's box × ROOM, centred on the box
    go(0)
    deps = bpy.context.evaluated_depsgraph_get()
    xs, zs, pts = [], [], []
    for m in meshes:
        ev = m.evaluated_get(deps)
        me = ev.to_mesh()
        for v in me.vertices:
            p = m.matrix_world @ v.co
            xs.append(p.dot(right))
            zs.append(p.dot(up))
            pts.append(p)
        ev.to_mesh_clear()
    cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
    middle = sum(pts, Vector()) / len(pts)
    depth_c = middle.dot(look)
    cam.location = right * cx + up * cz + look * (depth_c + 20.0)
    cam.data.ortho_scale = max(max(xs) - min(xs), max(zs) - min(zs)) * a.room
    cam.data.clip_start, cam.data.clip_end = 0.1, 60
    scene.render.resolution_x = scene.render.resolution_y = a.size
    bpy.context.view_layer.update()

    def keypoints():
        mw = arm.matrix_world
        h = lambda k: mw @ arm.pose.bones[bones[k]].head
        t = lambda k: mw @ arm.pose.bones[bones[k]].tail
        head_mid = (h("head") + t("head")) / 2
        lsh, rsh = h("l_shoulder"), h("r_shoulder")
        side = (lsh - rsh).normalized()
        fwd = (lsh - rsh).cross(up).normalized()
        hl = (t("head") - h("head")).length
        nose = head_mid + fwd * hl * 0.55
        lift = up * hl * 0.12
        p3 = [nose, h("neck"), rsh, h("r_elbow"), h("r_wrist"), lsh, h("l_elbow"), h("l_wrist"), h("r_hip"), h("r_knee"), h("r_ankle"),
              h("l_hip"), h("l_knee"), h("l_ankle"), nose - side * hl * 0.18 + lift, nose + side * hl * 0.18 + lift,
              head_mid - side * hl * 0.45, head_mid + side * hl * 0.45]
        out = []
        for p in p3:
            c = world_to_camera_view(scene, cam, p)
            out.append((c.x * a.size, (1 - c.y) * a.size, c.z))
        return out

    def draw(kp):
        im = Image.new("RGB", (a.size, a.size))
        d = ImageDraw.Draw(im)
        w = max(3, a.size // 110)
        for k in sorted(range(len(LIMBS)), key=lambda k: -(kp[LIMBS[k][0]][2] + kp[LIMBS[k][1]][2])):   # far limbs first
            i, j = LIMBS[k]
            d.line([kp[i][:2], kp[j][:2]], fill=tuple(int(c * 0.6) for c in COLOURS[k]), width=w * 2)
        for i, p in enumerate(kp):
            d.ellipse([p[0] - w, p[1] - w, p[0] + w, p[1] + w], fill=COLOURS[i])
        return im

    a.out.parent.mkdir(parents=True, exist_ok=True)
    video = a.out.with_suffix(".mp4")
    if a.still:
        frames = 0
    ff = None if a.still else subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{a.size}x{a.size}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12",
                           str(video)], stdin=subprocess.PIPE)
    if a.still:   # the same moment as an OpenPose skeleton: no body shape for the model to copy
        go(0)
        skeleton = a.out.parent / f"{a.out.name}_skeleton.png"
        draw(keypoints()).save(skeleton)
    if not a.still:
        for i in range(frames):
            go(i)
            ff.stdin.write(draw(keypoints()).tobytes())
        ff.stdin.close()
        if ff.wait():
            sys.exit("✗ ffmpeg failed")

    # the first pose (or the --still moment) as a grey clay figure on magenta, or on grey for --still (shaded by distance to the camera)
    go(0)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.device = "CPU"
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = True
    mat = bpy.data.materials.new("clay")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    camd, rng = nt.nodes.new("ShaderNodeCameraData"), nt.nodes.new("ShaderNodeMapRange")
    em, outn = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
    half = cam.data.ortho_scale / 2
    rng.inputs["From Min"].default_value, rng.inputs["From Max"].default_value = 20.0 - half * 0.4, 20.0 + half * 0.4
    rng.inputs["To Min"].default_value, rng.inputs["To Max"].default_value = 0.8, 0.35
    nt.links.new(camd.outputs["View Z Depth"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], outn.inputs["Surface"])
    for o in scene.objects:
        if o.type == "MESH" and o not in meshes:
            o.hide_render = True
    for m in meshes:
        m.data.materials.clear()
        m.data.materials.append(mat)
    png = a.out.parent / f"{a.out.name}_pose.png"
    scene.render.filepath = str(png)
    bpy.ops.render.render(write_still=True)
    fig = Image.open(png).convert("RGBA")
    bg = Image.new("RGBA", fig.size, (128, 128, 128, 255) if a.still else (255, 0, 255, 255))
    Image.alpha_composite(bg, fig).convert("RGB").save(png)
    if a.still:
        print(f"✓ {png} and {skeleton.name} ({act.name} at {a.at:.2f}, from the {a.facing})")
        return
    print(f"✓ {video} ({frames} frames, {frames / FPS:.2f} s{', ' + str(cycles) + ' cycle(s), loops' if loop else ''})")
    print(f"✓ {png}")


if __name__ == "__main__":
    main()
