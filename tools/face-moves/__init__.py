"""Face Moves: a written list of expressions → a video of a grey 3D head performing them, inside ComfyUI.

The head, the expressions and the drawing are PixelEasel's free face kit (make_face_video.py, around Google's GNM Head,
Apache 2.0). The kit is not copied here: `make install` puts the author's own face_kit.zip and Google's gnm_head.npz in
models/face_kit/, and this file checks the zip, unpacks it and calls it. What is added: it reads what a language model
wrote (and mends small mistakes instead of stopping), and it describes the moves in words, muscle by muscle, because
MiniMax H3 follows the head much better when the text says the same thing.
"""
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths

KIT_SHA = "200e7e9d58d5a97328644d2a0850192e6bdbe0f3628bd0833fa47622dfc1f4b3"
KIT_URL = "https://drive.google.com/file/d/1vFjDoYa50fy3a7nchRpU2VU8zF7kn92u"
FACE_MAX, HEAD_MAX = 1.4, {"turn": 35, "nod": 14, "tilt": 14, "look_side": 22, "look_up": 12}

# How each expression reads in words: muscles, not emotions. (soft, strong)
WORDS = {
    "smile_wide": ("the corners of the mouth lift into a smile", "the mouth spreads into a very wide smile with the teeth showing"),
    "happy": ("the cheeks lift", "the cheeks lift and the eyes soften"),
    "surprise": ("the eyes widen and the lips part", "the eyes go wide and round, the brows shoot up and the mouth drops open"),
    "stretch_face": ("the jaw drops and the mouth opens", "the mouth stretches wide open, the jaw dropped low, both rows of teeth visible"),
    "snarl": ("the upper lip lifts on the teeth", "the upper lip curls up off clenched teeth and the nose wrinkles hard"),
    "disgust": ("the nose wrinkles", "the nose wrinkles hard and the upper lip lifts"),
    "corners_down": ("the corners of the mouth pull down", "the corners of the mouth pull far down and the chin tightens"),
    "pucker": ("the lips push forward", "the lips push forward into a tight kiss"),
    "funneler": ("the lips round", "the lips push out into a round 'oh'"),
    "blow": ("the lips purse and air blows out", "the cheeks fill and air blows out through pursed lips"),
    "lips_roll_in": ("the lips press together", "the lips roll in and press tight"),
    "mouth_left": ("the mouth pulls to one side", "the mouth pushes far to one side"),
    "mouth_right": ("the mouth pulls to one side", "the mouth pushes far to one side"),
    "suck": ("the cheeks pull in", "the cheeks suck in deeply"),
    "platysma": ("the neck tightens", "the neck cords stand out and the lower lip pulls down"),
    "compress_face": ("the face tightens", "the whole face squeezes together"),
    "squint": ("the eyes narrow", "the eyes squeeze to narrow slits"),
    "wink_left": ("one eye half closes", "the eye on the right side of the frame closes in a wink while the other stays open"),
    "wink_right": ("one eye half closes", "the eye on the left side of the frame closes in a wink while the other stays open"),
    "tongue_center": ("the tip of the tongue shows", "the tongue sticks out"),
    "brows_down": ("the brows draw together", "the brows pull down hard over the eyes"),
    "brows_up": ("the brows lift", "the brows rise high and the forehead creases"),
    "blink": ("the eyes half close", "both eyes close"),
}
# What a language model tends to write instead of the kit's names
ALIAS = {"smile": "smile_wide", "grin": "smile_wide", "laugh": "smile_wide", "open_mouth": "stretch_face", "mouth_open": "stretch_face", "jaw_open": "stretch_face",
         "shout": "stretch_face", "mouth_open_shout": "stretch_face", "scream": "stretch_face", "kiss": "pucker", "wink": "wink_left", "frown": "brows_down",
         "angry": "brows_down", "anger": "brows_down", "furious": "brows_down", "sad": "corners_down", "eyes_closed": "blink", "close_eyes": "blink", "eyes_close": "blink",
         "tongue": "tongue_center", "lips_pressed": "compress_face.mouth", "jaw_tightened": "compress_face.mouth", "jaw_tight": "compress_face.mouth", "jaw_tension": "compress_face.mouth", "eyes_open": "surprise.eyes", "jaw_clench": "compress_face.mouth",
         "doubt": "mouth_left", "brow_up": "brows_up", "brow_down": "brows_down", "eyes_wide": "surprise.eyes", "wide_eyes": "surprise.eyes",
         "mouth_round": "funneler", "eyes_narrow": "squint"}
_kit = {}


def load_kit():
    """The author's script as a module, with its 3D head loaded (once)."""
    if "head" in _kit:
        return _kit["mod"], _kit["head"]
    root = Path(folder_paths.models_dir) / "face_kit"
    archive, folder = root / "face_kit.zip", root / "face_kit"
    if not archive.is_file():
        raise FileNotFoundError(f"The face kit is missing. Run `make install W=8-face-body/act-from-a-list`, or download it from {KIT_URL} "
                                f"and put face_kit.zip in {root}")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != KIT_SHA:
        raise ValueError(f"{archive} is not the version this node was checked with, so its code is not run. Download it again from {KIT_URL}")
    shutil.rmtree(folder, ignore_errors=True)      # unpacked fresh every time: only the checked code runs
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    spec = importlib.util.spec_from_file_location("tp_face_kit", folder / "make_face_video.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod      # numba looks its functions up by module name
    spec.loader.exec_module(mod)
    models = [root / "gnm_head.npz", Path(folder_paths.models_dir) / "mfm_gnm_v4/gnm_cache/v4_0/gnm_head.npz"]   # the second: ComfyUI-MFM's copy
    mod.MODEL = next((p for p in models if p.is_file()), None)
    if mod.MODEL is None:
        raise FileNotFoundError(f"Google's head model is missing: download {mod.MODEL_URL} into {root}")
    _kit["mod"], _kit["head"] = mod, mod.Head(folder / "data" / "starter_face.json")
    return _kit["mod"], _kit["head"]


def number(v, default=0.0):
    try:
        v = float(v)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def pairs(chunk):
    """name: number pairs of a face or head block, however the quotes and commas came out."""
    return {k: float(v) for k, v in re.findall(r"([A-Za-z_][\w.]*)\W{0,3}:\s*\"?\+?(-?\d*\.?\d+)", chunk)}


def loose(raw):
    """The list when it isn't valid JSON (small models drop quotes and brackets): every "at" starts a pose."""
    moves = []
    parts = re.split(r"\bat\b\"?\s*:", raw)
    for p in parts[1:]:
        first = re.match(r"\s*\"?(-?\d*\.?\d+)", p)
        if not first:
            continue
        face, head = re.search(r"\bface\b\"?\s*:\s*\{([^{}]*)", p), re.search(r"\bhead\b\"?\s*:\s*\{([^{}]*)", p)
        hold = re.search(r"\bhold\b\"?\s*:\s*\"?(-?\d*\.?\d+)", p)
        moves.append({"at": float(first.group(1)), "hold": float(hold.group(1)) if hold else 0.2,
                      "face": pairs(face.group(1)) if face else {}, "head": pairs(head.group(1)) if head else {}})
    blinks = re.search(r"\bblinks\b\"?\s*:\s*\[([^\]]*)", raw)
    return {"blinks": re.findall(r"\d*\.?\d+", blinks.group(1)) if blinks else [], "moves": moves}


def read_moves(text, seconds, known):
    """A list of poses in a text → (clean moves, what was mended). Stops only when there is no usable list at all."""
    raw = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    notes, out = [], []
    try:
        clean = re.sub(r"(?<=[:\[,\s])\+(?=\d)", "", re.sub(r",\s*([}\]])", r"\1", raw[raw.index("{"):raw.rindex("}") + 1]))
        data = json.loads(clean)
        data = data if isinstance(data.get("moves"), list) else loose(raw)
    except (ValueError, AttributeError):
        data = loose(raw)
        notes.append("the list wasn't valid JSON: read pose by pose")
    for m in data["moves"]:
        if not isinstance(m, dict):
            continue
        face, head = {}, {}
        for name, v in (m["face"] if isinstance(m.get("face"), dict) else {}).items():
            base, _, part = str(name).strip().lower().replace(" ", "_").partition(".")
            if base not in known and base in ALIAS:
                base, _, own = ALIAS[base].partition(".")
                part = own or part
            if base not in known or part not in ("", "eyes", "mouth"):
                notes.append(f"left out unknown expression '{name}'")
                continue
            if part and base in ("blink", "brows_down", "brows_up"):
                part = ""
            v = number(v)
            if not 0 <= v <= FACE_MAX:
                notes.append(f"{base} {v:g} → {min(max(v, 0), FACE_MAX):g}")
            v = min(max(v, 0.0), FACE_MAX)
            if v:
                face[base + ("." + part if part else "")] = round(v, 2)
        for name, v in (m["head"] if isinstance(m.get("head"), dict) else {}).items():
            lim = HEAD_MAX.get(name)
            if lim is None:
                notes.append(f"left out unknown head value '{name}'")
                continue
            v = number(v)
            if abs(v) > lim:
                notes.append(f"{name} {v:g} → {lim if v > 0 else -lim}")
            if v:
                head[name] = round(min(max(v, -lim), lim), 1)
        out.append({"at": max(0.0, number(m.get("at"))), "hold": max(0.0, number(m.get("hold"))), "face": face, "head": head})
    if not out:
        raise ValueError("There is no list of poses in the text. Run again for another list, or use the example in MOVES with PROMPT HELPER Off.")
    out.sort(key=lambda m: m["at"])
    if out[-1]["at"] > seconds - 0.1:           # too long for the video: squeeze the whole list in
        k = (seconds - 0.2) / out[-1]["at"]
        notes.append(f"the last pose came at {out[-1]['at']:.2f} s: everything squeezed into {seconds:.2f} s")
        for m in out:
            m["at"], m["hold"] = m["at"] * k, m["hold"] * k
    out[-1]["hold"] = min(out[-1]["hold"], seconds - out[-1]["at"] - 0.01)
    for a, b in zip(out, out[1:]):    # a pose must let go before the next one is reached
        a["hold"] = min(a["hold"], max(0.0, b["at"] - a["at"] - 0.12))
    for m in out:
        m["at"], m["hold"] = round(m["at"], 3), round(m["hold"], 3)
    blinks = [round(b, 2) for b in map(number, data.get("blinks") if isinstance(data.get("blinks"), list) else []) if 0 < b < seconds]
    # a blink on top of a wink or wide eyes would hide them
    eyes = [(m["at"] - 0.25, m["at"] + m["hold"] + 0.25) for m in out if any(k.startswith(("wink", "surprise", "blink")) and v >= 0.6 for k, v in m["face"].items())]
    kept = [b for b in blinks if not any(a <= b <= z for a, z in eyes)]
    if len(kept) < len(blinks):
        notes.append("took out a blink that would have hidden a wink or wide eyes")
    return {"seconds": round(seconds, 3), "blinks": kept, "moves": out}, notes


HALVES = {("surprise", "eyes"): "the eyes widen", ("surprise", "mouth"): "the lips part in a round shape", ("smile_wide", "eyes"): "the eyes crinkle",
          ("happy", "eyes"): "the eyes soften", ("disgust", "eyes"): "the eyes narrow", ("squint", "eyes"): "the eyes squeeze narrow",
          ("compress_face", "mouth"): "the jaw clenches and the lips press tight"}
EASES = {"stretch_face": "the mouth half closes", "surprise": "the eyes and mouth ease", "smile_wide": "the smile softens", "brows_down": "the brows ease"}


def describe(data):
    """The moves as sentences, in order: which way the head goes and which muscles change."""
    said, prev, before = [], {}, {}
    for i, m in enumerate(data["moves"]):
        head, bits = m["head"], []
        turn, was = head.get("turn", 0), prev.get("turn", 0)
        if abs(turn) >= 12 and (turn * was <= 0 or abs(turn) > abs(was) + 6):
            bits.append(f"the head turns to the {'right' if turn > 0 else 'left'} side of the frame")
        elif abs(was) >= 12 and abs(turn) < 12:
            bits.append("the head comes back to the front")
        elif abs(was) >= 12 and abs(was) - abs(turn) > 8:
            bits.append("the head turns partly back")
        nod, tilt = head.get("nod", 0), head.get("tilt", 0)
        if abs(nod - prev.get("nod", 0)) >= 5:
            bits.append("the chin lifts" if nod > prev.get("nod", 0) else "the chin drops")
        if abs(tilt - prev.get("tilt", 0)) >= 5 and abs(tilt) >= 5:
            bits.append("the head tilts to the " + ("left" if tilt > 0 else "right") + " side of the frame")
        side, up = head.get("look_side", 0), head.get("look_up", 0)
        if abs(side) >= 7 and abs(side - prev.get("look_side", 0)) >= 5:
            bits.append("the eyes look to the " + ("right" if side > 0 else "left") + " side of the frame")
        if abs(up) >= 5 and abs(up - prev.get("look_up", 0)) >= 4:
            bits.append("the eyes look " + ("up" if up > 0 else "down"))
        elif abs(up) < 5 and abs(prev.get("look_up", 0)) >= 5 and abs(side) < 7:
            bits.append("the eyes come to the lens")
        for name, v in sorted(m["face"].items(), key=lambda kv: -kv[1]):
            old = before.get(name, 0)
            if v < 0.25 or (old >= 0.25 and (old >= 0.75) == (v >= 0.75)):      # too little to see, or already so
                continue
            base, _, part = name.partition(".")
            if name in ("brows_up", "surprise.eyes") and m["face"].get("surprise", 0) >= 0.75:
                continue
            bits.append(EASES.get(base, WORDS[base][0]) if old > v else HALVES.get((base, part)) or WORDS[base][v >= 0.75])
        now, then = any(v >= 0.25 for v in m["face"].values()), any(v >= 0.25 for v in before.values())
        if i == 0 and not now:
            bits.append("the face is neutral and relaxed")
        elif then and not now:
            bits.append("the face relaxes to neutral")
        prev, before = head, m["face"]
        if bits:
            lead = "At the start " if i == 0 and m["at"] < 0.2 else f"At {m['at']:.1f} seconds "
            said.append(lead + ", ".join(bits[:-1]) + (" and " if len(bits) > 1 else "") + bits[-1] + (", and it holds." if m["hold"] >= 0.45 else "."))
    if data["blinks"]:
        said.append("Both eyes blink at " + " and ".join(f"{b:.1f}" for b in sorted(data["blinks"])) + " seconds.")
    return " ".join(said)


class TPFaceMoves:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "moves": ("STRING", {"multiline": True, "default": "", "tooltip": "The list of poses (JSON). Small mistakes are mended; see notes."}),
            "seconds": ("FLOAT", {"default": 5.17, "min": 1.0, "max": 15.0, "step": 0.01, "tooltip": "Rounded up to a length MiniMax H3 can make (22, 39 … 107, 124 frames)."}),
            "width": ("INT", {"default": 864, "min": 256, "max": 2048, "step": 32}),
            "height": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
            "framing": (["close", "medium"], {"tooltip": "close: the face fills the picture (best). medium: smaller face, room for the chest."}),
            "drift": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.1, "tooltip": "Tiny natural sway, so the head is never frozen."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("head_video", "description", "length", "poses", "notes")
    FUNCTION = "make"
    CATEGORY = "TP/Face"
    DESCRIPTION = "Turns a list of facial expressions into a video of a grey 3D head performing them (Google's GNM, through PixelEasel's face kit). Runs on the CPU."

    def make(self, moves, seconds, width, height, framing, drift):
        mod, head = load_kit()
        frames = next((n for n in mod.FRAMES_OK if n >= round(seconds * mod.FPS)), mod.FRAMES_OK[-1])
        data, notes = read_moves(moves, frames / mod.FPS, set(head.expr) | set(mod.EXTRA))
        try:
            mv = mod.Moves({**data, "framing": framing, "drift": drift}, head)
        except SystemExit as e:       # the script stops with its own explanation
            raise ValueError(str(e)) from None
        bar = comfy.utils.ProgressBar(mv.frames)
        video = np.empty((mv.frames, height, width, 3), np.float32)
        for i in range(mv.frames):
            comfy.model_management.throw_exception_if_processing_interrupted()
            video[i] = mod.draw(head, mv.vertices(i), width, height, framing)[..., ::-1] / 255.0     # BGR → RGB
            bar.update(1)
        at = [min(mv.frames - 1, round((m["at"] + m["hold"] / 2) * mod.FPS)) for m in data["moves"]]
        clean = json.dumps(data, indent=1)
        clean = re.sub(r"\{\s*\"at\".*?\}\s*\}", lambda m: re.sub(r"\s*\n\s*", " ", m.group()), clean, flags=re.S)     # one pose per line
        report = clean + ("\n\nMended:\n- " + "\n- ".join(notes) if notes else "")
        return (torch.from_numpy(video), describe(data), mv.frames, torch.from_numpy(video[at].copy()), report)


NODE_CLASS_MAPPINGS = {"TPFaceMoves": TPFaceMoves}
NODE_DISPLAY_NAME_MAPPINGS = {"TPFaceMoves": "Face Moves (3D head from a list)"}
