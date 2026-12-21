#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Tidy data/models on the GPU machine (`make organize`; add APPLY=1 to change anything).

1. Moves every loose file in the type folders (diffusion_models, text_encoders, vae, loras …) into its family
   subfolder, using the rules in families.py: diffusion_models/flux3-image-klein-bf16.safetensors becomes
   diffusion_models/flux/flux3-image-klein-bf16.safetensors.
2. Lists the model files no workflow in workflows/ uses. With APPLY=1 they move to data/_unused/ (same layout), so a
   mistake is one `mv` away; delete that folder yourself once you're happy.

usage: organize_models.py [--apply]
"""
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from families import SUBFOLDER_TYPES, family  # noqa: E402

ROOT = HERE.parents[1]
MODELS = ROOT / "data" / "models"
UNUSED = ROOT / "data" / "_unused"
EXT = (".safetensors", ".pt", ".pth", ".ckpt", ".gguf", ".bin", ".onnx")
# Never listed as unused: preview decoders ComfyUI uses by itself, and files custom nodes load on their own
KEEP = [r"^vae_approx/", r"^depthpro2/depthpro2-(focal|h)/"]


def used_names() -> set[str]:
    """Every model file name the workflows mention (widget values and download entries), without folders."""
    names = set()
    for p in (ROOT / "workflows").rglob("*.json"):
        if "assets" in p.parts:
            continue
        try:
            text = p.read_text()
        except OSError:
            continue
        for m in re.finditer(r'"([^"\\]+?\.(?:safetensors|pt|pth|ckpt|gguf))"', text):
            names.add(m.group(1).rsplit("/", 1)[-1])
        names.update(re.findall(r'"(depthpro2-[a-z]+)"', text))  # Depth Pro 2 picks a folder, not a file
    return names


def main():
    apply = "--apply" in sys.argv
    if not MODELS.is_dir():
        sys.exit(f"no {MODELS}: run this on the GPU machine")
    say = (lambda s: print(s)) if apply else (lambda s: print("(dry run) " + s))

    moved = 0
    for kind in sorted(SUBFOLDER_TYPES):
        folder = MODELS / kind
        for f in sorted(folder.glob("*")) if folder.is_dir() else []:
            if not f.is_file() or not f.name.endswith(EXT):
                continue
            try:
                fam = family(f.name)
            except KeyError:
                print(f"  ? {kind}/{f.name}: no family rule (unused files are listed below)")
                continue
            dest = folder / fam / f.name
            say(f"  {kind}/{f.name} -> {kind}/{fam}/")
            if apply:
                dest.parent.mkdir(exist_ok=True)
                f.rename(dest)
            moved += 1
    print(f"{moved} file(s) {'moved' if apply else 'to move'} into family folders\n")

    used = used_names()
    unused, size = [], 0
    for f in sorted(MODELS.rglob("*")):
        rel = f.relative_to(MODELS).as_posix()
        if not f.is_file() or not f.name.endswith(EXT) or any(re.search(k, rel) for k in KEEP):
            continue
        key = f.parent.name if f.name == "model.safetensors" else f.name
        if key not in used:
            unused.append(f)
            size += f.stat().st_size
    for f in unused:
        print(f"  unused  {f.stat().st_size / 1e9:6.1f} GB  {f.relative_to(MODELS)}")
    print(f"{len(unused)} unused file(s), {size / 1e9:.1f} GB")
    if apply and unused:
        for f in unused:
            dest = UNUSED / f.relative_to(MODELS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(f, dest)
        print(f"moved to {UNUSED.relative_to(ROOT)}/ (delete it when you're sure: rm -r data/_unused)")


if __name__ == "__main__":
    main()
