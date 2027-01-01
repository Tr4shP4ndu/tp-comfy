"""1-create/moss-layout: draw where everything goes (boxes on a canvas), MOSS-Image SFT paints it there."""
from blocks import body_step, house_workflow, models_hood
from specs.models import T2I_NAMES, moss_loaders, simple_body
from lesson_style import house
from wf import G_RESULT, USER, WORKFLOWS

SUMMARY = ("Cinematic movie poster for an adventure film: a weathered woman explorer in an ochre trench coat stands on a dune with a brass compass in her hand, "
           "an enormous airship hanging in a stormy amber sky behind her, a tiny domed desert station on the horizon. Painterly realism, "
           "warm sand and deep navy palette, dust in the air, low sun, fine film grain.")


def box(x, y, w, h, desc, text=None):
    return {"x": x, "y": y, "width": w, "height": h,
            "metadata": {"type": "obj" if text is None else "text", "text": text or "", "desc": desc, "palette": []}}


BOXES = [       # on 1024 x 1536, back to front
    box(90, 330, 844, 330, "A colossal riveted navy-blue airship seen from the side, small lit windows along its gondola, half lost in amber storm clouds"),
    box(700, 960, 270, 160, "A small domed sandstone station far away on the horizon, its windows glowing"),
    box(300, 600, 430, 800, "A woman in her fifties with a long grey-streaked braid, an ochre trench coat and an olive scarf blowing in the wind, "
                            "standing on the crest of a dune, holding an open brass compass, looking into the distance"),
    box(72, 90, 880, 190, "The film's title in very large cream serif capitals with wide letter spacing, on two centred lines", "THE\nCARTOGRAPHER"),
    box(212, 1430, 600, 56, "The tagline in small cream sans-serif capitals with wide letter spacing, on one centred line", "EVERY MAP IS A PROMISE"),
]


def boxes_body(g, x, y, gets):
    draw = g.node("CreateBoundingBoxes", (x, y), (620, 1000), [("width", 1024), ("height", 1536), ("editor_state", BOXES)],
                  what="BOXES: drag to draw, click one to say what it is", style=USER)
    people = g.node("MOSSImageLayoutPrompt", (x + 680, y), (420, 260), [("prompt", ""), ("width", 1024), ("height", 1536), ("character_boxes", "3")],
                    what="PEOPLE: the numbers of the boxes that are people", style=USER)
    seen = g.node("PreviewImage", (x + 680, y + 310), (420, 420), [], what="your layout, numbered")
    text = g.node("PreviewAny", (x + 680, y + 780), (420, 220), [], what="what the model reads")
    for n in (draw, people):
        g.link(gets["WIDTH"], 0, n, "width", "INT")
        g.link(gets["HEIGHT"], 0, n, "height", "INT")
    g.link(gets["PROMPT"], 0, people, "prompt", "STRING")
    g.link(draw, 2, people, "element")
    g.link(draw, 0, seen, "images")
    g.link(people, 0, text, "source")
    return [draw, people, seen, text, g.set_("FINAL_PROMPT", people, 0, (x + 680, y + 1040))]


def paint_body(g, x, y, gets):
    nodes, dec = simple_body("EmptyFlux2LatentImage", 50, 3.0, "euler", negative="", slg=True)(g, x, y, gets)
    return [*nodes, g.set_("IMAGE", dec, 0, (x + 840, y + 450))]


def result(g, x, y, num):
    get = g.get("IMAGE", (x, y))
    save = g.node("SaveImage", (x + 270, y), (820, 1240), [("filename_prefix", "moss-layout/layout")], what="your layout, painted (output/moss-layout/)")
    g.link(get, 0, save, "images")
    g.group(f"{num} Result", [get, save], G_RESULT)
    return [get, save]


def layout():
    rows = [("The whole picture", """**PROMPT**: the medium, the scene, the light and the colours. The boxes say **where** each thing goes and what it looks like; this ties them together.""", 380,
             [("PROMPT", "PrimitiveStringMultiline", 320, [("value", SUMMARY)], "describe the whole picture", None)]),
            ("Shape and size", """**CANVAS**: MOSS recommends 1, 1.5 or 2 megapixels. Change the shape **before** you draw: boxes are kept in pixels, so they won't follow.""", 300,
             [("CANVAS", "ResolutionSelector", 170, [("aspect_ratio", "2:3 (Portrait Photo)"), ("megapixels", 1.5), ("multiple", 16)], "shape and megapixels",
               [("WIDTH", 0), ("HEIGHT", 1)])]),
            ("New picture or the same one?", """**fixed** keeps the picture while you move boxes, so you can see what each change does. **randomize** gives a new take each run.""", 260,
             [("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "same number = same picture", None)])]
    steps = [
        body_step("Draw the layout", """Draw a box for each thing, **back to front**: the background first, what stands in front last. Click a box to choose **object** or **text**, describe it, and for text write the **exact words** (a new line where the line should break). Then list the boxes that are people in **PEOPLE** (*3* here).""",
                  ("PROMPT", "WIDTH", "HEIGHT"), boxes_body),
        body_step("Paint it", """MOSS-Image SFT at its model card's settings: **50 steps, CFG 3**, layer 22 skipped in the negative pass. There's no prompt helper here on purpose: it would rewrite the text and lose the boxes.""",
                  T2I_NAMES, paint_body),
        result,
    ]
    return house_workflow(
        rows, models_hood(moss_loaders), steps,
        """# Layout · draw where everything goes

Most models put things wherever they like. Here you **draw boxes** and say what goes in each, exact text included, and **MOSS-Image** paints the picture around them. For posters, covers, storyboards and ads where the composition is already decided.

The sample is a poster for *The Cartographer*: airship, station, Ada, title and tagline, five boxes.

## Read it left to right
1. **CONTROL PANEL**: PROMPT, CANVAS, SEED.
2. **① Draw the layout** → **② Paint it** → **③ Result** (`output/moss-layout/`).

## Good to know
- The boxes are a strong hint, not a stencil: things may spill over a little. ComfyUI marks the layout node as **experimental**.
- Give text boxes about the shape of the finished line. A box that's too small makes the letters shrink or break.""",
        next_note="""## Next →

- **Take the poster apart** into layers for Photoshop: **0-tutorials/09**.
- **Bigger, with a film finish**: load the picture in **7-finish/lens-film-finish**.
- **Your own person or product** in the layout: train a LoRA (**0-tutorials/10**), then turn on **YOUR LORA** in the models row at the bottom (select it, Ctrl+B) and use its trigger word in the box.
- Posters without drawing boxes: **1-create/ming**.""",
        built="""## How this was built

ComfyUI's template **MOSS-Image: Text to Image with bounding boxes**, unpacked. Changed: bf16 model, text encoder and full VAE instead of the small ones, the model card's 50 steps and CFG 3 instead of 25 and 2.5, and no prompt upsampler.""",
        license_="Apache 2.0 (MOSS-Image: fine for commercial work).")


def build():
    return [(WORKFLOWS / "1-create/moss-layout/Layout (MOSS-Image bf16).json", house(layout(), "moss-layout/layout"))]
