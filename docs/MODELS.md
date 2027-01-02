# Which image model for which picture

`1-create/cinematic` has all seven image models in one workflow: the **MODEL** dropdown switches between them and everything else stays the same (prompt, SHOT / LENS / LIGHT / LOOK, size, seed, UPSCALE, FINISH). Set SEED to *fixed*, change only MODEL, and compare.

## At a glance

| Model | Best at | Default size | Time on the RTX 3090 (UPSCALE off) | Prompt style | Licence |
|---|---|---|---|---|---|
| **FLUX 3 Klein** | photographic film stills, faces, fast exploring | 2 MP | ~25 s | full sentences: subject, place, light, lens, film stock | FLUX.3 [klein] licence: check before commercial use |
| **Krea 2 Turbo** | fine-art photography, natural light, texture | 2 MP | ~30 s | plain descriptive sentences; changes little between seeds (change the prompt instead) | Krea 2 Community: revenue cap |
| **Ideogram 4.6** | **typography**: titles, posters, signs; graphic compositions | 2 MP | ~35 s | a label (*Cinematic photograph.*), then the scene, then the text in quotes | **non-commercial** |
| **Qwen Image 2.1** | dense scenes with many exact details, text in any script, prompt following | 4 MP | ~3 min (1–2 MP: under a minute) | one long paragraph describing the finished picture | **non-commercial** (research) |
| **MOSS-Image** | layout and exact text, cinematic portraits; **free for client work** | 2 MP | ~3 min (50 steps, CFG 3) | medium and subject first, then the details | **Apache 2.0** |
| **MiniMax H3 Image** | **print size natively** (16 MP), huge landscapes and cities | 16 MP | ~1 min, already print size | rich description; its 27B enhancer writes it for you | MiniMax Community: revenue cap |
| **LTX-2.5 still** | a frame of a real shot: motion blur, breath, smoke, the light of a moving camera | 2 MP | ~30 s | a held moment: who, where, a little motion, a still camera, the light | LTX-2 Community: revenue threshold |

Measured on 2026-12-21, one image at the default size with the model already loaded (the first run of the day also loads it: up to a minute more). UPSCALE on (SeedVR2 7B, 2×) adds well under a minute at 2 MP (a 1-MP image takes 6–8 s) and a few minutes at 4 MP → 16 MP. For any image made elsewhere, **7-finish/restore-image** does the same on its own.

## Draft, then final (2027-01-01)

The biggest gain in quality is the **size the model draws at**, not an upscaler: an upscaler sharpens the mistakes too. So the workflow draws a **Draft** at 1 megapixel, and **Final** redraws that same picture twice as wide and high with the same model (FINAL CHANGE 0.4).

| | Draft | Final |
|---|---|---|
| **Krea 2**: places, light, mood | ~45 s | ~80 s, 4 MP |
| **MiniMax H3**: faces, skin, metal | ~40 s, 4 MP | ~65 s, 16 MP |
| **Ideogram 4.6** | ~40 s | ~55 s, 4 MP |
| **FLUX 3 Klein** | ~30 s | ~45 s, 4 MP |
| **Qwen Image 2.1** | ~65 s | ~2 min, 4 MP |
| **MOSS-Image** | ~1.5 min | ~4 min, 4 MP |

- Drawing far above 4 MP in one go repeats things: Krea made two thrones at 8 MP. MiniMax is fine up to 24.
- A redraw adds too much fine contrast and looks over-sharpened (+37 % on the knight, whatever the prompt, strength or sampler). **FINAL DETAIL** 0.5 mixes half the draft back in, which brings it back to the draft's level and keeps the repaired shapes.
- References pass their look on: a game-like place picture gives a game-like shot. Start from a photographic one.
- From FINAL CHANGE 0.5 Krea adds people who weren't there.
- Describe a **photograph**: the camera, the lens, one clear natural light, real materials, muted colours. LOOK *Natural photo* and the prompt helper do that. Film effects stay off until the picture itself is good.

## How to choose

- **Exploring an idea**: FLUX 3 Klein. Fast, reliable, very good faces and light. Settle the prompt here, then try it on the others.
- **Words in the picture** (a title card, a poster, a shop sign): Ideogram 4.6, then MOSS. Put the words in quotes.
- **Paid client work**: MOSS-Image (Apache 2.0). Read the licence of any other before you deliver.
- **A big print or a matte painting**: MiniMax H3 Image at 16 MP, no upscaling needed.
- **A lot of exact detail in one frame** (a crowded market, a workshop wall of clocks): Qwen Image 2.1.
- **It should feel like a frame from a moving camera**: the LTX-2.5 still; look through its 25 frames and pick one.
- **Quiet, natural, painterly photographs**: Krea 2.

## Keeping the look the same across models

Every model workflow shares the same **SHOT**, **LENS** and **LOOK** pickers and the same **FINISH** panel (lens, glow, flare, grain, defocus, cinema crop). Pick the same FINISH (say *Spherical 35mm*) and LOOK (*Kodak 500T night*) on two models and their pictures sit together in one sequence. The settings inside each model's sampler are the ones its makers publish (in each workflow's **How this was built** note), and the other workflows that use the same model use the same settings.

## The samples

Each workflow has nine ready-made cinematic prompts (SAMPLE), written in that model's own prompt style: three people, three animals, three places, invented rather than tied to a real city. To add your own, edit the **PROMPT LIBRARY** (in **Instructions and Libraries**).
