# MyClipper Caption Styles & Color Guide

## Default Style: `neon_glow_caps` (Bundled in `resources/neon_glow_caps/`)
- **Font:** `Poppins-Black.ttf` (weight `900`, ALL-CAPS, `text-rendering="geometricPrecision"`, `xml:space="preserve"` with explicit `<tspan>` word spacing)
- **Size & Contrast:** `63px` base words, **`1.22x` (~77px)** on highlighted `*POWER*` words (auto-scales down on long lines)
- **Position:** Centered at **45% from bottom** (`y = 1056px` on `1080×1920`), configurable via `y_pos` (`safe` = `1056`, `mid` = `1140`, `low` = `1340`)
- **Glow & Sharpness:** Razor-sharp foreground letters (zero text blur) over clean outer-only white and colored neon halos + active-word karaoke brightness (`0.72` upcoming → `1.0` spoken)

## Accent Color Presets (`--caption-color`)
| Preset | Hex | Best For |
|---|---|---|
| `red` | `#FF3D3D` | Drama, controversy, warnings, shock stories |
| `yellow` | `#FACC15` | Business, podcasts, educational tips *(highest contrast)* |
| `green` | `#22C55E` | Money, growth, wins, finance |
| `cyan` | `#38BDF8` | AI, tech, science, tutorials |
| `magenta` | `#EC4899` | Comedy, pop culture, high-energy hooks |
| `auto` | *(topic-matched)* | Automatically picks the best color from clip title/caption keywords |

## Inline `*POWER*` Markup
Wrap any word in `*asterisks*` inside `dynamic_captions.srt` (e.g., `*SUPERINTELLIGENCE* is *arriving*`) to force that exact word to pop at `1.22x` size in the active neon accent color. Aim for 1–2 power words on ~30–40% of beats.

## Alternative Installed Catalog Styles
Also installed in `data/templates/`:
- `dynamic_word_shout` — Giant `Anton` shout words + small `SpaceGrotesk`
- `editorial_pairing` — Luxury `InstrumentSerif` / `PinyonScript` + `SpaceGrotesk`
- `kinetic_slam_pro` — Heavy all-caps word-slam
- `yellow_sans_hook` — Classic bold yellow/white sans + top kicker
- `red_white_kinetic` — High-contrast red & white kinetic emphasis
- `depth_billboard` — 3D ONNX billboard text behind the speaker
