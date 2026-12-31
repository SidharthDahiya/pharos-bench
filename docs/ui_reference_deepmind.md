# Flagship Research Lab UI/UX Reference — `deepmind.google` Multi-Page Scan

> **Source scanned via live browser inspection (Dec 31, 2026):** `https://deepmind.google/` and 9 subpages (`/research/publications/`, `/blog/`, `/research/`, `/research/projects/`, `/research/evals/`, `/models/gemini/`, `/blog/facts-benchmark-suite-.../`, `/frontier-safety/`, plus `/static/dist/css/site.40bf33dd.css`) across desktop (`1440×900`) and mobile (`390×844`).  
> **Usage rule:** Original `SwarmGlass` brand, original orbital causal-graph vector graphics, and original research copy — zero Google/DeepMind logos or copyrighted text.

---

## 1. Dual-Mode Contextual Surface Architecture
`deepmind.google` pairs **contextual dark atmospheric stages** (Homepage Hero & `/models/gemini/` flagship benchmark showcase) with **ultra-clean high-whitespace light editorial sections** (`#FFFFFF` / `#F8F9FC` across Research, Evals, Frontier Safety, and Publications):

| Token | Light Mode (`.dm-light`) | Dark Mode (`.dm-dark`) |
| :--- | :--- | :--- |
| Primary Surface | `#FFFFFF` | `#121317` |
| Primary Ink | `#121317` | `#F8F9FC` |
| Muted Variant Ink | `#45474D` | `#B2BBC5` |
| Container Surface | `#F8F9FC` | `#18191D` |
| Elevated Container | `#EFF2F7` | `#212226` |
| Higher Container | `#E6EAF0` | `#2F3034` |
| Hairline Outline | `rgba(33, 34, 38, 0.12)` | `rgba(230, 234, 240, 0.12)` |
| Subtle Hairline | `rgba(33, 34, 38, 0.06)` | `rgba(230, 234, 240, 0.06)` |
| Translucent Sticky Overlay | `rgba(255, 255, 255, 0.90)` + `blur(20px)` | `rgba(18, 19, 23, 0.80)` + `blur(20px)` |

### Accent Ramp & Signature Gradients
- **Electric Blue Ramp:** `#4FA0FF` (300), `#3C90FF` (400), `#3186FF` (500), `#3279F9` (600), `#2B4FDA` (800), `#181F4F` (1100)
- **Violet Accent Ramp:** `#8387FF` (300), `#6A64FD` (500), `#5F54F4` (600), `#3D2898` (900)
- **Hero Ambient Glows:** `#72004A`, `#2B4FDA`, `#1E2867` diffused over `#121317`
- **Signature Model Gradient:** `linear-gradient(90deg, #3B6BFF 0%, #2E96FF 65%, #ACB7FF 100%)`
- **Semantic Graph Diff Accents:** Detected `#137333` / `#34A853` (emerald), Missed `#C5221F` / `#F28B82` (coral), Spurious `#B06000` / `#FBBC04` (amber)

---

## 2. Typography & Fluid Scale
- **Display & UI Sans:** `'Plus Jakarta Sans', 'Inter', system-ui, sans-serif` (matching `Google Sans Flex` tight optical display tracking and `400`/`450–500`/`700` weight discipline)
- **Telemetry / IDs / Tabular Stats:** `'JetBrains Mono', ui-monospace, monospace`
- **Scale:**
  - Hero Display H1 (`--font-6xl`–`7xl`): `clamp(2.35rem, 1.3rem + 3.6vw, 4.5rem)` · `line-height: 1.02` · `letter-spacing: -0.026em` · weight `500`
  - Section H2 (`--font-4xl`–`5xl`): `clamp(1.75rem, 1.2rem + 1.8vw, 2.75rem)` · `line-height: 1.06` · `letter-spacing: -0.023em`
  - Card / Panel H3 (`--font-xl`–`2xl`): `clamp(1.2rem, 1.05rem + 0.5vw, 1.5rem)` · `line-height: 1.16` · `letter-spacing: -0.008em`
  - Body Copy (`--font-base`): `1.0625rem` (`17px`) · `line-height: 1.52` · `#45474D` (light) / `#B2BBC5` (dark)
  - Metadata / Captions (`--font-sm`): `0.875rem` (`14px`) · `line-height: 1.45`

---

## 3. Signature Structural & Visual Components Applied to SwarmGlass
1. **Transparent-to-Frosted Sticky Header (`64px`):** Transparent white ink over the dark hero; transitions on scroll to `rgba(255,255,255,0.90)` + `backdrop-filter: blur(20px)` + `1px` hairline. Mobile (`≤960px`) uses a circular `44×44px` blurred menu toggle.
2. **Dark Atmospheric Orbital Hero (`#121317`):** Radial indigo/plum glow behind an original SVG orbital causal-graph constellation, centered 8-col headline (`840px`), and `.button--protected` frosted glass pill CTAs (`rgba(18,19,23,0.32)` + `1px rgba(230,234,240,0.16)` ring + `blur(8px)`).
3. **Floating Sticky Jumplinks Pill Bar (`.dm-jumplinks`):** Centered `9999px` pill bar (`#F8F9FC`, `blur(14px)`) switching suites cleanly with dark active pill state.
4. **Light Editorial Causal-Graph Diff & Timeline (`#FFFFFF` / `#F8F9FC`):** Crisp pure-white SVG graph canvas with delicate scientific dot-grid, `24px` radii, and hairline frames so green detected hops vs. coral missed hops remain publication-grade.
5. **Dark Benchmark Comparison Stage (`.dm-dark`, inspired by `/models/gemini/`):** `#121317` showcase band with underline tablist (`aria-selected` crisp `#F8F9FC` rule), interactive dark-canvas SVG degradation charts, and **electric-blue highlighted winning column (`hybrid_monitor`)** with `2px solid #4FA0FF` top accent rule.
6. **Minimalist Monochrome Evals Cards (`/research/evals/`) & Hairline Hover-Halo Catalog (`/research/projects/`):** Generous `#F8F9FC`/`#EFF2F7` `16:9` icon boxes holding thin `2px` scientific line-art glyphs + expanding hover halo (`::before`) on scenario cards.
