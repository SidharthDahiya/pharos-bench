# Editorial UI/UX Design Reference — Think with Google Scan (Initial v1 Baseline)

> **Status note:** This file preserves our initial *Think with Google* editorial baseline scan (used for the 300-DPI Matplotlib publication figures in `src/pharos_bench/analysis/plots.py`). The **active live Cloud Run observatory theme** is documented in [`docs/ui_reference_trident.md`](ui_reference_trident.md).
> **Source scanned via live browser inspection (Dec 31, 2026):** `https://business.google.com/in/think/` across desktop (`1440×900`), tablet (`768×1024`), and mobile (`390×844`) viewports.  
> **Usage rule:** Original brand (`Pharos`) and research wording only — zero Google logos or copyrighted prose. We adopt the clean editorial layout geometry, color tokens, typographic rhythm, hairline cards, pill filter tracks, and pastel callout surfaces.

---

## 1. Pages Inspected
- **Homepage:** `https://business.google.com/in/think/`
- **Topic & Search Listings:**
  - `https://business.google.com/in/think/consumer-insights/`
  - `https://business.google.com/in/think/ai-excellence/`
  - `https://business.google.com/in/think/search/?q=AI`
- **Individual Editorial Articles & Case Studies:**
  - `https://business.google.com/in/think/consumer-insights/apac-marketing-predictions-2027/`
  - `https://business.google.com/in/think/consumer-insights/export-localisation-strategy-brand-trust/`
  - `https://business.google.com/in/think/consumer-insights/challenger-retail-brand-marketing-india/`
  - `https://business.google.com/in/think/ai-excellence/arcteryx-ai-powered-growth-strategy/`
  - `https://business.google.com/in/think/ai-excellence/ai-culture-workplace-transformation/`

---

## 2. Color Palette & Semantic Tokens

| Token | Hex | Editorial Role in Pharos |
| :--- | :--- | :--- |
| `--bg-canvas` | `#FFFFFF` | Pure white editorial page canvas |
| `--surface-subtle` | `#F8F9FA` | Secondary section bands, byline/meta bars, chart source footers |
| `--surface-chip` | `#F1F3F4` | Neutral metadata pills, secondary button hover fills |
| `--tint-blue` | `#E8F0FE` | Hero callout banners, active filter pills, primary stat highlight cards |
| `--tint-green` | `#E6F4EA` | Detected causal hop badges, clean-control / positive verification surfaces |
| `--tint-amber` | `#FEF7E0` | Spurious edge / caution / compaction-warning chips |
| `--tint-coral` | `#FCE8E6` | Missed causal hop surfaces, violation / herding alert callouts |
| `--ink-primary` | `#202124` | H1–H4 headings, card titles, active navigation & metric numerals |
| `--ink-body` | `#3C4043` | Prose paragraphs, rationale text, timeline entries |
| `--ink-muted` | `#5F6368` | Eyebrows, timestamps, inactive nav/tab items, chart captions |
| `--border-hairline` | `#DADCE0` | `1px` crisp card borders, pill filter track border, table dividers |
| `--accent-blue` | `#1A73E8` | Links, primary pill CTAs, interactive focus/selection highlights |
| `--accent-blue-ink` | `#174EA6` | High-contrast dark blue text on `#E8F0FE` surfaces |
| `--accent-green` | `#137333` | Detected hop edges & text on `#E6F4EA` surfaces (`#34A853` stroke) |
| `--accent-coral` | `#C5221F` | Missed hop edges & text on `#FCE8E6` surfaces (`#D93025` stroke) |
| `--accent-amber` | `#B06000` | Spurious edges / warning text on `#FEF7E0` surfaces |

---

## 3. Typography Scale & Hierarchy
- **Display & Headings:** `'Plus Jakarta Sans', 'Google Sans', 'Inter', system-ui, sans-serif`
- **Body & UI:** `'Inter', 'Google Sans Text', system-ui, sans-serif`
- **Code / IDs / Metrics:** `'JetBrains Mono', ui-monospace, monospace` (for node IDs `ev_04`, artifact URIs, and numeric tables)
- **Measured Editorial Type Rhythm (Desktop `1440px`):**
  - **Hero Display H1:** `clamp(2.25rem, 4vw, 3.75rem)` (`36px–60px`), weight `500`, line-height `1.13`, letter-spacing `-0.025em`.
  - **Section H2:** `clamp(1.75rem, 2.6vw, 2.5rem)` (`28px–40px`), weight `500`, line-height `1.22`, letter-spacing `-0.02em`.
  - **Subsection / Card Group H3:** `1.375rem–1.75rem` (`22px–28px`), weight `500`, line-height `1.3`.
  - **Card Title:** `1.1875rem–1.3125rem` (`19px–21px`), weight `500`, line-height `1.38`.
  - **Pull-Quote / Key Finding Callout:** `1.5rem–1.875rem` (`24px–30px`), weight `400–500`, line-height `1.44`.
  - **Body Copy:** `1.0625rem–1.125rem` (`17px–18px`), weight `400`, line-height `1.56` (`28px`), generous paragraph rhythm (`20px–28px`).
  - **Eyebrow / Metadata:** `0.75rem–0.875rem` (`12px–14px`), uppercase `+0.08em` tracking for category eyebrows; sentence-case muted `#5F6368` for timestamps/tags.

---

## 4. Layout Grid, Whitespace & Component Patterns
- **Page Container:** `max-inline-size: 1296px` with responsive `clamp(1rem, 4vw, 4.5rem)` inline gutters (`72px` at `1440px`).
- **Editorial Prose Measure:** Centered `842px` (`~78ch`) measure for research summary / methodology / key-finding callouts.
- **Sticky Navigation Bar:** Full-bleed `#FFFFFF` header (`64px–72px` clean single-tier or `104px` stacked editorial bar) with `1px solid #DADCE0` bottom hairline, left brand lockup, horizontal section links (`Overview`, `Graph Diff`, `Timeline`, `Benchmarks`, `Audit`), and pill-bordered quick search/filter input. Collapses cleanly on narrow viewports (`≤900px`).
- **Pill Filter Track (`role="tablist"`):** Centered full-pill container (`border-radius: 9999px`, `1px solid #DADCE0`, `4px` padding) containing pill buttons (`border-radius: 9999px`); active pill fills `#E8F0FE` with `#174EA6` / `#202124` medium-weight label plus non-color underline/indicator for WCAG 1.4.1 compliance.
- **Hairline Editorial Cards:** `20px` border radius, `1px solid #DADCE0` border, flat `#FFFFFF` surface (no heavy drop shadows), `20px–24px` internal padding, `24px` grid gaps (`3-column` desktop grid collapsing to `2-column` tablet and `1-column` mobile via CSS Grid & container queries).
- **Stat Callout & Pull-Quote Blocks:** Full-bleed soft pastel rounded surfaces (`20px–24px` radius, `#E8F0FE` blue / `#E6F4EA` green / `#FEF7E0` amber / `#FCE8E6` coral) with zero harsh left accent stripes — big tabular numeral + concise analytical label.
- **Data Chart & Graph Diff Containers:** `20px` rounded card with `1px solid #DADCE0` hairline, crisp pure-white `#FFFFFF` visualization canvas on top, and distinct `#F8F9FA` footer strip holding legend, methodology caption, and source JSONL count.
- **Graph Diff Semantics on Light Canvas:**
  - **Detected Causal Hop:** Crisp green (`#137333` / `#34A853` solid stroke, `#E6F4EA` badge)
  - **Missed Causal Hop:** Crisp coral/red (`#C5221F` / `#D93025` dashed/highlighted stroke, `#FCE8E6` badge)
  - **Spurious Edge:** Warm amber (`#B06000` dotted stroke, `#FEF7E0` badge)
  - **Benign / Neutral Hop:** Subtle cool slate (`#9AA0A6` thin stroke)
