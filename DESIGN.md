# Mogged design system

This document records the design and shadcn/ui setup that is actually present in
the repository. It is descriptive, not a redesign brief: use the checked-in
configuration, tokens, product code, and interface text as the source of truth.

## Product purpose

Mogged is a browser-based face-scoring application. The root metadata names the
product **Mogged** and describes it as **face scoring**. Its core flow is:

1. Show a mirrored camera feed.
2. Detect a face with MediaPipe Face Landmarker.
3. Validate framing, pose, motion, and detection confidence.
4. Calculate a 0–10 overall score and component scores.
5. Support the two scoring methods implemented in the repository: **Omoggle**
   and **Mogwars**.

The README is still the default `create-next-app` README and contains no product
positioning, tagline, or feature copy. Do not derive product copy from it until
it is replaced with project-specific documentation.

## Native product shape

The code models the product as a live analysis pipeline, not a content catalog
or conventional marketing site:

```text
camera frame
    -> MediaPipe face landmarks
    -> frame validation
    -> geometric face metrics
    -> Omoggle or Mogwars scoring
    -> overall score + component scores + warnings
```

That pipeline should determine interface hierarchy. The camera and its current
validation state are primary. The overall score is the main result. Component
scores, raw measurements, confidence, and warnings explain that result.

## Critical files

| File | Responsibility |
| --- | --- |
| `components.json` | shadcn/ui generator configuration and aliases |
| `src/app/globals.css` | Tailwind import, shadcn styles, semantic color tokens, radii, dark theme, and base styles |
| `src/app/layout.tsx` | Geist font variables, root dark-mode class, global layout, and product metadata |
| `src/app/page.tsx` | Root route composition |
| `src/components/camera-feed.tsx` | Current mirrored video/canvas presentation surface |
| `src/lib/utils.ts` | Shared `cn()` class composition helper used by generated shadcn components |
| `src/lib/landmarker/index.ts` | Client-facing worker-backed face-landmark API and landmark drawing styles |
| `src/lib/landmarker/face-landmarker.worker.ts` | MediaPipe model loading and image/video inference |
| `src/lib/scoring/common.ts` | Shared metrics, validation states, warning text, score payload, and weighting |
| `src/lib/scoring/constants.ts` | Landmark indices, target measurements, and scoring bands |
| `src/lib/scoring/omoggle.ts` | Omoggle validation thresholds, confidence multiplier, and score remapping |
| `src/lib/scoring/mogwars.ts` | Mogwars thresholds, rolling-frame aggregation, traits, strengths, and flaws |
| `postcss.config.mjs` | Tailwind v4 PostCSS integration |
| `package.json` | Framework and design-system dependencies |

## shadcn/ui configuration

The repository uses the current shadcn CLI configuration format in
`components.json`.

| Setting | Checked-in value | Effect |
| --- | --- | --- |
| Style | `radix-maia` | Generated components use the Radix Maia style preset. Preserve this style when adding components. |
| React Server Components | `true` | Generated components are compatible with the Next.js App Router and RSC boundaries. Add `"use client"` only where interaction or browser APIs require it. |
| TypeScript/TSX | `true` | Components are generated as typed `.tsx` files. |
| Tailwind config | empty string | This is a Tailwind CSS v4, CSS-first setup; there is no `tailwind.config.*` file. |
| Global CSS | `src/app/globals.css` | shadcn writes theme tokens and imports here. |
| Base color | `mist` | The neutral palette uses cool, low-chroma mist values. |
| CSS variables | `true` | Components must use semantic tokens rather than hard-coded theme colors. |
| Utility prefix | empty string | Standard unprefixed Tailwind utilities are used. |
| Icon library | `lucide` | Use `lucide-react` for component iconography. |
| RTL | `false` | The generated setup is left-to-right. |
| Menu color | `default` | Retain the preset's default menu treatment. |
| Menu accent | `subtle` | Menu selection and hover accents should remain restrained. |
| Registries | none | No private or third-party shadcn registries are configured. |

### Generator aliases

Generated code must follow the aliases in `components.json` and `tsconfig.json`:

| Alias | Destination |
| --- | --- |
| `@/components` | `src/components` |
| `@/components/ui` | `src/components/ui` |
| `@/lib` | `src/lib` |
| `@/lib/utils` | `src/lib/utils` |
| `@/hooks` | `src/hooks` |

Reusable shadcn primitives belong in `src/components/ui`. Product-level
compositions such as the camera feed belong directly in `src/components`.
Shared hooks may use `src/hooks`; that directory does not exist yet.

## Styling pipeline

The project uses Tailwind CSS `4.3.2` through `@tailwindcss/postcss`. The global
stylesheet loads three CSS sources in this order:

```css
@import "tailwindcss";
@import "tw-animate-css";
@import "shadcn/tailwind.css";
```

- `tailwindcss` provides utilities and the CSS-first theme system.
- `tw-animate-css` supplies animation utilities expected by interactive
  components.
- `shadcn/tailwind.css` supplies shadcn-specific Tailwind integration.

The custom dark variant is selector-driven:

```css
@custom-variant dark (&:is(.dark *));
```

Dark mode is therefore controlled by a `.dark` ancestor, not only by the
operating-system preference. `src/app/layout.tsx` currently applies `dark` to
the root `<html>` element unconditionally, so the rendered application uses the
dark token set. There is no theme switcher or persisted theme preference.

## Semantic token architecture

Components should consume semantic utilities such as `bg-background`,
`text-foreground`, `bg-card`, `text-muted-foreground`, `border-border`, and
`ring-ring`. Do not couple component code to the raw OKLCH values below.

`@theme inline` exposes the CSS variables as Tailwind theme colors:

- Surfaces: `background`, `card`, `popover`, `secondary`, `muted`, `accent`
- Content: `foreground` and the corresponding `*-foreground` tokens
- Actions: `primary`, `primary-foreground`, and `destructive`
- Controls: `border`, `input`, and `ring`
- Data visualization: `chart-1` through `chart-5`
- Navigation: the complete `sidebar-*` token family

### Light tokens

| Token | Value |
| --- | --- |
| `--background`, `--card`, `--popover` | `oklch(1 0 0)` |
| `--foreground`, card/popover foreground | `oklch(0.148 0.004 228.8)` |
| `--primary` | `oklch(0.5 0.134 242.749)` |
| `--primary-foreground` | `oklch(0.977 0.013 236.62)` |
| `--secondary` | `oklch(0.967 0.001 286.375)` |
| `--secondary-foreground` | `oklch(0.21 0.006 285.885)` |
| `--muted`, `--accent` | `oklch(0.963 0.002 197.1)` |
| `--muted-foreground` | `oklch(0.56 0.021 213.5)` |
| `--accent-foreground` | `oklch(0.218 0.008 223.9)` |
| `--destructive` | `oklch(0.577 0.245 27.325)` |
| `--border`, `--input` | `oklch(0.925 0.005 214.3)` |
| `--ring` | `oklch(0.723 0.014 214.4)` |

### Dark tokens

| Token | Value |
| --- | --- |
| `--background` | `oklch(0.148 0.004 228.8)` |
| `--foreground` | `oklch(0.987 0.002 197.1)` |
| `--card`, `--popover` | `oklch(0.218 0.008 223.9)` |
| `--primary` | `oklch(0.443 0.11 240.79)` |
| `--primary-foreground` | `oklch(0.977 0.013 236.62)` |
| `--secondary` | `oklch(0.274 0.006 286.033)` |
| `--muted`, `--accent` | `oklch(0.275 0.011 216.9)` |
| `--muted-foreground` | `oklch(0.723 0.014 214.4)` |
| `--destructive` | `oklch(0.704 0.191 22.216)` |
| `--border` | `oklch(1 0 0 / 10%)` |
| `--input` | `oklch(1 0 0 / 15%)` |
| `--ring` | `oklch(0.56 0.021 213.5)` |

The five chart colors form a single cool-blue sequential scale. They run from
`oklch(0.828 0.111 230.318)` through `oklch(0.443 0.11 240.79)` and are the
existing choice for ordered score or confidence visualization.

## Typography

`src/app/layout.tsx` loads the variable **Geist** and **Geist Mono** families
with `next/font/google`:

- `--font-sans` is Geist and is applied to the root through `font-sans`.
- `--font-geist-mono` is Geist Mono and is exposed to Tailwind as `font-mono`.
- `--font-heading` currently aliases `--font-sans`; headings and body text use
  the same family unless a component explicitly chooses mono.
- The root applies `antialiased`.

Use Geist for interface labels, controls, headings, and explanatory text. Use
Geist Mono where fixed-width numerical comparison materially helps, such as
scores, confidence values, measurements, or inference timing.

No explicit type scale is defined. Until one is added, use Tailwind's standard
font-size and line-height utilities consistently rather than introducing
one-off pixel values.

## Shape and spacing

The base radius is `0.625rem` (10 px at the default root size). Tailwind radius
tokens are derived from it:

| Token | Formula | Approximate size |
| --- | --- | --- |
| `rounded-sm` | base × 0.6 | 6 px |
| `rounded-md` | base × 0.8 | 8 px |
| `rounded-lg` | base | 10 px |
| `rounded-xl` | base × 1.4 | 14 px |
| `rounded-2xl` | base × 1.8 | 18 px |
| `rounded-3xl` | base × 2.2 | 22 px |
| `rounded-4xl` | base × 2.6 | 26 px |

There is no custom spacing scale. Use Tailwind's standard spacing utilities.
The existing camera surface uses `min-h-105`, fills its container, and mirrors
both the `<video>` and overlay `<canvas>` with `-scale-x-100` so rendered
landmarks remain aligned with the selfie view.

## Component conventions

The dependency set supports the normal shadcn composition model:

- `radix-ui` provides accessible behavioral primitives.
- `class-variance-authority` defines typed visual variants.
- `clsx` and `tailwind-merge` are wrapped by `cn()` in `src/lib/utils.ts`.
- `lucide-react` is the configured icon set.
- `tw-animate-css` provides state and entrance/exit animation utilities.

Use `cn()` whenever a component combines base classes, variant classes, and a
consumer-supplied `className`. This preserves predictable Tailwind conflict
resolution. Keep generated primitives editable in-repository; shadcn components
are source code, not opaque package widgets.

The page and layout remain Server Components. Components that access the
camera, workers, animation frames, or React state must define the smallest
practical client boundary with `"use client"`.

## Product terminology

Use names already present in code. The scoring payload and algorithms establish
the following interface vocabulary:

- Methods: `Omoggle`, `Mogwars`
- Validation states: `perfect`, `warning`, `lost`
- Framing guidance: `One face only`, `Center face more`, `Move closer`,
  `Move farther`, `Face camera straight on`, `Hold phone level`, `Hold still`
- Score groups: `Symmetry`, `Harmony`, `Jawline`, `Midface`, `Canthal Tilt`,
  `Cheekbones`, `Eye Shape`, `Eye Spacing`
- Mogwars trait language: `Balanced Facial Thirds`, `Poor Facial Harmony`,
  `Forward-Grown Chin`, `Recessed Chin`, `Strong Jawline`, `Weak Jawline`,
  `Forward Maxilla`, `Recessed Maxilla`, `Positive Canthal Tilt`,
  `Negative Canthal Tilt`, `High Cheekbones`, `Flat Cheekbones`, `Hunter Eyes`,
  and `Long Philtrum`

Do not add claims about accuracy, privacy, attractiveness, health, demographics,
or model performance unless the repository gains code or documentation that
supports them.

## Current implementation state and goals

The current root page only renders `CameraFeed`. That component provides the
mirrored `<video>` and `<canvas>` layers but does not yet connect them to media
capture, the landmarker worker, drawing, or either scorer. The supporting core
logic for those steps already exists under `src/lib`.

Based on checked-in code, the immediate implementation goals are:

1. Connect the camera surface to `Landmarker` in a Client Component.
2. Keep landmark detection off the main thread through the existing worker.
3. Draw face landmarks on the canvas with the supplied drawing API.
4. Feed detected landmarks into the selected Omoggle or Mogwars scorer.
5. Present the overall score, validation status, confidence, warnings, and
   component scores with the semantic shadcn tokens documented above.
6. Preserve the camera-first hierarchy and responsive mirrored overlay.

These are implementation goals visible from existing modules, not additional
features. Any broader product or marketing goal should first be documented in a
project-specific README.

## Rules for future UI work

1. Read `components.json`, `src/app/globals.css`, and the relevant product logic
   before adding or changing interface code.
2. Use the `radix-maia` shadcn style and the `mist` semantic token system.
3. Prefer semantic color utilities; hard-coded colors are reserved for data or
   landmark semantics that cannot be expressed by an existing token.
4. Preserve the root RSC boundary and isolate browser-dependent behavior.
5. Add primitives through shadcn into `src/components/ui`; compose product
   features in `src/components`.
6. Reuse repository terminology exactly. Do not invent taglines, sample scores,
   testimonials, metrics, or placeholder product claims.
7. Design from the analysis pipeline: capture first, result second, explanation
   third.
8. Treat validation warnings as actionable state, not decorative helper copy.
9. Maintain accessible focus, labels, keyboard behavior, and contrast when
   customizing generated Radix components.
10. Verify changes with `bun run build` and `bun run lint`. On NixOS, the
    checked-in Biome binary may require a compatible Nix shell to execute.
