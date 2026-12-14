---
name: "Zimtonite"
description: "Modern, Wikipedia-inspired editorial design system for an offline ZIM archive reader, hybrid search engine, and library administration server."
---

## Overview

Zimtonite is an open-source, self-hosted server for ZIM archives (offline Wikipedia, Wiktionary, Stack Exchange, and more). Its visual language is **inspired by Wikipedia, built for today**: generous white space, typography-led hierarchy, serif headlines, Wikipedia-blue links, hairline dividers, infobox-style fact panels, and content before chrome—leaving behind dense gray sidebars, tiny type, boxy tables, and cluttered toolbars.

The mood is **scholarly, quiet, precise, modern, trustworthy, elegant, and editorial**.

Core principles:
- **Content first.** Reading pages are calm: one column of text, a quiet table of contents, no noise.
- **Typography does the work.** Hierarchy comes from type size, weight, and serif-vs-sans contrast, not from colored boxes.
- **Hairlines, not boxes.** Separate with 1px rules and space. Use cards sparingly, mostly in the admin area.
- **Calm admin, honest progress.** Long jobs show stage, progress, speed, ETA, and cost at a glance. No spinners without numbers.
- **Light and dark are equal.** Both themes are first-class.

## Colors

The palette pairs Wikipedia's iconic link blue (`#3366CC` in light, `#7FA8F5` in dark) with Zimtonite's brand teal (`#0E7C7B` in light, `#3BB8B5` in dark) over crisp neutral grounds and hairline rules. Semantic status colors (success, warning, danger) carry state only and are never used decoratively.

- **Background & Surfaces:** Pure white `#FFFFFF` reading ground in light mode (`#0F1215` deep slate-black in dark mode) with subtle tonal steps (`surface`, `surface-2`) for infoboxes, sidebars, and hover states.
- **Link & Primary Action:** Wikipedia blue (`#3366CC` / `#7FA8F5`) for links and primary actions; muted violet (`#6B4BA1` / `#B79CED`) for visited links.
- **Accent:** Zimtonite teal (`#0E7C7B` / `#3BB8B5`) for the faceted crystal logo mark, progress bars, active stage rings, and semantic-index status.

```yaml
colors:
  light:
    bg: "#FFFFFF"
    surface: "#F8F9FA"
    surface-2: "#EEF1F4"
    rule: "#E3E6EA"
    text: "#1A1D21"
    text-muted: "#5B6470"
    link: "#3366CC"
    on-link: "#FFFFFF"
    link-visited: "#6B4BA1"
    accent: "#0E7C7B"
    on-accent: "#FFFFFF"
    accent-soft: "#E6F3F3"
    success: "#1E8E5A"
    on-success: "#121212"
    success-soft: "#EBF7F1"
    warning: "#B7791F"
    on-warning: "#1F1F1F"
    warning-soft: "#FDF6E7"
    danger: "#C53030"
    on-danger: "#FFFFFF"
    danger-soft: "#FDF0F0"
  dark:
    bg: "#0F1215"
    surface: "#161A1F"
    surface-2: "#1E242B"
    rule: "#2A3139"
    text: "#E6E8EB"
    text-muted: "#9AA4AF"
    link: "#7FA8F5"
    on-link: "#0F1215"
    link-visited: "#B79CED"
    accent: "#3BB8B5"
    on-accent: "#0F1215"
    accent-soft: "#122A2B"
    success: "#34D399"
    on-success: "#0F1215"
    success-soft: "#112920"
    warning: "#F59E0B"
    on-warning: "#0F1215"
    warning-soft: "#292011"
    danger: "#F87171"
    on-danger: "#0F1215"
    danger-soft: "#2D1618"
```

## Typography

A three-family typographic system creates effortless distinction between editorial prose, interface controls, and telemetry:
- **Headlines (`Source Serif 4`, weight 600):** Nods to Wikipedia's Linux Libertine while remaining crisp and modern for display titles, article H1/H2 headings, search result titles, and hero progress figures.
- **UI & Reading Body (`Inter`, weights 400/500/600):** Clean, legible sans-serif for 17px/28px reading prose (68–72ch measure), navigation, forms, and metadata.
- **Monospace (`JetBrains Mono`, weight 400/500):** Used with `tabular-nums` for logs, ZIM UUIDs, chunk counts, throughput rates, ETAs, and aligned table figures.
- **Icons:** Thin-line Material Symbols Outlined (`wght` 300, `FILL` 0) matching a 1.5px stroke aesthetic.

```yaml
typography:
  display-lg:
    fontFamily: "Source Serif 4"
    fontSize: 44px
    fontWeight: 600
    lineHeight: 52px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Source Serif 4"
    fontSize: 32px
    fontWeight: 600
    lineHeight: 40px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Source Serif 4"
    fontSize: 36px
    fontWeight: 600
    lineHeight: 44px
    letterSpacing: -0.25px
  headline-lg-mobile:
    fontFamily: "Source Serif 4"
    fontSize: 28px
    fontWeight: 600
    lineHeight: 36px
    letterSpacing: -0.2px
  headline-md:
    fontFamily: "Source Serif 4"
    fontSize: 26px
    fontWeight: 600
    lineHeight: 34px
  headline-sm:
    fontFamily: "Source Serif 4"
    fontSize: 20px
    fontWeight: 600
    lineHeight: 28px
  title-md:
    fontFamily: "Inter"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 26px
  body-lg:
    fontFamily: "Inter"
    fontSize: 17px
    fontWeight: 400
    lineHeight: 28px
  body-md:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 22px
  label-md:
    fontFamily: "Inter"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
  label-sm:
    fontFamily: "Inter"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 18px
  mono-md:
    fontFamily: "JetBrains Mono"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
  mono-sm:
    fontFamily: "JetBrains Mono"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
```

## Layout & Spacing

Built on a strict **8px spacing grid** (with a 4px half-step for micro-adjustments). Page gutters are **32px on desktop** and **16px on mobile**.

- **Top Bar:** 56px tall across all screens with a 1px bottom hairline.
- **Reader Layout:** Centered single-column reading measure (68–72ch) with a 220px sticky left table of contents on desktop and a right-floating infobox inside the content column.
- **Admin Layout:** 240px left sidebar (`surface` background, 1px `rule` right border) with Library, Jobs (with live running count badge), Providers, System, and Settings. Admin content is capped at 1200px max width.
- **Responsive Reflow:** Below 1200px (tablet), the admin sidebar collapses to an icon rail, the article TOC becomes a dropdown, and the search results right rail hides. Below 768px (mobile), the top bar condenses to logo + search icon and infoboxes flow inline after the lead paragraph.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 48px
  page-desktop: 32px
  page-mobile: 16px
```

## Elevation & Depth

Zimtonite uses **hairlines, not boxes**. Hierarchy and separation rely on 1px `rule` borders, generous whitespace, and subtle tonal surface shifts (`bg` → `surface` → `surface-2`). Shadows are almost entirely absent; only floating popovers, dropdowns, and the command palette use a single soft ambient shadow (`0 1px 2px rgba(0,0,0,.06), 0 4px 12px rgba(0,0,0,.04)`).

## Shapes

Restrained, utilitarian corner radii:
- **Cards, panels, and inputs:** `10px`
- **Small buttons and inner controls:** `6px`
- **Pills, status badges, and segmented controls:** `999px`

```yaml
rounded:
  sm: 6px
  DEFAULT: 10px
  md: 10px
  lg: 12px
  full: 999px
```

## Motion & Micro-interaction

Motion is crisp, quiet, and functional (`150–200ms ease-out`). Progress bars animate smoothly; nothing bounces, pulses decoratively, or animates layout geometry.

```yaml
motion:
  state-change:
    duration: 150ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 200ms
    delay: 0ms
    timingFunction: ease-out
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: ease-in
```

## Voice & Content Strategy

Copy is **calm, scholarly, and direct**. Sentence case is used for all headings, navigation items, buttons, and labels. Actions are labeled with clear verbs ("Add book", "Pause", "Download log", "Check provider") rather than generic labels.

Numbers, durations, file sizes, and telemetry use `tabular-nums` in monospace where aligned (e.g., `8,412,330 / 18,034,112 chunks · 1,284 chunks/s · ETA 2h 05m`). Error and degraded states always pair a plain-spoken explanation with a concrete next action.

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
- **Tabs** → `@components/tabs.html` — `tabs-horizontal`, `tabs-with-icon`
