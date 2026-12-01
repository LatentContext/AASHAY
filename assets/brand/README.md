# AASHAY brand guide

**Augmentative Alternative System for Indic Languages**

The first A begins with an AAC concept tile. Its check-shaped crossbar represents the verification of selected concepts and polarity before speech. The wide banner shows the relationship between selection, verification, and the speech waveform.

| Placement | Files | Display |
|---|---|---|
| GitHub or demo page | `aashay-hero-{light,dark}-v2.svg` and matching PNGs | Wide banner, 1,600 × 464 layout |
| Compact GitHub header | `aashay-readme-{light,dark}-v2.svg` and matching PNGs | 425 × 64 layout |
| App header and launcher | `aashay-mark-{light,dark}-v2.svg` and matching PNGs | Square mark, typically 32–40 CSS px in the header |
| Website loader | `aashay-loader-v2.gif`, `aashay-loader-2048-v2.gif`, `aashay-loader-still-v2.png` | 512 px and 2,048 px GIFs, 2.40-second loop |

The PNGs carry 2,001 PPI metadata. The SVG and PDF files are vector artwork. The file paths below match the kit.

## Website color and layout

| Role | Light mode | Dark mode |
|---|---|---|
| Primary surface | `#FFFFFF` | `#18263B` |
| Page background | `#F6FAF9` | `#0E1727` |
| Primary text | `#111B2E` | `#FBFCFE` |
| Speak button and focus ring | Jade `#08745D` | Mint `#4EE2B6` |
| Text on Speak | `#FFFFFF` | `#111B2E` |
| Selected tile fill | `#E0F7EF` | `#173D36` |
| Negation label and fill | `#9A431E` on `#FFF0E4` | `#FFD2B0` on `#462B20` |

Use the small mark in the app header and keep the language selector nearby. Give each AAC tile a localized text label and a visible selected state. Keep selected concepts and negation visible while the app checks the text. Show the proposed sentence above **Speak**, with **Edit** available when the user needs to revise it.

Use Noto Sans for English, Noto Sans Devanagari for Hindi and Marathi, and Noto Sans Gujarati for Gujarati. The included `aashay-theme.css` provides the theme tokens, minimum touch targets, selected states, and keyboard focus styles. Set `data-theme="dark"` on `<html>` to use the dark tokens.

## GitHub

The SVGs are in this folder (`assets/brand/`). Use the wide banner for a prominent project header. To use the compact header, change `aashay-hero` to `aashay-readme` in both paths.

```html
<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="./assets/brand/aashay-hero-dark-v2.svg">
    <img src="./assets/brand/aashay-hero-light-v2.svg"
         alt="AASHAY: Augmentative Alternative System for Indic Languages">
  </picture>
</h1>
```


## Loading state

Use the 512 px GIF as a small decorative mark. Let the adjacent text reflect the actual status, such as “Checking concepts and polarity…” when the check is running. Reserve 64 × 64 CSS px for either loading image to keep the layout stable.

```html
<div class="aac-loading-status" role="status">
  <picture>
    <source media="(prefers-reduced-motion: reduce)"
            srcset="/assets/brand/aashay-loader-still-v2.png">
    <img src="/assets/brand/aashay-loader-v2.gif" width="64" height="64" alt="">
  </picture>
  <span>Preparing your message…</span>
</div>
```
