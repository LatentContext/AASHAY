# AASHAY interface redesign ("pro" layout), 2026-12-01

Built from the review of the previous screen. Two layouts live side by side; every new rule needs `html[data-ui="pro"]`, so
**Classic** is the layout of commit `2ce0104` (git tag `ui-before-redesign`) and is still there.

## Going back (about a second, no restart)
| What | How | Scope |
|---|---|---|
| Switch in the app | Settings > Preferences > Interface, or press **Ctrl+Alt+U** | this person |
| Link | add `?ui=classic` to the address (`?ui=pro` comes back) | this person |
| Operator | `indic-generative-aac/scripts/ui_rollback.sh classic` (`pro` to undo; `status`) | everybody, also overrides saved personal choices |
| Files | `indic-generative-aac/scripts/ui_rollback.sh restore-files` (git checkout of the tag) | working tree |

The operator command changes one constant in `frontend/ui-mode.js` (took 0.02 s); the frontend is served uncached.

## What changed
- one message bar (chips + three tools + suggestions) with Speak beside it; the message card only appears when the sentence was made or polished (it stays in the page for screen readers)
- word area 60 % of a 1366x800 screen (was 33 %), flat tiles tinted by word type with a hairline, no top bar or shadow
- no outline around pop-ups or sections (a shadow over the dimmed page separates a window; sections are a heading over a divider); jade only for selected, focus and primary
- header: clock removed; every header button is a thumbnail only (no words; the names stay as tooltips and for screen readers): language as a letter in its own script (A / अ / ગ / म), Wi-Fi icon for Online/Offline, pin, speaker, accessibility figure, pointer, gear
- two different accessibility entries: the figure icon opens the Accessibility options window (text size and similar); the pointer icon (tooltip "Access settings") opens the panel "How do you choose a button?" (tap, switch scanning, dwell, timing, two switches, colour words by type) just under it. The floating button that used to open that panel is hidden in the new layout and replaced by the pointer icon (an earlier version of this note wrongly said the figure icon covered it)
- Core page, new layout: the words are in colour order (pink answers Yes/Maybe/OK, No, yellow pronouns, green verbs, blue describing words) and fill the grid column by column, top to bottom. Every colour is one connected block: tiles of a colour touch side to side, never only at a corner. Where two colours share a column the search (`placeColourColumns` in index.html, tested for every row count 3-14) puts them in the order that keeps both blocks connected, e.g. on a laptop (4 rows) column 3 has green in row 1 and the yellow tail below, green continues down column 4 (an L), blue starts in the bottom row of column 4. Yes stays the top-left tile, and the page order follows the screen column by column so keyboard and switch scanning move the way the eye does. The number of rows depends on the columns the window has (8 / 6 / 8 / 4 / 3). Classic keeps the old order and row-by-row layout
- five text sizes: 14, 16, 18, 24, 32 px (symbols are pictures: 32 px on tiles, 24 px on tabs)
- calm by default: no looping animation except spinners, the sound bars while speaking and the loader
- every tap target at least 44 x 44
- animated logo: `frontend/brand/aashay-loader-v2.gif` loops without end next to the word AASHAY (app header, sign-in, sign-up, welcome header, footer and preview card); only "reduce motion" in the system or the app's animation switch off shows the still mark instead. The welcome header no longer uses the picture lockup that spelled the name as mark + "ASHAY": it is the animated mark plus the full word AASHAY as text
- sign-in and sign-up are exactly one screen with no scrollbar, at 100 % scale on normal windows (login down to 450 px high, signup to about 600 px high; optional text lines are dropped first). Only on shorter windows `frontend/auth-fit.js` scales the page down, never below 50 %
- sign-in and sign-up header row: logo on the left, "Back to home" as a pill button and the theme toggle together on the right
- white (light) is the default theme on every page, the welcome page included: the theme choice key is now `aac_theme_v2`, so older stored dark choices and the app's old dark flag are ignored once; a choice made afterwards is remembered
- welcome page wording: three Indic languages (Hindi, Marathi, Gujarati); English stays available inside the app

## Measured (headless Chrome, Hindi, same audit script for both layouts)
| | pro | classic |
|---|---|---|
| word area, share of window height 1366x800 / 1366x768 / 390x844 / 768x1024 | 60 / 58 / 43 / 40 % | 33 / 30 / 28 / 44 % |
| distinct text sizes (laptop) | 5 | 15 |
| borders of 2 px or more (laptop) | 0 | 25 |
| tap targets under 44 px (laptop) | 0 | 5 |
| text below WCAG AA contrast | 0 | 1 |
| looping animations at rest | 0 | 8 |
| visible controls on the first laptop screen | 80 | 76 |

## Not done (decisions or work left)
- the visible control count did not fall: controls are labelled and the floating button is gone, but nothing was removed
- one symbol set as the default: emoji stay the default, because the Bliss set does not cover every word and a mix would look worse; needs a decision
- tablet (768 px) is no better than before; a phone shows 43 % of the height to words before scrolling (about 54 % once the header has scrolled away)
- the Core page order is now grouped by colour (a deliberate change of tile positions); words added later are appended inside their colour group, and the number of columns still depends on the window width
- the strings added for the new layout (Auto-speak, Accessibility, Interface, New layout, Classic layout, hint) in Hindi, Marathi and Gujarati need a native-speaker review
- the old browser tests under `tests/browser` fail on login or timeouts even in Classic, so they were not used to judge this change
