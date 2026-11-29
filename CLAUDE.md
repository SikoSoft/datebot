# CLAUDE.md

## Project

Datebot: learns the user's dating preferences from their own swipes and scores profiles 0–100, to eventually automate swiping on apps like Tinder, Hinge and Badoo. The model must be trainable over time and resettable at will.

## Git workflow (always follow)

- Work directly on `master` unless the user says otherwise.
- Commit every change in clean, separate, logically scoped commits (one concern per commit; never lump unrelated changes together).
- Always push to `origin master` after committing. Never leave commits unpushed.
- Write clear, imperative commit messages.

## Working style

- Ask the user clarifying questions on open decisions rather than guessing.
- Keep all profile data (other people's photos) local by default.

## Setup and commands

- Python 3.12 + `uv`. Always sync with all extras: `uv sync --extra embed --extra ui --extra capture --extra phone --extra face`.
- Tests: `uv run pytest -q -m "not slow"` (slow = CLIP embedding and real-Chrome tests; ~91 fast tests, all passing).
- CLI: `datebot --help`. Main commands: `import`, `embed`, `train`, `score`, `eval`, `ui`, `stats`, `filters`, `reset-model`, `reset-ratings`, `behavior train|show|reset|clear-data`, `capture tinder|badoo|hinge|hinge-replay|hinge-probe`, `autoswipe tinder|badoo`. See `readme.md` for usage.
- All personal data is under gitignored `data/` (override with `DATEBOT_HOME`). Never commit it.

## Architecture (src/datebot)

- `db.py` SQLite. Ratings have an `origin`: `manual` (rated in UI), `app` (your own captured swipe), `auto` (the bot's swipe). **`auto` must never become a training label**; `latest_ratings` already excludes it.
- `embed.py` local CLIP embeddings (photos; bio/prompts/interests embedded per line, pooled to [mean, max]). `model.py` features (`featurize`: photo mean, photo max, lead photo, text mean, text max, has_text; `FEATURE_VERSION` 3) + LogisticRegression, score = P(like)*100, named snapshots in `data/models/`.
- `filters.py` hard deal-breakers (age, distance, keywords, height, field-scoped keywords) applied before the model. Rated profiles that trip a rule are excluded from `model.training_data` (never deleted).
- `evaluate.py` out-of-fold evaluation and the auto-swipe score bands (`suggest_thresholds`).
- `capture/` passive Chrome listeners: `tinder.py` parsers, `recorder.py`, `browser.py` (listener, observer hooks, PageDriver), `discover.py` (raw traffic dump for unmapped sites).
- `autoswipe/` `logic.py` (bands, card queue, handshake, governor), `runner.py` (controller with halt-on-surprise), `assess.py` (DB/model glue).
- `capture/hinge.py` (verified parser + `HingeSession` joining `user/v3/public` and `content/v2/public`), `hinge_addon.py` (mitmproxy addon run by `datebot capture hinge`), `hinge_probe.py` (raw traffic dump).
- `behavior.py` (`derive`: raw inputs -> features; `FEATURE_VERSION`), `interactions.py` (`InteractionTracker`: per-run session, card start time, one interaction per swipe), `capture/telemetry.py` (injected passive listener + `EventBuffer`; records pointer at full rate incl. coalesced samples, down/up, hover, full wheel, scroll, touch, plus carried context events `env`/`v`/`ly` = device, window geometry, element rects), `behavior_model.py` (per-score-band distributions, rhythm, `sample_dwell_ms`; saved under `data/models/behavior/`). Tables `sessions`/`interactions` (raw zlib JSON + derived features; profile/rating links nullable). Only `origin='app'` interactions are ever learned from. Hinge gives timing only (proxy); pointer/scroll data exists only for Tinder/Badoo browser capture.
- Faces: `face.py` (MediaPipe Face Landmarker; raw 478 landmarks/blendshapes/pose in `faces`, crops CLIP-embedded per `CROP_LAYOUT`; `datebot faces`), `face_metrics.py` (pose-normalised measurements: fWHR, jaw, brows, lips, eyes, nose, symmetry), `face_traits.py` (per-profile weighted medians, dimorphism composite, CLIP soft axes, bands feeding insights/ideal), `face_model.py` (face-only embedding + trait models; `face-train`, `face-eval`). On the scratch copy the face-crop model scored AUC 0.78 vs 0.76 for full photos. Measurement signs/weights are literature-based guesses; soft axes can pick up styling. No same-person filter yet for group photos.
- `web/` FastAPI rating UI (`datebot ui`); `/behavior` page (`static/behavior.html`) displays the behaviour model (`behavior_model.describe`/`heuristics`) with a client-side swipe simulation. Display only.

## Status (as of 2026-11-25)

Done: rating UI, local model, resettable training, hard filters, text features (per-line, so long Hinge-style prompts are not truncated), lead-photo feature, `eval` photo-vs-text ablation, Tinder passive capture, evaluation tooling, Tinder auto-swipe (observe-only by default, `--live` to act), review queue UI at `/review` (audit bot swipes, your verdicts become `manual` ratings), Badoo web capture (parser verified on real traffic; `capture/badoo.py`, `badoo_browser.py`; `discover.py` remains for mapping new sites).

Behaviour telemetry + model built (browser input events verified in real Chrome; Hinge timing verified with synthetic flows only). The behaviour model is not wired to any action: using it to drive swipes needs the user's explicit decision first.

**Nothing has been tested against live Tinder or Badoo.** Tinder response field names and the card-order/arrow-key assumptions in auto-swipe are unverified; `capture tinder --dump DIR` saves raw responses to debug.

## Next steps (continue in this order)

1. Badoo vote codes are confirmed (2=like, 3=pass).
2. `autoswipe badoo` exists but the keyboard keys on badoo.com are an unverified guess. After the user runs it observe-only and then `--live` once, check the journal (`data/autoswipe.jsonl`); if it halts with "no swipe happened", find the right keys or switch `PageDriver` to clicking the like/pass buttons.
3. **Hinge (iPhone) capture is built and verified against a real session** (traffic readable, not pinned; 41 profiles / 14 swipes parsed). Still to do: user runs `datebot capture hinge` for real (`--extra phone`), optionally `datebot capture hinge-replay data/hinge-probe --import` for the session already captured. Unseen in traffic, so deliberately ignored and reported: a like without a comment and roses (only `note`=like, `skip`=pass are confirmed). No Hinge auto-swipe: ask the user before building anything that acts on their account.
4. Have the user collect ~100 real ratings, run `datebot eval`, and tune from the report.
5. Optional: review-queue UI for the cards auto-swipe leaves to the user (currently only announced in the terminal).

## Working rules learned

- **Every new page route must be reachable from the UI.** When adding a route that serves a page (`FileResponse` of an HTML file), add it to `PAGES` in `web/static/nav.js` (shared header) in the same change, or at minimum link to it from a relevant existing page. `tests/test_web.py::test_every_page_is_linked_in_nav` enforces the nav case; a page deliberately reached only via another page must be added to that test's allowlist.
- **Photos open in the shared gallery, never a new tab.** Any UI page that shows profile photos must use `web/static/gallery.js` (`<script src="/static/gallery.js"></script>`): `galleryImg(srcs, index)` for a clickable thumbnail or `openGallery(srcs, index)` to open it directly. Don't write per-page lightboxes or `window.open(src)`. Used by `/review`, `/surprises` and `/browse`.
- **Behaviour telemetry is privacy-minimal and one-way:** never record keystrokes other than arrow-key names, never learn from `auto` interactions, and never feed the behaviour model into anything that acts on the account (or any timing/motion humanization for the bot) without asking the user first.
- **API documentation:** every endpoint we discover or rely on (any app) is recorded in `docs/api-endpoints.md` with its purpose, data contract and a Verified/Seen/Unverified status. Update it in the same change as the parser; no real data or IDs in it.
- Ask the user (AskUserQuestion) before decisions that act on their account or have no documented answer; they want this.
- Automating swipes violates app ToS and risks account bans: keep warnings in the readme, default to observe-only, never add stealth/detection-evasion.
- **Changing features must stay retroactive, and never drop swiped profiles.** Features are derived from stored data (`photos.position`, `profiles.extra`, ratings), so after changing `featurize` bump `FEATURE_VERSION` and re-train; old ratings are reused as-is. If a new feature needs data that old profiles never captured, do NOT delete or skip those profiles: give them zeros plus an indicator flag (like `has_text`) so they still train the model on everything else, and exclude them only from comparisons that need the new data (e.g. the `eval` ablation). Text vectors carry `db.TEXT_LAYOUT` in `text_embed_model`; bump it to re-embed from stored text.
- **Record more than you think you need.** When implementing new functionality, always lean toward capturing more information than seems necessary (raw inputs at full rate, device/window/layout context, timestamps, source ids), stored raw so features can be re-derived later; data not recorded now cannot be recovered. The exceptions are the privacy limits above (arrow-key names only, no profile text in descriptors, no `auto` data in training) and keeping everything local.
- Don't invent API field names: verify from real traffic, mark unverified parsers clearly.
