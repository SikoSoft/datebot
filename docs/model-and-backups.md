# The model, the profiles, and backing them up

## How the model is stored

A trained model is a single [joblib](https://joblib.readthedocs.io/) file (Python pickle format) in
`data/models/`, written by `model.train` and read by `model.load`:

| file | what it is |
|---|---|
| `data/models/<name>.joblib` | the taste model (`default.joblib` unless you pass `--name`) |
| `data/models/face-<name>.joblib` | the optional face-only model (`datebot face-train`) |
| `data/models/behavior/<name>.joblib` | the swipe-behaviour model (`datebot behavior train`) |
| `data/models/face/` | downloaded MediaPipe `face_landmarker.task` plus `reference-v1.npy`; both are fetched or derived, not trained |

The taste model is a `Trained` dataclass (`model.py`) holding:

- `clf`: a `PhotoAverageLR`, which wraps a scikit-learn `LogisticRegression`. Its learned state is one weight per
  CLIP dimension (768 numbers) plus an intercept.
- Metadata: `embed_model` (which CLIP produced the vectors, e.g. `ViT-L-14/laion2b_s32b_b82k`), `n_samples`,
  `n_likes`, `cv_accuracy`, `trained_at` and `feature_version`.

Scoring a profile is: take its stored photo embeddings, average them, multiply by the weights, squash to 0-100.
Nothing else is in the file.

Because it is a pickle, only load model files you made yourself. A model whose `feature_version` no longer matches
`FEATURE_VERSION` is ignored by `load` and must be retrained; a model trained on a different CLIP model than the
embeddings now in the db is likewise stale.

## How big it is

Tiny. Measured on the current data (1,169 training profiles):

| file | size |
|---|---|
| `models/default.joblib` | about 4 KB |
| `models/face-default.joblib` | about 7 KB |
| `models/behavior/default.joblib` | about 10 KB |

The size does not grow with the number of profiles. The model is one weight vector of fixed length (the CLIP
dimension), so 100 or 100,000 ratings produce the same ~4 KB file. The only large thing in `data/models/` is the
downloaded `face/face_landmarker.task` (about 3.7 MB), which is not trained. For scale, the photos are several GB and
`datebot.db` is about 100 MB.

## How the model relates to the saved profiles

The model contains **no profiles, photos, or ratings**, and no references to them (no profile ids). It is a
*summary* learned from them, derived like this:

```
photos (files) --embed--> photos.embedding (in datebot.db) --+
                                                              +--train--> models/<name>.joblib
ratings (your yes/no, origin != 'auto') ----------------------+
```

Consequences:

- **The model is fully regenerable.** Delete it and `datebot train` rebuilds it in seconds from the ratings and
  embeddings in `datebot.db`. `datebot reset-model` does exactly that deletion.
- **The reverse is not true.** You cannot recover profiles, photos or ratings from a model. The db and photos are
  the irreplaceable data; the model is a cache of what they taught.
- **The model is a snapshot in time.** It only reflects ratings up to its `trained_at`. Rate more, then retrain
  (the UI and `datebot stats` show how many ratings it is behind).
- **Which profiles trained it** is decided at train time, not stored: the latest non-`auto` rating per profile,
  minus profiles that trip a hard filter, minus profiles without embeddings. Retraining on a restored db gives the
  same model.
- **Named snapshots** (`datebot train --name v2`) let you keep several models side by side, for example to compare
  before and after a change. They are independent files.

## Backing up the model

Easiest: it is included in every `datebot backup` (the whole `data/models/` folder, including the behaviour and face
models). Even `--no-photos` keeps it.

By hand, just copy the files:

```bash
cp data/models/default.joblib ~/somewhere/default-$(date +%F).joblib   # one model
cp -R data/models ~/somewhere/models-$(date +%F)                       # all of them
```

To restore, copy the file back into `data/models/` (or run `datebot restore`). Since it can be rebuilt from the db,
the model is the one thing you do not strictly need to back up; it is backed up anyway so a restore is usable
instantly, and so you can return to a particular older model.

## Backing up the profiles

Profiles live in two places, and **both** are needed:

- `data/datebot.db`: SQLite with profiles, bios and prompts, photo records, embeddings, ratings, captured swipes
  and behaviour data.
- `data/photos/`: the image files the photo records point to (the largest part, several GB).

**Use the built-in command:**

```bash
uv run datebot backup                                   # full snapshot to data/backups/<timestamp>/
uv run datebot backup --no-photos                       # db + filters + models only: small, takes seconds
uv run datebot backup --to /Volumes/External/datebot-$(date +%F)   # straight to another disk
uv run datebot restore                                  # put the newest snapshot back
uv run datebot restore data/backups/<folder>            # or a specific one
```

`backup` copies the db with SQLite's online backup API, so it is consistent even while the UI or a capture is
running, and it verifies the result (integrity check plus row counts). A snapshot contains `datebot.db`, `photos/`,
`models/`, `filters.json` and `cache/`. It deliberately leaves out `data/browser/` (a Chrome profile with logins) and the raw
capture dumps. `restore` first saves the current state, so it can be undone, and never deletes photo files.

**Do not** back up `datebot.db` with a plain `cp` while something is running: it can catch the file mid-write. If you
must, stop the UI and captures first, or use `sqlite3 data/datebot.db ".backup 'copy.db'"`.

**Important caveats:**

- `data/backups/` is on the same disk as the data, so it does not protect against a dead or lost disk. Periodically
  write a snapshot elsewhere (`--to` an external drive or a synced folder).
- Full snapshots copy all photos every time (several GB each). Delete old ones in `data/backups/` when you no
  longer need them, or use `--no-photos` for routine safety copies, since photos are content-named and never change.
- These backups hold other people's photos and bios. Keep them private or encrypted, and never commit them
  (`data/` is gitignored).
- Take a backup before anything risky: schema changes, bulk edits, `reset-ratings` (which does it for you), or
  experiments that write to the db.

See also: the "Backups: what is what" table in the [readme](../readme.md) and
[how it works](how-it-works.md#where-things-are-stored).
