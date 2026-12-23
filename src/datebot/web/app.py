from __future__ import annotations

import logging
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from datebot import config, db, face_crops, filters, ideal, ingest, insights, model, wants
from datebot.web.details import profile_details
from datebot.web.links import profile_url

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("datebot.web")

AUTO_RETRAIN_EVERY = 25  # retrain once this many ratings have piled up since the model was trained
_retraining = threading.Lock()


def _retrain_job(model_name: str) -> None:
    """Embed anything new and retrain, on a background thread (CLIP can take a while). Never raises."""
    from datebot import embed

    try:
        with db.session() as conn:
            embed.embed_pending(conn)
            model.train(conn, embed.EMBED_ID, model_name)
    except Exception as e:  # missing embed extra, too few likes/passes, ...: the manual button reports these
        log.warning("automatic retrain failed: %s", e)
    finally:
        _retraining.release()


def maybe_retrain(behind: int | None, model_name: str = "default") -> bool:
    """Start a background retrain when a model exists and is AUTO_RETRAIN_EVERY or more ratings behind."""
    if behind is None or behind < AUTO_RETRAIN_EVERY or not _retraining.acquire(blocking=False):
        return False
    threading.Thread(target=_retrain_job, args=(model_name,), daemon=True).start()
    return True


SEARCH_MIN_CHARS = 3

# Cross-validated scores for the Surprises page. Computing them takes a while, so they are kept until the user asks to
# recalculate; the lock also stops two of these jobs running at once.
_surprise_lock = threading.Lock()
_surprise_cache: dict = {"computed": None}


def _surprise_scores(conn, refresh: bool) -> dict:
    """{ids, y, oof, at, n}: every rated profile's blended out-of-fold score, i.e. what the model said about it
    without having seen your rating. Raises ValueError when there are too few ratings."""
    from datetime import datetime, timezone

    from datebot import embed, evaluate

    with _surprise_lock:
        if _surprise_cache["computed"] is not None and not refresh:
            return _surprise_cache["computed"]
        ids, X, y = model.training_data(conn, embed.EMBED_ID)
        if len(y) == 0:
            raise ValueError("No rated profiles with embeddings yet.")
        evaluate.check_enough(y)
        oof, _ = evaluate.blended_oof(conn, ids, y, evaluate.oof_scores(X, y))
        _surprise_cache["computed"] = {"ids": ids, "y": y, "oof": oof, "n": len(y),
                                       "at": datetime.now(timezone.utc).isoformat()}
        return _surprise_cache["computed"]


def _texts(value):
    """Every string and number saved anywhere in a profile's `extra` JSON (values only, nested too)."""
    if isinstance(value, dict):
        for v in value.values():
            yield from _texts(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _texts(v)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        yield value


class RateBody(BaseModel):
    profile_id: int
    liked: bool


class FakeBody(BaseModel):
    profile_id: int
    is_fake: bool | None  # null clears your mark
    and_pass: bool = False


class FiltersBody(BaseModel):
    min_age: int | None = None
    max_age: int | None = None
    max_distance_km: float | None = None
    blocked_keywords: list[str] = []
    required_keywords: list[str] = []
    reject_height_from_cm: int | None = None
    field_keywords: dict[str, list[str]] = {}


def _stats(conn) -> dict:
    ratings = db.latest_ratings(conn)
    total = conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
    likes = sum(ratings.values())
    unrated = len(db.unrated_profile_ids(conn))
    return {"total": total, "rated": len(ratings), "likes": likes, "passes": len(ratings) - likes,
            "auto_swiped": len(db.auto_swiped_ids(conn)), "unrated": unrated, "hidden": unrated - len(filters.eligible_unrated(conn)),
            "models": model.list_models(), "behind": model.ratings_behind(conn, model.load()),
            "retraining": _retraining.locked(), "retrain_every": AUTO_RETRAIN_EVERY}


def _card(conn, pid: int, score: float | None) -> dict:
    p = db.get_profile(conn, pid)
    return {"id": pid, "name": p.name, "age": p.age, "bio": p.bio, "source": p.source, "score": score,
            "details": profile_details(p), "url": profile_url(p.source, p.external_id),
            "photos": [f"/photos/{Path(x).name}" for x in db.photo_paths(conn, pid)]}


def create_app() -> FastAPI:
    app = FastAPI(title="datebot")
    _surprise_cache["computed"] = None  # a fresh app never reuses another app's cross-validated scores
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    app.mount("/photos", StaticFiles(directory=str(config.photos_dir())), name="photos")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/stats")
    def stats(profile_id: int | None = None):
        """Counts only (cheap): polled by the page so ratings made elsewhere (e.g. capture) show up live.

        With profile_id, also says whether you have since rated that profile elsewhere (`profile_rated`),
        so the page can move on from a card you already swiped in the app.
        """
        with db.session() as conn:
            out = _stats(conn)
            if profile_id is not None:
                out["profile_rated"] = profile_id in db.latest_ratings(conn)
            return out

    @app.get("/api/next")
    def next_profile(model_name: str = "default", profile_id: int | None = None, skip: int | None = None):
        """Next profile to rate: the model's most uncertain pick if a model exists, else oldest unrated.

        With profile_id (the Browse page's "Rate this profile"), that profile is returned instead, as long as it
        exists and is still unrated; otherwise this falls back to the normal pick. With skip, that profile is left out of
        the pick, so the client can preview what comes after the card on screen (it is the card rated next).
        """
        with db.session() as conn:
            trained = model.load(model_name)
            if skip is None and profile_id is not None and profile_id in db.unrated_profile_ids(conn):
                picks = model.most_uncertain(conn, trained, 1, candidates=[profile_id]) if trained else []
                return {"profile": _card(conn, *(picks[0] if picks else (profile_id, None))),
                        "stats": _stats(conn), "model_active": trained is not None}
            eligible = [i for i in filters.eligible_unrated(conn) if i != skip]  # hard filters: hidden profiles are never shown
            card = None
            if trained:
                picks = model.most_uncertain(conn, trained, 1, candidates=eligible)
                if picks:
                    card = _card(conn, *picks[0])
            if card is None:
                ids = eligible
                if ids:
                    card = _card(conn, ids[0], None)
            return {"profile": card, "stats": _stats(conn), "model_active": trained is not None}

    @app.get("/api/review")
    def review(model_name: str = "default", limit: int = 100):
        """Audit of the bot's swipes (with your verdict if you gave one) and the cards it left for you."""
        with db.session() as conn:
            trained = model.load(model_name)
            human = db.latest_ratings(conn)

            def entry(pid: int, **kw) -> dict:
                c = _card(conn, pid, model.score_profile(conn, trained, pid) if trained else None)
                return {"id": pid, "name": c["name"], "age": c["age"], "bio": c["bio"], "source": c["source"],
                        "url": c["url"], "score": c["score"], "details": c["details"], "photos": c["photos"][:3], **kw}

            auto = []
            for row in db.auto_swipe_log(conn, limit):
                pid = row["profile_id"]
                auto.append(entry(pid, bot_liked=bool(row["liked"]), at=row["created_at"], yours=human.get(pid)))
            pending = []
            if trained:
                for pid, _ in model.most_uncertain(conn, trained, 50, candidates=filters.eligible_unrated(conn)):
                    pending.append(entry(pid))
            unreviewed = [a for a in auto if a["yours"] is None]
            return {"auto": auto, "pending": pending, "model_active": trained is not None,
                    "summary": {"auto": len(auto), "unreviewed": len(unreviewed),
                                "disagreed": sum(a["yours"] is not None and a["yours"] != a["bot_liked"] for a in auto),
                                "agreed": sum(a["yours"] == a["bot_liked"] for a in auto)},
                    "stats": _stats(conn)}

    @app.get("/review")
    def review_page():
        return FileResponse(STATIC / "review.html")

    @app.get("/api/browse")
    def browse(model_name: str = "default"):
        """Read-only list of every saved profile with the model's score and your rating (if any). Rates nothing."""
        with db.session() as conn:
            trained = model.load(model_name)
            human = db.latest_ratings(conn)
            items = []
            for (pid,) in conn.execute("SELECT id FROM profiles ORDER BY id").fetchall():
                p = db.get_profile(conn, pid)
                items.append({"id": pid, "name": p.name, "age": p.age, "source": p.source, "yours": human.get(pid),
                              "score": model.score_profile(conn, trained, pid) if trained else None})
            return {"items": items, "model_active": trained is not None, "sources": sorted({i["source"] for i in items})}

    @app.get("/api/browse/search")
    def browse_search(q: str = ""):
        """Ids of saved profiles whose name, age, app, bio or any saved text field contains q (case-insensitive,
        partial). Fewer than SEARCH_MIN_CHARS characters matches nothing (the page then shows everyone)."""
        needle = q.strip().casefold()
        if len(needle) < SEARCH_MIN_CHARS:
            return {"ids": []}
        with db.session() as conn:
            ids = []
            for (pid,) in conn.execute("SELECT id FROM profiles ORDER BY id").fetchall():
                p = db.get_profile(conn, pid)
                parts = [p.name, p.age, p.source, p.bio, *_texts(p.extra)]
                if any(needle in str(x).casefold() for x in parts if x not in (None, "")):
                    ids.append(pid)
            return {"ids": ids}

    @app.get("/api/browse/{profile_id}")
    def browse_profile(profile_id: int, model_name: str = "default"):
        """One profile for browsing: card, the model's score, and what drove it. Rates nothing."""
        with db.session() as conn:
            if not conn.execute("SELECT 1 FROM profiles WHERE id=?", (profile_id,)).fetchone():
                raise HTTPException(404, "unknown profile")
            trained = model.load(model_name)
            emb = db.profile_embeddings(conn, profile_id, trained.embed_model) if trained else None
            why = None
            if trained and emb is not None and emb.size:
                face_crop = face_crops.crop_vectors(conn).get(profile_id)
                why = model.explain_blocks(trained, emb, db.text_embedding(conn, profile_id, trained.embed_model), face_crop)
            card = _card(conn, profile_id, model.score_profile(conn, trained, profile_id) if trained else None)
            return {"profile": card, "yours": db.latest_ratings(conn).get(profile_id), "why": why,
                    "model_active": trained is not None}

    @app.get("/browse")
    def browse_page():
        return FileResponse(STATIC / "browse.html")

    @app.get("/api/surprises")
    def surprises(limit: int = 40, refresh: bool = False):
        """Where the model and your ratings disagree most, both ways. Scores are out-of-fold (the model had not seen
        that rating). `refresh` recomputes them; otherwise the last result is reused (a rating changed since is
        reported per profile as `was` vs `yours`)."""
        from datebot import evaluate

        limit = max(1, min(limit, 200))
        with db.session() as conn:
            try:
                data = _surprise_scores(conn, refresh)
            except ValueError as e:
                raise HTTPException(400, str(e))
            human = db.latest_ratings(conn)
            was = dict(zip(data["ids"], (bool(v) for v in data["y"])))

            def entry(sp) -> dict:
                c = _card(conn, sp.profile_id, sp.score)
                c["photos_total"] = len(c["photos"])
                c["photos"] = c["photos"][:4]
                return {**c, "was": was[sp.profile_id], "yours": human.get(sp.profile_id)}

            found = evaluate.surprises(data["ids"], data["y"], data["oof"], k=limit)
            return {"liked": [entry(x) for x in found if x.liked], "passed": [entry(x) for x in found if not x.liked],
                    "n": data["n"], "computed_at": data["at"], "behind": model.ratings_behind(conn, model.load())}

    @app.get("/surprises")
    def surprises_page():
        return FileResponse(STATIC / "surprises.html")

    @app.get("/api/insights")
    def get_insights(source: str | None = None, fake_threshold: int | None = None):
        """Like-rate statistics per attribute (profile data and CLIP visual guesses); see insights.py.

        Profiles with a fake-score (fake.py) >= fake_threshold are excluded; omit it to keep everyone."""
        with db.session() as conn:
            return insights.build(conn, source or None, fake_threshold=fake_threshold)

    @app.get("/insights")
    def insights_page():
        return FileResponse(STATIC / "insights.html")

    @app.get("/api/wants")
    def get_wants(source: str | None = None, fake_threshold: int | None = None):
        """What the profiles say they want / like (qualities, dealbreakers, prompts, interests); see wants.py."""
        with db.session() as conn:
            return wants.build(conn, source or None, fake_threshold=fake_threshold)

    @app.get("/wants")
    def wants_page():
        return FileResponse(STATIC / "wants.html")

    @app.get("/api/ideal")
    def get_ideal(source: str | None = None, fake_threshold: int | None = None, model_name: str = "default"):
        """Your preferred value per attribute, an image-generator prompt, and the seen profiles closest to it."""
        with db.session() as conn:
            return ideal.build(conn, source or None, fake_threshold=fake_threshold, model_name=model_name)

    @app.get("/ideal")
    def ideal_page():
        return FileResponse(STATIC / "ideal.html")

    @app.get("/api/behavior")
    def get_behavior(name: str = "default"):
        """The trained behaviour model as JSON (bands, rhythm, learned rules), or {"trained": false} with how much data exists."""
        from datebot import behavior_model

        m = behavior_model.load(name)
        with db.session() as conn:
            rows = db.interactions(conn, origin="app")
        sources = sorted({r["source"] for r in rows})
        have = sum(1 for r in rows if name in ("default", "") or r["source"] == name) if name in sources else len(rows)
        out = {"interactions": have, "min_total": behavior_model.MIN_TOTAL, "sources": sources}
        if m is None:
            return {**out, "trained": False}
        return {**out, "trained": True, "model": behavior_model.describe(m)}

    @app.post("/api/behavior/train")
    def train_behavior(name: str = "default", source: str | None = None):
        """(Re)learn the behaviour model (optionally from one app's swipes only, saved under `name`).
        Derived features are refreshed; nothing is deleted."""
        from datebot import behavior_model, embed

        with db.session() as conn:
            try:
                behavior_model.train(conn, embed.EMBED_ID, name, source or None)
            except ValueError as e:
                raise HTTPException(400, str(e))
        return get_behavior(name)

    @app.get("/api/behavior/replay")
    def behavior_replay(lo: float = 0, hi: float = 100, source: str | None = None, liked: bool | None = None,
                        index: int = 0, pref: str = "default"):
        """One of your own recorded swipes in a preference-score range, to replay in the Behaviour page (stays local)."""
        from datebot import behavior_model, embed

        with db.session() as conn:
            return behavior_model.replay(conn, embed.EMBED_ID, source or None, lo, hi, liked, index, pref)

    @app.get("/behavior")
    def behavior_page():
        return FileResponse(STATIC / "behavior.html")

    @app.get("/api/filters")
    def get_filters():
        return asdict(filters.load())

    @app.put("/api/filters")
    def put_filters(body: FiltersBody):
        # Fields the client did not send (the panel has no height/field controls yet) keep their saved value.
        f = filters.Filters(**{**asdict(filters.load()), **body.model_dump(exclude_unset=True)})
        if f.min_age is not None and f.max_age is not None and f.min_age > f.max_age:
            raise HTTPException(400, "min_age is greater than max_age")
        filters.save(f)
        with db.session() as conn:
            return {"filters": asdict(f), "stats": _stats(conn)}

    @app.post("/api/rate")
    def rate(body: RateBody):
        with db.session() as conn:
            if db.get_profile(conn, body.profile_id) is None:
                raise HTTPException(404, "no such profile")
            db.add_rating(conn, body.profile_id, body.liked)
            maybe_retrain(model.ratings_behind(conn, model.load()))
            return _stats(conn)

    @app.post("/api/fake")
    def mark_fake(body: FakeBody):
        """Mark a profile fake (also passes it when `and_pass`, so it leaves the rating queue), real, or clear the mark."""
        with db.session() as conn:
            if db.get_profile(conn, body.profile_id) is None:
                raise HTTPException(404, "no such profile")
            db.set_fake_mark(conn, body.profile_id, body.is_fake)
            if body.is_fake and body.and_pass:
                db.add_rating(conn, body.profile_id, False)
            return _stats(conn)

    @app.post("/api/undo")
    def undo():
        with db.session() as conn:
            pid = db.undo_last_rating(conn)
            if pid is not None and db.fake_marks(conn).get(pid) is True:
                db.set_fake_mark(conn, pid, None)  # undoing "fake + pass" restores the profile fully
            return {"undone_profile_id": pid, "stats": _stats(conn)}

    @app.post("/api/profiles")
    async def add_profile(
        photos: list[UploadFile] = File(...),
        name: str | None = Form(None),
        age: int | None = Form(None),
        bio: str | None = Form(None),
        source: str = Form("manual"),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, up in enumerate(photos):
                suffix = Path(up.filename or "").suffix.lower()
                if suffix not in ingest.IMAGE_EXTS:
                    raise HTTPException(400, f"unsupported image type: {up.filename}")
                f = Path(tmp) / f"{i}{suffix}"
                f.write_bytes(await up.read())
                files.append(f)
            with db.session() as conn:
                pid = ingest.add_from_files(conn, files, source, external_id=ingest.photos_external_id(files),
                                            name=name or None, age=age, bio=bio or None)
                return {"id": pid, "stats": _stats(conn)}

    @app.post("/api/train")
    def train(model_name: str = "default"):
        from datebot import embed

        with db.session() as conn:
            embedded = embed.embed_pending(conn)
            try:
                t = model.train(conn, embed.EMBED_ID, model_name)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return {"embedded": embedded, "n_samples": t.n_samples, "cv_accuracy": t.cv_accuracy,
                    "stats": _stats(conn)}

    @app.get("/api/eval")
    def evaluation(like_precision: float = 0.9, pass_precision: float = 0.95):
        """Plain-text evaluation report (same as `datebot eval`)."""
        from datebot import embed, evaluate
        from datebot.embed import EMBED_ID

        with db.session() as conn:
            embed.embed_pending(conn)
            try:
                report = evaluate.run(conn, EMBED_ID, like_precision, pass_precision)
            except ValueError as e:
                raise HTTPException(400, str(e))

            def describe(pid: int) -> str:
                p = db.get_profile(conn, pid)
                return f"#{pid} {p.name or ''}".strip()

            return {"text": evaluate.format_report(report, describe), "auc": report.headline.auc, "n": report.n}

    @app.post("/api/reset-model")
    def reset_model(model_name: str = "default"):
        return {"removed": model.reset(model_name)}

    @app.post("/api/reset-ratings")
    def reset_ratings():
        with db.session() as conn:
            return {"deleted": db.clear_ratings(conn), "stats": _stats(conn)}

    return app
