"""Gradio front-end for the Roblox game recommender.

Presentation only: every action goes through the same ``GameRecommender``,
likes and dislikes are shared through ``feedback.json``.

    from notebook_app import launch
    demo = launch()

Runs inline in a notebook cell (VS Code, JupyterLab, Colab) and also works as a
normal local web app.  Needs ``gradio``; game icons come from Roblox's public
thumbnail API and are cached in ``thumbnails/icons.json``.
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import time
from functools import partial
from urllib.parse import quote

import pandas as pd
import requests
from PIL import Image, ImageDraw

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The Gradio app needs gradio. Run `pip install gradio` in the kernel's "
        "environment, then restart the kernel."
    ) from exc

from recommender import GameRecommender, K_NEIGHBORS

ICON_ENDPOINT = "https://thumbnails.roblox.com/v1/games/icons"
ROBLOX_SEARCH = "https://www.roblox.com/discover/#/?keyword={query}"
USER_AGENT = "roblox-recommender/1.0"
CARD_CSS = """
.gradio-container { max-width: 1200px !important; }
.rb-card { border: 1px solid #e4e4e4; border-radius: 8px; padding: 6px;
           transition: box-shadow .12s ease, transform .12s ease; }
.rb-card:hover { box-shadow: 0 4px 14px rgba(0,0,0,.12); transform: translateY(-2px); }
.rb-card img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover;
               border-radius: 6px; display: block; margin-bottom: 6px; }
.rb-name { font-weight: 600; font-size: 12px; line-height: 1.25;
           height: 30px; overflow: hidden; }
.rb-meta { color: #777; font-size: 11px; }
.rb-why  { color: #1565c0; font-size: 11px; height: 15px; overflow: hidden; }
.rb-link { font-size: 11px; }
.rb-result { padding: 2px 4px; }
.rb-result-name { font-weight: 600; font-size: 13px; }
.rb-note { color: #b26a00; font-size: 11px; }
.rb-chip { display: inline-block; background: #eef2f7; border-radius: 999px;
           padding: 2px 9px; margin: 2px 4px 2px 0; font-size: 12px; color: #333; }
.rb-chip.hidden { background: #fdeceb; color: #8a2b24; }
"""

DIVERSITY = 0.30
NOVELTY = 2


#### Game icons
class IconBook:
    """One batched thumbnail lookup per refresh, cached to ``icons.json``."""

    def __init__(self, cache_dir="thumbnails", size=150, timeout=10):
        self.dir = cache_dir
        self.path = os.path.join(cache_dir, "icons.json")
        self.size = int(size)
        self.timeout = timeout
        self.urls = {}
        self._failed = set()
        self._placeholders = {}
        os.makedirs(cache_dir, exist_ok=True)
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = json.load(fh)
            self.urls = {int(k): str(v) for k, v in raw.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            self.urls = {}

    def _save(self):
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump({str(k): v for k, v in self.urls.items()}, fh)
        except OSError:
            pass

    def prefetch(self, games):
        wanted = []
        for uid, _name in games:
            uid = int(uid)
            if uid not in self.urls and uid not in self._failed:
                wanted.append(uid)
        wanted = list(dict.fromkeys(wanted))
        if not wanted:
            return

        try:
            response = requests.get(
                ICON_ENDPOINT,
                params={
                    "universeIds": ",".join(str(uid) for uid in wanted),
                    "size": f"{self.size}x{self.size}",
                    "format": "Png",
                    "isCircular": "false",
                },
                timeout=self.timeout,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            data = response.json().get("data", [])
        except (requests.RequestException, ValueError):
            self._failed.update(wanted)
            return

        found = set()
        for item in data:
            universe_id = int(item.get("targetId") or 0)
            url = item.get("imageUrl")
            if url and item.get("state") == "Completed":
                self.urls[universe_id] = url
                found.add(universe_id)
        self._failed.update(uid for uid in wanted if uid not in found)
        if found:
            self._save()

    def url(self, universe_id, name=""):
        universe_id = int(universe_id)
        return self.urls.get(universe_id) or self._placeholder(universe_id, name)

    def _placeholder(self, universe_id, name):
        """A data: URI tile with the game's initials, so nothing ever breaks."""
        if universe_id in self._placeholders:
            return self._placeholders[universe_id]

        image = Image.new("RGB", (self.size, self.size), (232, 234, 240))
        draw = ImageDraw.Draw(image)
        initials = "".join(part[0] for part in str(name).split()[:2]).upper() or "?"
        text = initials[:2]
        try:
            box = draw.textbbox((0, 0), text)
            draw.text(
                ((self.size - (box[2] - box[0])) / 2, (self.size - (box[3] - box[1])) / 2),
                text,
                fill=(95, 101, 116),
            )
        except Exception:
            pass
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        self._placeholders[universe_id] = uri
        return uri


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
class RecommenderApp:
    """Builds the Blocks UI.  Card slots are fixed so every button is bound once."""

    def __init__(
        self,
        rec=None,
        n=10,
        per_row=5,
        n_results=6,
        max_cards=30,
        feedback_path="feedback.json",
        cache_dir="thumbnails",
    ):
        self.rec = rec or GameRecommender(feedback_path=feedback_path)
        self.n = max(int(n), 1)
        self.per_row = max(int(per_row), 1)
        self.n_results = max(int(n_results), 1)
        self.max_cards = max(self.n, int(max_cards))
        self.slots = self.max_cards
        self.icons = IconBook(cache_dir)
        # Advanced by Refresh / Surprise me so repeated clicks reshuffle.
        self._shuffle_seed = 0

        # Pay the one-time model import here rather than during a click.
        try:
            self.rec.warm()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Warning: could not preload the sentence model ({exc})")

        self._build()
        self._apply(self._payload("", DIVERSITY, NOVELTY))

    # -- layout ----------------------------------------------------------
    def _build(self):
        with gr.Blocks(title="Roblox Game Recommender") as demo:
            gr.Markdown(
                "# Roblox Game Recommender\n"
                "Search for a game you enjoy, then use **♥** on any result or card to "
                "save it and **✕** to hide it.  Likes and dislikes are saved to "
                "`feedback.json`."
            )

            with gr.Row():
                self.search_box = gr.Textbox(
                    placeholder="Search a game, e.g. adopt me",
                    show_label=False,
                    scale=5,
                )
                self.search_btn = gr.Button("Search", variant="primary", scale=1)

            self.search_status = gr.Markdown("")

            self.result_columns, self.result_htmls = [], []
            self.result_states, self.result_like, self.result_hide = [], [], []
            for _ in range(self.n_results):
                with gr.Column(visible=False, elem_classes=["rb-result-row"]) as column:
                    with gr.Row(equal_height=True):
                        text = gr.HTML("", scale=6)
                        like = gr.Button("♥ Like", size="sm", scale=1)
                        hide = gr.Button("✕ Hide", size="sm", scale=1)
                state = gr.State(-1)
                self.result_columns.append(column)
                self.result_htmls.append(text)
                self.result_states.append(state)
                self.result_like.append(like)
                self.result_hide.append(hide)

            self.taste = gr.HTML("")
            with gr.Row():
                self.likes_group = gr.CheckboxGroup(choices=[], label="Liked")
                self.hidden_group = gr.CheckboxGroup(choices=[], label="Hidden")
            self.remove_btn = gr.Button("Remove selected from taste", size="sm")

            with gr.Row():
                sizes = sorted({self.n} | {
                    x for x in range(self.n, self.max_cards + 1, 5)
                } | {self.max_cards})
                self.shown = gr.Dropdown(
                    choices=sizes, value=self.n, label="Games shown",
                    interactive=True,
                )
                self.variety = gr.Slider(
                    0.0, 0.8, value=DIVERSITY, step=0.05, label="Variety",
                    interactive=True,
                )
                self.novelty = gr.Slider(
                    0, 4, value=NOVELTY, step=1,
                    label="Outside of Preferences", interactive=True,
                )
                self.neighbors = gr.Slider(
                    1, 5, value=K_NEIGHBORS, step=1,
                    label="Taste Blending", interactive=True,
                )

            with gr.Row():
                self.refresh_btn = gr.Button("Refresh")
                self.surprise_btn = gr.Button("Surprise me")
                self.reset_btn = gr.Button("Reset taste", variant="stop")

            self.slot_columns, self.slot_htmls = [], []
            self.slot_states, self.slot_like, self.slot_hide = [], [], []
            for start in range(0, self.slots, self.per_row):
                with gr.Row(equal_height=True):
                    for _ in range(start, min(start + self.per_row, self.slots)):
                        with gr.Column(scale=1, min_width=155) as column:
                            card = gr.HTML("")
                            with gr.Row():
                                like = gr.Button("♥", size="sm", scale=1)
                                hide = gr.Button("✕", size="sm", scale=1)
                        state = gr.State(-1)
                        self.slot_columns.append(column)
                        self.slot_htmls.append(card)
                        self.slot_states.append(state)
                        self.slot_like.append(like)
                        self.slot_hide.append(hide)

            self.status = gr.Markdown("")

            # Output order used by both _pack() and the event wiring.
            self.outputs = [
                self.search_status,
                self.taste,
                self.likes_group,
                self.hidden_group,
                self.status,
            ]
            for i in range(self.n_results):
                self.outputs += [
                    self.result_htmls[i], self.result_states[i], self.result_columns[i]
                ]
            for i in range(self.slots):
                self.outputs += [
                    self.slot_htmls[i], self.slot_states[i], self.slot_columns[i]
                ]
            self._wire()

        self.demo = demo

    def _bind(self, button, state, action, inputs):
        """Wire one like/hide button to ``_act`` without repeating lambdas."""
        button.click(
            partial(self._act, action),
            inputs=[state, *inputs],
            outputs=self.outputs,
            show_progress="minimal",
        )

    def _wire(self):
        knobs = [self.variety, self.novelty, self.shown, self.neighbors]
        search_inputs = [self.search_box, *knobs]

        for trigger in (self.search_btn.click, self.search_box.submit):
            trigger(self._on_search, inputs=search_inputs, outputs=self.outputs)

        for like, hide, state in zip(
            self.result_like, self.result_hide, self.result_states
        ):
            self._bind(like, state, "like", search_inputs)
            self._bind(hide, state, "hide", search_inputs)
        for like, hide, state in zip(
            self.slot_like, self.slot_hide, self.slot_states
        ):
            self._bind(like, state, "like", search_inputs)
            self._bind(hide, state, "hide", search_inputs)

        self.remove_btn.click(
            self._on_remove,
            inputs=[self.likes_group, self.hidden_group, *search_inputs],
            outputs=self.outputs,
        )
        self.refresh_btn.click(
            self._on_refresh, inputs=search_inputs, outputs=self.outputs
        )
        self.surprise_btn.click(
            self._on_surprise, inputs=search_inputs, outputs=self.outputs
        )
        self.reset_btn.click(
            self._on_reset, inputs=search_inputs, outputs=self.outputs
        )
        for trigger in (
            self.shown.input, self.variety.release,
            self.novelty.release, self.neighbors.release,
        ):
            trigger(self._on_refresh, inputs=search_inputs, outputs=self.outputs)

    # -- rendering -------------------------------------------------------
    @staticmethod
    def _players(value):
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return "-"

    @staticmethod
    def _rating(value):
        return f"{value:.1f}" if pd.notna(value) else "-"

    def _meta(self, row):
        return (
            f"{self._players(row['active_players'])} playing"
            f" · ★ {self._rating(row['rating'])}"
        )

    def _search(self, query):
        query = (query or "").strip()
        if not query:
            return pd.DataFrame(), ""
        try:
            return self.rec.search(query, n=self.n_results), f"**{query}**"
        except Exception as exc:  # pragma: no cover - defensive
            return pd.DataFrame(), f"Search failed: {exc}"

    def _result_rows(self, frame):
        if frame is None or frame.empty:
            return []
        liked = self.rec.feedback.ids("likes")
        hidden = self.rec.feedback.ids("dislikes")
        rows = []
        for _, row in frame.iterrows():
            uid = int(row["universe_id"])
            if uid in liked:
                note = " · <span style='color:#2e7d32'>liked ✓</span>"
            elif uid in hidden:
                note = " · <span style='color:#b26a00'>hidden</span>"
            elif not bool(row.get("in_catalog", True)):
                note = " · <span style='color:#b26a00'>not in rec pool</span>"
            else:
                note = ""
            rows.append({
                "uid": uid,
                "html": (
                    "<div class='rb-result'>"
                    f"<div class='rb-result-name'>{html.escape(str(row['name'])[:70])}</div>"
                    f"<div class='rb-meta'>{self._meta(row)}{note}</div>"
                    "</div>"
                ),
            })
        return rows

    def _card(self, row):
        uid = int(row["universe_id"])
        name = str(row["name"])
        url = self.icons.url(uid, name)
        similarity = row.get("similarity")
        score = f" · {float(similarity):.2f}" if pd.notna(similarity) else ""
        reason = html.escape(str(row.get("reason", "")))
        link = ROBLOX_SEARCH.format(query=quote(name))

        return {
            "uid": uid,
            "html": (
                "<div class='rb-card'>"
                f"<img src='{html.escape(url)}' alt=''>"
                f"<div class='rb-name'>{html.escape(name[:42])}</div>"
                f"<div class='rb-meta'>{self._meta(row)}</div>"
                f"<div class='rb-why'>{reason}{score}</div>"
                f"<div class='rb-link'><a href='{link}' target='_blank'>"
                "open in Roblox</a></div>"
                "</div>"
            ),
        }

    def _chips(self, entries, kind):
        if not entries:
            return ""
        chips = "".join(
            f"<span class='rb-chip{' hidden' if kind == 'hidden' else ''}'>"
            f"{html.escape(entry['name'][:28])}</span>"
            for entry in entries
        )
        return f"<div style='font-size:12px;color:#555;margin:6px 0 2px 0'>{kind.title()}</div>{chips}"

    def _taste(self):
        likes = self.rec.feedback.entries("likes")
        hidden = self.rec.feedback.entries("dislikes")
        body = self._chips(likes, "liked") + self._chips(hidden, "hidden")
        if not likes and not hidden:
            body = (
                "<div style='font-size:12px;color:#888;margin:6px 0'>"
                "No taste saved yet - search for a game above, or start from "
                "<b>Surprise me</b>.</div>"
            )
        return body

    def _recommend_frame(self, mode, diversity, novelty, seed, count, note,
                         k_neighbors=K_NEIGHBORS):
        try:
            count = int(count or self.n)
        except (TypeError, ValueError):
            count = self.n
        count = max(1, min(count, self.max_cards))

        frame = None
        if mode == "recommend":
            try:
                frame, _missing = self.rec.recommend(
                    n=count, diversity=float(diversity),
                    novelty_slots=int(novelty), seed=seed,
                    k_neighbors=int(k_neighbors),
                )
            except Exception as exc:  # pragma: no cover - defensive
                return None, f"Error: {exc}"
        elif mode == "surprise":
            frame = self.rec.fallback(n=count, seed=seed, randomize=True)
        return frame, note

    def _cards(self, frame):
        if frame is None or frame.empty:
            return []
        self.icons.prefetch([
            (int(row["universe_id"]), str(row["name"]))
            for _, row in frame.iterrows()
        ])
        return [self._card(row) for _, row in frame.iterrows()]

    @staticmethod
    def _status(mode, frame, cards, likes, hidden, elapsed, note):
        if mode == "surprise":
            detail = f"{len(cards)} surprise picks - like a few, then **Refresh**."
        elif frame is None or frame.empty:
            detail = "Nothing to recommend yet."
        elif likes:
            detail = (
                f"{len(cards)} games · {elapsed:.0f} ms · "
                f"{len(likes)} liked, {len(hidden)} hidden"
            )
        else:
            detail = f"{len(cards)} games · {elapsed:.0f} ms · popular picks (cold start)"
        return f"**{note}**  \n{detail}" if note else detail

    @staticmethod
    def _search_status(label, frame, query):
        if label:
            return f"{label} · {len(frame)} matches"
        return "No matches for that search." if (query or "").strip() else ""

    def _payload(self, query, diversity=DIVERSITY, novelty=NOVELTY,
                 note=None, mode="recommend", seed=None, count=None,
                 k_neighbors=K_NEIGHBORS):
        started = time.perf_counter()
        frame, note = self._recommend_frame(
            mode, diversity, novelty, seed, count, note, k_neighbors
        )
        cards = self._cards(frame)
        search_frame, search_label = self._search(query)
        elapsed = (time.perf_counter() - started) * 1000

        likes = self.rec.feedback.entries("likes")
        hidden = self.rec.feedback.entries("dislikes")
        return {
            "results": self._result_rows(search_frame),
            "search_status": self._search_status(search_label, search_frame, query),
            "taste": self._taste(),
            "likes": [(entry["name"][:34], entry["universe_id"]) for entry in likes],
            "hidden": [(entry["name"][:34], entry["universe_id"]) for entry in hidden],
            "status": self._status(
                mode, frame, cards, likes, hidden, elapsed, note
            ),
            "cards": cards,
        }

    @staticmethod
    def _pack_grid(items, total):
        out = []
        for i in range(total):
            if i < len(items):
                out += [items[i]["html"], items[i]["uid"], gr.update(visible=True)]
            else:
                out += ["", -1, gr.update(visible=False)]
        return out

    def _pack(self, payload):
        return [
            payload["search_status"],
            payload["taste"],
            gr.update(choices=payload["likes"], value=[]),
            gr.update(choices=payload["hidden"], value=[]),
            payload["status"],
            *self._pack_grid(payload["results"], self.n_results),
            *self._pack_grid(payload["cards"], self.slots),
        ]

    @staticmethod
    def _apply_grid(items, total, htmls, states, columns):
        for i in range(total):
            item = items[i] if i < len(items) else None
            htmls[i].value = item["html"] if item else ""
            states[i].value = item["uid"] if item else -1
            columns[i].visible = item is not None

    def _apply(self, payload):
        """Set the initial state without firing events (works headless)."""
        self.search_status.value = payload["search_status"]
        self.taste.value = payload["taste"]
        self.likes_group.choices = payload["likes"]
        self.hidden_group.choices = payload["hidden"]
        self.likes_group.value = []
        self.hidden_group.value = []
        self.status.value = payload["status"]
        self._apply_grid(
            payload["results"], self.n_results,
            self.result_htmls, self.result_states, self.result_columns,
        )
        self._apply_grid(
            payload["cards"], self.slots,
            self.slot_htmls, self.slot_states, self.slot_columns,
        )

    # -- events ----------------------------------------------------------
    def _next_seed(self):
        """Advance the shuffle counter so each click gives a new ordering."""
        self._shuffle_seed = (self._shuffle_seed + 1) % (2 ** 31 - 1)
        return self._shuffle_seed

    def _seed(self):
        """Current shuffle (``None`` means untouched, i.e. deterministic)."""
        return self._shuffle_seed or None

    def _on_search(self, query, diversity=DIVERSITY, novelty=NOVELTY, shown=None,
                   neighbors=K_NEIGHBORS):
        return self._pack(self._payload(
            query, diversity, novelty, seed=self._seed(), count=shown,
            k_neighbors=neighbors))

    def _act(self, action, uid, query, diversity=DIVERSITY, novelty=NOVELTY,
             shown=None, neighbors=K_NEIGHBORS):
        try:
            uid = int(uid)
        except (TypeError, ValueError):
            uid = -1
        if uid < 0:
            return self._pack(self._payload(
                query, diversity, novelty,
                note="Pick a game first - click a row or a card.",
                seed=self._seed(), count=shown, k_neighbors=neighbors,
            ))

        try:
            if action == "like":
                self.rec.add_like(uid)
                note = "Saved to your taste."
            elif action == "hide":
                self.rec.add_dislike(uid)
                note = "Hidden - similar games are pushed down."
            elif action == "unlike":
                self.rec.remove_like(uid)
                note = "Removed from your taste."
            else:
                self.rec.remove_dislike(uid)
                note = "Unhidden."
        except KeyError:
            return self._pack(self._payload(
                query, diversity, novelty, note="Could not find that game.",
                seed=self._seed(), count=shown, k_neighbors=neighbors))
        return self._pack(self._payload(
            query, diversity, novelty, note=note,
            seed=self._seed(), count=shown, k_neighbors=neighbors))

    def _on_remove(self, like_ids, hidden_ids, query,
                   diversity=DIVERSITY, novelty=NOVELTY, shown=None,
                   neighbors=K_NEIGHBORS):
        removed = 0
        for uid in like_ids or []:
            removed += bool(self.rec.remove_like(int(uid)))
        for uid in hidden_ids or []:
            removed += bool(self.rec.remove_dislike(int(uid)))
        note = f"Removed {removed} game(s) from your taste." if removed else "Nothing selected."
        return self._pack(self._payload(
            query, diversity, novelty, note=note,
            seed=self._seed(), count=shown, k_neighbors=neighbors))

    def _on_refresh(self, query, diversity=DIVERSITY, novelty=NOVELTY,
                    shown=None, neighbors=K_NEIGHBORS):
        return self._pack(self._payload(
            query, diversity, novelty, seed=self._next_seed(), count=shown,
            k_neighbors=neighbors))

    def _on_surprise(self, query, diversity=DIVERSITY, novelty=NOVELTY,
                     shown=None, neighbors=K_NEIGHBORS):
        return self._pack(self._payload(
            query, diversity, novelty, mode="surprise",
            seed=self._next_seed(), count=shown, k_neighbors=neighbors))

    def _on_reset(self, query, diversity=DIVERSITY, novelty=NOVELTY,
                  shown=None, neighbors=K_NEIGHBORS):
        self.rec.feedback.clear()
        return self._pack(self._payload(
            query, diversity, novelty, note="Taste reset.",
            seed=self._seed(), count=shown, k_neighbors=neighbors))


_LAST_DEMO = None


def _in_notebook():
    try:
        from IPython import get_ipython

        return get_ipython() is not None
    except Exception:  # pragma: no cover - IPython not installed
        return False


def launch(
    n=10,
    per_row=5,
    n_results=6,
    max_cards=30,
    share=False,
    inline=True,
    feedback_path="feedback.json",
    cache_dir="thumbnails",
    rec=None,
):
    """Build the app, show it, and return it (re-launching closes the old one)."""
    global _LAST_DEMO
    if _LAST_DEMO is not None:
        try:
            _LAST_DEMO.close()
        except Exception:
            pass

    print("Starting the Roblox recommender (first run loads the sentence model)...",
          flush=True)
    app = RecommenderApp(
        rec=rec, n=n, per_row=per_row, n_results=n_results,
        max_cards=max_cards, feedback_path=feedback_path, cache_dir=cache_dir,
    )
    in_notebook = _in_notebook()
    app.demo.launch(
        inline=bool(inline) and in_notebook,
        height=900,
        # In a notebook the cell must return so later cells can run; gradio
        # otherwise blocks the kernel thread even with inline=True.
        prevent_thread_lock=in_notebook,
        share=bool(share),
        quiet=True,
        css=CARD_CSS,
        run_history=False,
    )
    print(f"Ready at {app.demo.local_url}  (Ctrl-click to open in a browser)",
          flush=True)
    _LAST_DEMO = app.demo
    return app.demo
