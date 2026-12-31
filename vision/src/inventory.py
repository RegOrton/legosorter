"""
What is in which box.

Bricks of any kind go into the box being filled. When it holds its limit, a person puts another
one under the belt and says so. This records every brick, so that parts can be found again.

A brick is never deleted from the records. Taking it out sets `removed_at`, and correcting
its part or colour keeps what it was first recorded as in `seen_as` and `seen_color`.
"""

import itertools
import json
import logging
import math
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from brick_color import colors_called

logger = logging.getLogger(__name__)

BOX_CAPACITY = 30
UNKNOWN = "Unknown"
MIN_COLOR_MARGIN = 0.2  # below this, one colour in three was wrong on real belt videos

SCHEMA = """
CREATE TABLE IF NOT EXISTS boxes (
    id INTEGER PRIMARY KEY,
    capacity INTEGER NOT NULL CHECK (capacity > 0),
    status TEXT NOT NULL CHECK (status IN ('filling', 'closed'))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_box_filling ON boxes (status) WHERE status = 'filling';
CREATE TABLE IF NOT EXISTS parts (id TEXT PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    box_id INTEGER NOT NULL REFERENCES boxes (id),
    part_id TEXT NOT NULL REFERENCES parts (id),
    seen_as TEXT NOT NULL,
    confidence REAL NOT NULL,
    unsure INTEGER NOT NULL,
    image BLOB,
    added_at TEXT NOT NULL,
    removed_at TEXT,
    color TEXT,
    seen_color TEXT,
    alternatives TEXT,
    checked INTEGER NOT NULL DEFAULT 0,
    suggestions TEXT
);
CREATE INDEX IF NOT EXISTS items_present_by_part ON items (part_id) WHERE removed_at IS NULL;
CREATE INDEX IF NOT EXISTS items_present_by_box ON items (box_id) WHERE removed_at IS NULL;
"""


def tidy(text):
    """'Brick  2 x  4' and 'brick 2 x 4' both contain '2x4' after this."""
    return re.sub(r"(?<=\d) *[xX×] *(?=\d)", "x", " ".join(text.split()))


def parse_wanted(text):
    """
    Read a part number that may be followed by a colour, such as '3001' or '3001 red'.

    Returns:
        Tuple of (part number, list of colours that will do, or None for any)
    """
    part, _, color = text.strip().partition(" ")
    if not color.strip():
        return part, None
    colors = colors_called(color)
    if not colors:
        raise ValueError(f"'{color.strip()}' is not a colour that is recognised")
    return part, colors


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Inventory:
    """The records, in one SQLite file. Safe to use from several threads."""

    def __init__(self, path, capacity=BOX_CAPACITY, part_name=None):
        """
        Args:
            path: Database file; created if missing
            capacity: Bricks per box, for boxes added from now on
            part_name: Function that gives the name of a part number, or None
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self._part_name = part_name or (lambda part: None)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        with self._change() as db:  # records made by earlier versions
            columns = {row["name"] for row in db.execute("PRAGMA table_info(items)")}
            for column, kind in (("color", "TEXT"), ("seen_color", "TEXT"), ("alternatives", "TEXT"),
                                 ("checked", "INTEGER NOT NULL DEFAULT 0"), ("suggestions", "TEXT")):
                if column not in columns:
                    db.execute(f"ALTER TABLE items ADD COLUMN {column} {kind}")

    def close(self):
        with self._lock:
            self._db.close()

    @contextmanager
    def _change(self):
        """All or nothing: a crash halfway leaves the records as they were."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _rows(self, sql, *args):
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args)]

    # --- Filling boxes ---

    def _add_part(self, db, part):
        if not db.execute("SELECT 1 FROM parts WHERE id = ?", (part,)).fetchone():
            db.execute("INSERT INTO parts VALUES (?, ?)", (part, self._part_name(part)))

    def _next_box(self, db):
        """The lowest number that is free: an empty box, or one that was never used. Never the box being filled."""
        taken = {row["id"] for row in db.execute("""SELECT id FROM boxes WHERE status = 'filling' OR EXISTS
                                                    (SELECT 1 FROM items WHERE box_id = boxes.id AND removed_at IS NULL)""")}
        return next(n for n in itertools.count(1) if n not in taken)

    def _fill(self, db, box):
        """Make this the box being filled. Adds it if it is new."""
        db.execute("UPDATE boxes SET status = 'closed' WHERE status = 'filling'")
        if not db.execute("UPDATE boxes SET status = 'filling' WHERE id = ?", (box,)).rowcount:
            db.execute("INSERT INTO boxes (id, capacity, status) VALUES (?, ?, 'filling')", (box, self.capacity))

    def _box_to_fill(self, db):
        """The box being filled, or else the next free one."""
        row = db.execute("SELECT id FROM boxes WHERE status = 'filling'").fetchone()
        if row:
            return row["id"]
        box = self._next_box(db)
        self._fill(db, box)
        return box

    def _count(self, db, box):
        return db.execute("SELECT COUNT(*) FROM items WHERE box_id = ? AND removed_at IS NULL", (box,)).fetchone()[0]

    def add(self, part, confidence=1.0, unsure=False, image=None, color=None, alternatives=()):
        """
        Record a brick in the box being filled.

        A full box goes on being filled until `change_box`: only a person knows when another one stands under the belt.

        Returns:
            {'item', 'box', 'box_full'}
        """
        with self._change() as db:
            self._add_part(db, part)
            box = self._box_to_fill(db)
            item = db.execute("""INSERT INTO items (box_id, part_id, seen_as, confidence, unsure, image, added_at,
                                                    color, seen_color, alternatives)
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                              (box, part, part, confidence, bool(unsure), image, _now(), color, color,
                               " ".join(alternatives))).lastrowid
            capacity = db.execute("SELECT capacity FROM boxes WHERE id = ?", (box,)).fetchone()[0]
            return {"item": item, "box": box, "box_full": self._count(db, box) >= capacity}

    def change_box(self, box=None):
        """
        A person put another box under the belt. The next bricks are recorded in it.

        Saying the same twice does no harm. A box that was changed before it was full can come back.

        Args:
            box: Its number, or None for `next_box`

        Returns:
            Its number

        Raises:
            ValueError: if that box is full
        """
        with self._change() as db:
            box = box or self._next_box(db)
            row = db.execute("SELECT capacity FROM boxes WHERE id = ?", (box,)).fetchone()
            if row and self._count(db, box) >= row["capacity"]:
                raise ValueError(f"Box {box} is full. Use box {self._next_box(db)}")
            self._fill(db, box)
        return box

    def next_box(self):
        """The box to put under the belt when the current one is full."""
        with self._lock:
            return self._next_box(self._db)

    def current_box(self):
        """{'id', 'count', 'capacity'} of the box being filled, or None before the first brick."""
        found = [b for b in self.boxes() if b["status"] == "filling"]
        return found[0] if found else None

    # --- Looking things up ---

    def boxes(self):
        return self._rows("""SELECT boxes.*, COUNT(items.id) AS count FROM boxes
                             LEFT JOIN items ON items.box_id = boxes.id AND items.removed_at IS NULL
                             GROUP BY boxes.id ORDER BY boxes.id""")

    def search(self, text=""):
        """
        Bricks in stock, by part and colour, that match every word of `text`: 'red 2x4', '3001', 'gray plate'.

        A word matches a part of the number or name, or a word of the colour: 'red' finds Red and Dark Red,
        but Reddish Brown only while no more than 're' has been typed.

        Returns:
            List of {'part', 'name', 'color', 'count', 'unsure', 'boxes': [{'box', 'count'}]}, most common first
        """
        words = tidy(text).lower().split()
        colors = {w: colors_called(w, exact=False) for w in words}
        rows = self._rows("""SELECT parts.id AS part, parts.name, items.color, items.box_id AS box,
                                    COUNT(*) AS count, SUM(items.unsure) AS unsure
                             FROM items JOIN parts ON parts.id = items.part_id
                             WHERE items.removed_at IS NULL
                             GROUP BY parts.id, items.color, items.box_id ORDER BY items.box_id""")
        found = {}
        for r in rows:
            if not all(w in r["part"].lower() or w in (r["name"] or "").lower() or r["color"] in colors[w] for w in words):
                continue
            entry = found.setdefault((r["part"], r["color"]), {"part": r["part"], "name": r["name"], "color": r["color"],
                                                              "count": 0, "unsure": 0, "boxes": []})
            entry["count"] += r["count"]
            entry["unsure"] += r["unsure"]
            entry["boxes"].append({"box": r["box"], "count": r["count"]})
        return sorted(found.values(), key=lambda e: (-e["count"], e["part"], e["color"] or ""))

    def items(self, box=None, part=None, unsure=False, limit=200, color=None):
        """Bricks in stock, newest first, without their pictures. `color` "" means colour not recorded."""
        where, args = "", []
        for column, value in (("items.box_id", box), ("items.part_id", part), ("IFNULL(items.color, '')", color)):
            if value is not None:
                where += f" AND {column} = ?"
                args.append(value)
        if unsure:
            where += " AND items.unsure"
        rows = self._rows(f"""SELECT items.id, items.box_id AS box, items.part_id AS part, parts.name, items.color, items.seen_as,
                                     items.alternatives, items.suggestions,
                                     items.confidence, items.unsure, items.added_at, items.image IS NOT NULL AS has_image
                              FROM items JOIN parts ON parts.id = items.part_id
                              WHERE items.removed_at IS NULL {where} ORDER BY items.id DESC LIMIT ?""", *args, limit)
        for row in rows:
            row["alternatives"] = (row["alternatives"] or "").split()
            row["suggestions"] = json.loads(row["suggestions"]) if row["suggestions"] else None
        return rows

    def image(self, item):
        """JPEG picture of a brick, or None."""
        rows = self._rows("SELECT image FROM items WHERE id = ?", item)
        return rows[0]["image"] if rows else None

    def plan(self, wanted):
        """
        Which boxes to open for a list of parts.

        Opens as few boxes as it can: the one with the most wanted bricks first. Boxes stand in
        number order with box 1 nearest, so among equals the lowest number wins. Bricks the
        camera was sure about are picked first.

        Args:
            wanted: {'3001' for any colour, or '3001 red': how many}

        Returns:
            {'boxes': [{'box', 'items': [...]}], 'missing': {as in wanted: how many}}

        Raises:
            ValueError: if a colour is not known
        """
        need = {key: count for key, count in wanted.items() if count > 0}
        # The pickiest wishes choose first, so that "any colour" does not take the only red one
        wishes = sorted(((key, *parse_wanted(key)) for key in need), key=lambda w: len(w[2]) if w[2] else 999)
        parts = sorted({part for _, part, _ in wishes})
        rows = self._rows(f"""SELECT items.id, items.box_id AS box, items.part_id AS part, parts.name, items.color,
                                     items.unsure
                              FROM items JOIN parts ON parts.id = items.part_id
                              WHERE items.removed_at IS NULL AND items.part_id IN ({",".join("?" * len(parts))})
                              ORDER BY items.unsure, items.id""", *parts) if parts else []
        contents = {}
        for r in rows:
            contents.setdefault(r["box"], {}).setdefault(r["part"], []).append(r)

        def pick(box):
            """The bricks to take from a box, each with the wish it is for."""
            picked, used = [], set()
            for key, part, colors in wishes:
                fits = (i for i in contents[box].get(part, ())
                        if i["id"] not in used and (colors is None or i["color"] in colors))
                for i in itertools.islice(fits, need[key]):
                    used.add(i["id"])
                    picked.append((key, i))
            return picked

        def useful(box):
            picked = pick(box)
            return len(picked), sum(not i["unsure"] for _, i in picked), -box

        steps = []
        while any(need.values()):
            best = max(contents, key=useful, default=None)
            picked = pick(best) if best is not None else []
            if not picked:
                break
            del contents[best]
            for key, _ in picked:
                need[key] -= 1
            steps.append({"box": best, "items": [i for _, i in picked]})
        return {"boxes": steps, "missing": {key: count for key, count in need.items() if count}}

    # --- Changing the records ---

    def remove(self, items):
        """Record that bricks were taken out. Returns how many were still in stock."""
        with self._change() as db:
            return sum(db.execute("UPDATE items SET removed_at = ? WHERE id = ? AND removed_at IS NULL",
                                  (_now(), item)).rowcount for item in items)

    def put_back(self, items):
        """Undo `remove`. Returns how many came back."""
        with self._change() as db:
            return sum(db.execute("UPDATE items SET removed_at = NULL WHERE id = ? AND removed_at IS NOT NULL",
                                  (item,)).rowcount for item in items)

    def correct(self, item, part, color=None):
        """
        Set the right part for a brick, or confirm the one it has. The colour stays unless one is given.

        Returns False if there is no such brick.
        """
        with self._change() as db:
            self._add_part(db, part)
            return db.execute("UPDATE items SET part_id = ?, color = IFNULL(?, color), unsure = 0, checked = 1 WHERE id = ?",
                              (part, color, item)).rowcount > 0

    def suggest(self, item, suggestions):
        """Keep what the part finder says about a brick, best first. See part_finder.find."""
        with self._change() as db:
            db.execute("UPDATE items SET suggestions = ? WHERE id = ?", (json.dumps(suggestions), item))

    def reopen(self, item):
        """Undo `correct`: the brick is as it was first recorded, and waits to be checked. Returns whether there is one."""
        with self._change() as db:
            return db.execute("""UPDATE items SET part_id = seen_as, color = seen_color, unsure = 1, checked = 0
                                 WHERE id = ?""", (item,)).rowcount > 0

    def unsure_count(self):
        """How many bricks in stock wait to be checked."""
        return self._rows("SELECT COUNT(*) AS n FROM items WHERE unsure AND removed_at IS NULL")[0]["n"]

    def part_weights(self):
        """
        What the bricks checked by a person say about which parts to expect, as {part: weight}.

        Some parts look the same from above, such as a 2x4 and a 1x4 brick on their sides. Among those, the part that
        turned up more often is the better guess. The weight is a logarithm: a part confirmed 20 times or more counts
        as five times as likely as one never confirmed.
        """
        rows = self._rows("SELECT part_id, COUNT(*) AS count FROM items WHERE checked AND part_id != ? GROUP BY part_id",
                          UNKNOWN)
        return {r["part_id"]: math.log(min(1 + r["count"] / 5, 5)) for r in rows}

    def checked_count(self):
        """How many bricks with a picture were confirmed or corrected by a person. Training learns from them."""
        return self._rows("SELECT COUNT(*) AS n FROM items WHERE checked AND part_id != ? AND image IS NOT NULL",
                          UNKNOWN)[0]["n"]

    def back_up(self, path=None):
        """Copy the records to another file, by default next to the original."""
        path = Path(path or self.path.with_name(self.path.stem + "_backup.db"))
        with self._lock:
            copy = sqlite3.connect(str(path))
            try:
                self._db.backup(copy)
            finally:
                copy.close()
        return path


class Sorter:
    """Puts the engine's results into the inventory while sorting is on."""

    def __init__(self, inventory, min_confidence, finder=None):
        """
        Args:
            finder: part_finder.Finder for the bricks that are not recognised, or None
        """
        self.inventory = inventory
        self.finder = finder
        self.min_confidence = min_confidence
        self.added = 0

    def add(self, prediction, jpeg, evidence=None):
        """
        Record one classified brick.

        Args:
            prediction: None if classifying it failed
            evidence: What the part finder needs to look it up, or None
        """
        part = prediction["class_name"] if prediction else UNKNOWN
        confidence = prediction["confidence"] if prediction else 0.0
        color = prediction.get("color") if prediction else None
        unsure = part == UNKNOWN or confidence < self.min_confidence or bool(
            color and prediction["color_margin"] < MIN_COLOR_MARGIN) or bool(
            prediction and prediction.get("touching", 1) > 1)  # were they really two?
        result = self.inventory.add(part, confidence, unsure, jpeg, color,
                                    prediction.get("alternatives", ()) if prediction else ())
        if self.finder and evidence and (part == UNKNOWN or confidence < self.min_confidence):
            self.finder.add(result["item"], evidence)
        self.added += 1
        return result


def ldraw_name(part):
    """Name of a part from its LDraw file, such as 'Brick 2x4', or None."""
    from training_data import find_part_files

    for _ in range(3):  # follow "~Moved to" notes
        try:
            with open(find_part_files([part])[part], encoding="utf-8", errors="ignore") as f:
                title = " ".join(f.readline().split()[1:]).lstrip("~=_")
        except ValueError:
            return None
        if not title.startswith("Moved to "):
            return tidy(title) or None
        part = title.removeprefix("Moved to ").strip()
    return None


_inventory = None
_inventory_lock = threading.Lock()


def get_inventory():
    """The app's inventory."""
    global _inventory
    with _inventory_lock:
        if _inventory is None:
            from settings_manager import get_settings_manager
            from training_data import base_dir

            _inventory = Inventory(base_dir("output") / "inventory.db",
                                   get_settings_manager().get("box_capacity", BOX_CAPACITY), ldraw_name)
        return _inventory


_finder = None


def get_finder():
    """The app's part finder. What it finds goes into the inventory."""
    global _finder
    inventory = get_inventory()
    with _inventory_lock:
        if _finder is None:
            from part_finder import Finder

            _finder = Finder(inventory.suggest)
        return _finder
