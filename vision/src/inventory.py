"""
What is in which box.

Bricks of any kind go into the box being filled. When it holds its limit, the next brick
goes into another box. This records every brick, so that parts can be found again.

A brick is never deleted from the records. Taking it out sets `removed_at`, and correcting
its part keeps what it was first recorded as in `seen_as`.
"""

import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

BOX_CAPACITY = 30
UNKNOWN = "Unknown"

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
    removed_at TEXT
);
CREATE INDEX IF NOT EXISTS items_present_by_part ON items (part_id) WHERE removed_at IS NULL;
CREATE INDEX IF NOT EXISTS items_present_by_box ON items (box_id) WHERE removed_at IS NULL;
"""


def tidy(text):
    """'Brick  2 x  4' and 'brick 2 x 4' both contain '2x4' after this."""
    return re.sub(r"(?<=\d) *[xX×] *(?=\d)", "x", " ".join(text.split()))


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

    def _box_to_fill(self, db):
        """The box being filled, or else an empty one, or else a new one."""
        row = db.execute("SELECT id FROM boxes WHERE status = 'filling'").fetchone()
        if row:
            return row["id"]
        row = db.execute("""SELECT id FROM boxes WHERE NOT EXISTS
                            (SELECT 1 FROM items WHERE box_id = boxes.id AND removed_at IS NULL)
                            ORDER BY id LIMIT 1""").fetchone()
        if row:
            db.execute("UPDATE boxes SET status = 'filling' WHERE id = ?", (row["id"],))
            return row["id"]
        return db.execute("INSERT INTO boxes (capacity, status) VALUES (?, 'filling')", (self.capacity,)).lastrowid

    def _count(self, db, box):
        return db.execute("SELECT COUNT(*) FROM items WHERE box_id = ? AND removed_at IS NULL", (box,)).fetchone()[0]

    def add(self, part, confidence=1.0, unsure=False, image=None):
        """
        Record a brick in the box being filled.

        Returns:
            {'item', 'box', 'box_full', 'next_box'}. When the brick filled its box, `next_box` is
            the box for the bricks that follow
        """
        with self._change() as db:
            self._add_part(db, part)
            box = self._box_to_fill(db)
            item = db.execute("""INSERT INTO items (box_id, part_id, seen_as, confidence, unsure, image, added_at)
                                 VALUES (?, ?, ?, ?, ?, ?, ?)""",
                              (box, part, part, confidence, bool(unsure), image, _now())).lastrowid
            capacity = db.execute("SELECT capacity FROM boxes WHERE id = ?", (box,)).fetchone()[0]
            full = self._count(db, box) >= capacity
            next_box = box
            if full:
                db.execute("UPDATE boxes SET status = 'closed' WHERE id = ?", (box,))
                next_box = self._box_to_fill(db)
        return {"item": item, "box": box, "box_full": full, "next_box": next_box}

    def close_box(self):
        """Stop filling the current box early. Returns the number of the next one."""
        with self._change() as db:
            box = self._box_to_fill(db)
            if self._count(db, box) == 0:
                return box  # still empty: keep using it
            db.execute("UPDATE boxes SET status = 'closed' WHERE id = ?", (box,))
            return self._box_to_fill(db)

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
        Parts in stock whose number or name contains every word of `text`.

        Returns:
            List of {'part', 'name', 'count', 'unsure', 'boxes': [{'box', 'count'}]}, most common first
        """
        words = [w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") for w in tidy(text).lower().split()]
        where = "".join(" AND (LOWER(parts.id) LIKE ? ESCAPE '\\' OR LOWER(IFNULL(parts.name, '')) LIKE ? ESCAPE '\\')"
                        for _ in words)
        rows = self._rows(f"""SELECT parts.id AS part, parts.name, items.box_id AS box, COUNT(*) AS count,
                                     SUM(items.unsure) AS unsure
                              FROM items JOIN parts ON parts.id = items.part_id
                              WHERE items.removed_at IS NULL {where}
                              GROUP BY parts.id, items.box_id ORDER BY items.box_id""",
                          *[f"%{w}%" for w in words for _ in range(2)])
        found = {}
        for r in rows:
            entry = found.setdefault(r["part"], {"part": r["part"], "name": r["name"], "count": 0, "unsure": 0, "boxes": []})
            entry["count"] += r["count"]
            entry["unsure"] += r["unsure"]
            entry["boxes"].append({"box": r["box"], "count": r["count"]})
        return sorted(found.values(), key=lambda e: (-e["count"], e["part"]))

    def items(self, box=None, part=None, unsure=False, limit=200):
        """Bricks in stock, newest first, without their pictures."""
        where, args = "", []
        for column, value in (("items.box_id", box), ("items.part_id", part)):
            if value is not None:
                where += f" AND {column} = ?"
                args.append(value)
        if unsure:
            where += " AND items.unsure"
        return self._rows(f"""SELECT items.id, items.box_id AS box, items.part_id AS part, parts.name, items.seen_as,
                                     items.confidence, items.unsure, items.added_at, items.image IS NOT NULL AS has_image
                              FROM items JOIN parts ON parts.id = items.part_id
                              WHERE items.removed_at IS NULL {where} ORDER BY items.id DESC LIMIT ?""", *args, limit)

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
            wanted: {part number: how many}

        Returns:
            {'boxes': [{'box', 'items': [...]}], 'missing': {part: how many}}
        """
        need = {part: count for part, count in wanted.items() if count > 0}
        marks = ",".join("?" * len(need))
        rows = self._rows(f"""SELECT items.id, items.box_id AS box, items.part_id AS part, parts.name, items.unsure
                              FROM items JOIN parts ON parts.id = items.part_id
                              WHERE items.removed_at IS NULL AND items.part_id IN ({marks})
                              ORDER BY items.unsure, items.id""", *need) if need else []
        contents = {}
        for r in rows:
            contents.setdefault(r["box"], {}).setdefault(r["part"], []).append(r)
        steps = []
        while any(need.values()):
            def useful(box):
                picked = [i for part, items in contents[box].items() for i in items[:need[part]]]
                return len(picked), sum(not i["unsure"] for i in picked), -box
            best = max(contents, key=useful, default=None)
            if best is None or useful(best)[0] == 0:
                break
            picked = [i for part, items in contents.pop(best).items() for i in items[:need[part]]]
            for i in picked:
                need[i["part"]] -= 1
            steps.append({"box": best, "items": picked})
        return {"boxes": steps, "missing": {part: count for part, count in need.items() if count}}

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

    def correct(self, item, part):
        """Set the right part for a brick, or confirm the one it has. Returns False if there is no such brick."""
        with self._change() as db:
            self._add_part(db, part)
            return db.execute("UPDATE items SET part_id = ?, unsure = 0 WHERE id = ?", (part, item)).rowcount > 0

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

    def __init__(self, inventory, min_confidence):
        self.inventory = inventory
        self.min_confidence = min_confidence
        self.added = 0
        self.box_changes = []  # [{'full', 'next'}]

    def add(self, prediction, jpeg):
        """Record one classified brick. `prediction` is None if classifying it failed."""
        part = prediction["class_name"] if prediction else UNKNOWN
        confidence = prediction["confidence"] if prediction else 0.0
        result = self.inventory.add(part, confidence, part == UNKNOWN or confidence < self.min_confidence, jpeg)
        self.added += 1
        if result["box_full"]:
            self.box_changes.append({"full": result["box"], "next": result["next_box"]})
            logger.info(f"Box {result['box']} is full. The next bricks go into box {result['next_box']}")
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
