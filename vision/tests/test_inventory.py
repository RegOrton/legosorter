"""The records must match what is physically in the boxes."""
import threading
import time

import cv2
import numpy as np
import pytest
from conftest import CENTRED, blank, with_boxes
from fastapi.testclient import TestClient

NAMES = {"3001": "Brick 2x4", "3020": "Plate 2x4", "3003": "Brick 2x2"}


@pytest.fixture
def module(sandbox):
    return sandbox.load("inventory")


@pytest.fixture
def stock(module, tmp_path):
    inv = module.Inventory(tmp_path / "stock.db", capacity=3, part_name=NAMES.get)
    yield inv
    inv.close()


def fill(stock, *parts, **kwargs):
    """Add bricks, with somebody who changes every full box at once."""
    items = []
    for p in parts:
        added = stock.add(p, **kwargs)
        items.append(added["item"])
        if added["box_full"]:
            stock.change_box()
    return items


def test_boxes_fill_up_and_hand_over(stock):
    """Bricks go on falling into a full box until a person changes it, so that is where they are recorded."""
    results = [stock.add("3001") for _ in range(4)]
    assert [r["box"] for r in results] == [1] * 4 and [r["box_full"] for r in results] == [False, False, True, True]
    assert stock.next_box() == 2 == stock.change_box() and stock.add("3001")["box"] == 2
    assert [(b["id"], b["count"], b["status"]) for b in stock.boxes()] == [(1, 4, "closed"), (2, 1, "filling")]


def test_any_box_can_be_put_under_the_belt(stock):
    assert stock.change_box(7) == 7 == stock.change_box(7)  # a label scanned twice
    fill(stock, "3001", "3001")
    assert stock.next_box() == 1 == stock.change_box(1)
    fill(stock, "3001", "3001", "3001")
    with pytest.raises(ValueError, match="Box 1 is full. Use box 3"):
        stock.change_box(1)
    assert stock.current_box()["id"] == 2
    assert stock.change_box(7) == 7 and stock.add("3001") == {"item": 6, "box": 7, "box_full": True}  # it had room for one


def test_records_survive_a_restart(module, stock):
    fill(stock, "3001", "3020")
    again = module.Inventory(stock.path, capacity=3)
    assert again.add("3001")["box_full"] and again.current_box()["count"] == 3
    again.close()


def test_a_crash_halfway_changes_nothing(stock, monkeypatch):
    fill(stock, "3001", "3001")

    def crash(db, box):
        raise RuntimeError("power cut")

    monkeypatch.setattr(stock, "_count", crash)
    with pytest.raises(RuntimeError):
        stock.add("3020")
    monkeypatch.undo()
    assert stock.boxes()[0]["count"] == 2 and stock.boxes()[0]["status"] == "filling" and not stock.search("3020")
    assert stock.add("3020")["box"] == 1


def test_an_emptied_box_is_used_again(stock):
    items = fill(stock, *["3001"] * 6)
    stock.add("3001")  # box 3
    assert stock.remove(items[:3]) == 3
    assert stock.change_box() == 1
    assert stock.add("3020")["box"] == 1


def test_search(stock):
    fill(stock, "3001", "3020", "3001", "3003", "3001")
    everything = stock.search()
    assert [(p["part"], p["count"]) for p in everything] == [("3001", 3), ("3003", 1), ("3020", 1)]
    assert everything[0]["boxes"] == [{"box": 1, "count": 2}, {"box": 2, "count": 1}]
    for text, found in (("2x4", {"3001", "3020"}), ("2 x 4 plate", {"3020"}), ("BRICK", {"3001", "3003"}), ("300", {"3001", "3003"}),
                        ("%", set()), ("_", set()), ("' OR 1=1 --", set())):
        assert {p["part"] for p in stock.search(text)} == found, text


def test_taking_out_putting_back_and_correcting(stock):
    a, b, c = fill(stock, "3001", "3020", "3003", unsure=True)
    assert stock.remove([a, a, 999]) == 1 and not stock.search("3001")
    assert stock.put_back([a]) == 1 and stock.search("3001")[0]["count"] == 1
    assert stock.correct(b, "3001") and not stock.correct(999, "3001")
    [fixed] = [i for i in stock.items() if i["id"] == b]
    assert (fixed["part"], fixed["seen_as"], fixed["unsure"], fixed["name"]) == ("3001", "3020", 0, "Brick 2x4")
    assert {i["id"] for i in stock.items(unsure=True)} == {a, c}


def test_plan_opens_few_boxes(stock):
    fill(stock, "3001", "3003", "3003", "3020", "3003", "3003", "3001", "3020", "3003")  # boxes 1, 2, 3
    plan = stock.plan({"3001": 1, "3020": 1})
    assert [s["box"] for s in plan["boxes"]] == [3] and plan["missing"] == {}  # box 3 has both
    plan = stock.plan({"3001": 5, "9999": 2, "3003": 0})
    assert [s["box"] for s in plan["boxes"]] == [1, 3] and plan["missing"] == {"3001": 3, "9999": 2}
    assert stock.plan({}) == {"boxes": [], "missing": {}}


def test_plan_prefers_bricks_it_is_sure_about(stock):
    fill(stock, "3001", unsure=True)
    stock.change_box()
    [sure] = fill(stock, "3001")
    assert [i["id"] for s in stock.plan({"3001": 1})["boxes"] for i in s["items"]] == [sure]


def test_search_by_colour(stock):
    for part, color in (("3001", "Red"), ("3001", "Red"), ("3001", "Dark Red"), ("3001", "Reddish Brown"),
                        ("3020", "Red"), ("3020", "Light Bluish Gray"), ("3003", None)):
        stock.add(part, color=color)

    def found(text):
        return {(p["part"], p["color"], p["count"]) for p in stock.search(text)}

    assert found("red 2x4") == {("3001", "Red", 2), ("3001", "Dark Red", 1), ("3020", "Red", 1)}
    assert found("dark red") == {("3001", "Dark Red", 1)} and found("brown brick") == {("3001", "Reddish Brown", 1)}
    assert found("grey") == found("gray plate") == {("3020", "Light Bluish Gray", 1)}
    assert found("3003") == {("3003", None, 1)} and found("blue") == set()
    assert {i["color"] for i in stock.items(part="3001", color="Red")} == {"Red"} and len(stock.items(color="")) == 1


def test_plan_by_colour(stock):
    [red, blue, dark, plain] = [stock.add("3001", color=c)["item"] for c in ("Red", "Blue", "Dark Blue", None)]

    def picked(wanted):
        plan = stock.plan(wanted)
        return {i["id"] for s in plan["boxes"] for i in s["items"]}, plan["missing"]

    assert picked({"3001 red": 1}) == ({red}, {}) and picked({"3001 blue": 2}) == ({blue}, {"3001 blue": 1})
    # "any" must not take the only red one, whichever is asked for first, and no brick counts twice
    assert picked({"3001": 1, "3001 red": 1})[0] >= {red}
    assert picked({"3001": 9, "3001 Red": 2}) == ({red, blue, dark, plain}, {"3001": 6, "3001 Red": 1})
    with pytest.raises(ValueError, match="see-through"):
        stock.plan({"3001 see-through": 1})


def test_correcting_the_colour_keeps_the_first_guess(stock):
    item = stock.add("3001", color="Tan", unsure=True)["item"]
    assert stock.correct(item, "3001") and stock.items()[0]["color"] == "Tan"
    assert stock.correct(item, "3001", "White") and stock.items()[0]["color"] == "White"
    assert stock._rows("SELECT seen_color FROM items")[0]["seen_color"] == "Tan"


def test_records_from_before_colours_are_kept(module, tmp_path):
    old = module.sqlite3.connect(tmp_path / "old.db")
    old.executescript(module.SCHEMA.replace(",\n    color TEXT,\n    seen_color TEXT,\n    alternatives TEXT,\n    checked INTEGER NOT NULL DEFAULT 0,\n    suggestions TEXT", ""))
    old.executescript("""INSERT INTO boxes VALUES (1, 30, 'filling'); INSERT INTO parts VALUES ('3001', 'Brick 2x4');
                         INSERT INTO items VALUES (7, 1, '3001', '3001', 0.9, 0, NULL, '', NULL);""")
    assert len(old.execute("SELECT * FROM items").fetchone()) == 9
    old.close()
    for _ in range(2):  # opening it again must work too
        inv = module.Inventory(tmp_path / "old.db")
        assert [(i["id"], i["color"]) for i in inv.items()][-1] == (7, None)
        inv.add("3001", color="Red")
        inv.close()


def test_a_doubtful_colour_is_marked_for_checking(module, stock):
    sorter = module.Sorter(stock, 0.8)
    for color, margin in (("Red", 0.9), ("Tan", 0.05), (None, None)):
        sorter.add({"class_name": "3001", "confidence": 0.95, "color": color, "color_margin": margin}, b"")
    assert [(i["color"], i["unsure"]) for i in reversed(stock.items())] == [("Red", 0), ("Tan", 1), (None, 0)]


def test_several_threads_lose_nothing(stock):
    threads = [threading.Thread(target=lambda: [stock.add("3001") for _ in range(20)]) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [b["count"] for b in stock.boxes()] == [100]


def test_back_up_can_be_opened(module, stock):
    fill(stock, "3001", "3020")
    copy = module.Inventory(stock.back_up())
    assert sum(p["count"] for p in copy.search()) == 2
    copy.close()


def test_lookups_are_fast_with_many_bricks(module, tmp_path):
    """PRD: find the box in under 100 ms."""
    inv = module.Inventory(tmp_path / "big.db")
    inv.add("3001")
    with inv._change() as db:
        db.executemany("INSERT INTO parts VALUES (?, NULL)", [(f"p{i}",) for i in range(500)])
        db.executemany("INSERT INTO boxes VALUES (?, 30, 'closed')", [(i,) for i in range(2, 1002)])
        db.executemany("""INSERT INTO items (box_id, part_id, seen_as, confidence, unsure, image, added_at)
                          VALUES (?, ?, '', 1, 0, ?, '')""",
                       [(2 + i // 30, f"p{i * 7 % 500}", b"x" * 3000) for i in range(30000)])
    start = time.perf_counter()
    plan = inv.plan({"p1": 5, "p2": 5, "p3": 5})
    elapsed = time.perf_counter() - start
    assert sum(len(s["items"]) for s in plan["boxes"]) == 15 and elapsed < 0.1
    inv.close()


@pytest.fixture
def engine(ctx, sandbox):
    """An engine that names bricks by their brightness."""
    e = sandbox.load("inference").InferenceEngine()
    e.reference_db = {"part_ids": ["3001", "3020"], "embeddings": np.eye(128)[:2], "sizes": None}
    e._embed = lambda images: np.array([np.eye(128)[0 if i.max() > 200 else 1] for i in images])
    e.detector.calibrate(blank(), save_to_disk=False)
    e.state.is_calibrated = True
    return e


def pass_by(engine, *levels):
    for level in levels:
        for x in range(-100, 660, 20):
            engine._process_frame(with_boxes((x, 210), color=(level,) * 3))
        for _ in range(12):
            engine._process_frame(blank())


def test_every_brick_that_passes_is_recorded_once_in_order(module, stock, engine):
    pass_by(engine, 255)  # before sorting starts: not recorded
    sorter = module.Sorter(stock, 0.8)
    engine.start_sorting(sorter)
    pass_by(engine, 255, 120, 255, 120)
    assert engine.stop_sorting() is sorter and sorter.added == 4
    pass_by(engine, 255)
    assert [i["part"] for i in reversed(stock.items())] == ["3001", "3020", "3001", "3020"]
    assert stock.current_box()["count"] == 4 and stock.next_box() == 2
    image = cv2.imdecode(np.frombuffer(stock.image(stock.items()[0]["id"]), np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (224, 224, 3)  # as large as training wants them


def test_unsure_and_failed_bricks_are_recorded_for_checking(module, stock, engine):
    """They fall into the box like any other, so leaving them out would make the count wrong."""
    engine.start_sorting(module.Sorter(stock, 1.1))
    pass_by(engine, 255)
    engine._embed = lambda images: 1 / 0
    pass_by(engine, 255)
    engine.stop_sorting()
    assert [(i["part"], i["unsure"]) for i in reversed(stock.items())] == [("3001", 1), ("Unknown", 1)]


def test_bricks_in_view_when_sorting_stops_are_recorded(module, stock, engine):
    engine.start_sorting(module.Sorter(stock, 0.8))
    for x in range(100, 240, 20):
        engine._process_frame(with_boxes((x, 210)))
    engine.stop_sorting()
    assert len(stock.items()) == 1
    engine._process_frame(with_boxes((260, 210)))
    assert len(stock.items()) == 1


def test_part_names_come_from_ldraw(ctx, sandbox, module):
    parts = ctx.library / "parts"
    (parts / "3001.dat").write_text("0 Brick  2 x  4\n")
    (parts / "old.dat").write_text("0 ~Moved to 3001\n")
    assert module.ldraw_name("3001") == module.ldraw_name("old") == "Brick 2x4" and module.ldraw_name("none") is None


def test_the_api(ctx, sandbox):
    api = sandbox.load("main_api")
    client = TestClient(api.app, raise_server_exceptions=False)
    engine = sandbox.load("inference").get_inference_engine()
    frame = {"now": blank()}
    api.camera = type("Camera", (), {"get_frame": lambda self: (True, frame["now"]), "camera_type": "usb", "last_frame": None})()
    assert "Train" in client.post("/sorting/start").json()["detail"]
    engine.reference_db = {"part_ids": ["3001"], "embeddings": np.eye(128)[:1], "sizes": None}
    engine._embed = lambda images: np.eye(128)[[0] * len(images)]
    assert "background" in client.post("/sorting/start").json()["detail"]
    engine.detector.calibrate(blank(), save_to_disk=False)
    engine.state.is_calibrated = True
    try:
        assert client.post("/sorting/start").json()["active"]
        assert client.post(f"/capture/start?part={ctx.parts[0]}").status_code == 400
        frame["now"] = with_boxes(CENTRED)
        deadline = time.time() + 20
        while client.get("/sorting/status").json()["added"] < 1 and time.time() < deadline:
            time.sleep(0.05)
        assert client.post("/sorting/stop").json()["message"] == "Sorted 1 bricks"
        assert client.post("/sorting/stop").status_code == 400
    finally:
        engine.stop()
    status = client.get("/sorting/status").json()
    assert (status["current_box"]["id"], status["box_full"], status["next_box"]) == (1, False, 2)
    [part] = client.get("/inventory?q=3001").json()["parts"]
    assert part["count"] == 1 and client.get("/inventory/boxes").json()["boxes"][0]["count"] == 1
    [item] = client.get("/inventory/items").json()["items"]
    assert client.get(f"/inventory/items/{item['id']}/image").content[:2] == b"\xff\xd8"
    assert client.get("/inventory/items/99/image").status_code == 404
    assert client.post(f"/inventory/items/{item['id']}/correct", json={"part": "../x"}).status_code == 400
    assert client.post(f"/inventory/items/{item['id']}/correct", json={"part": "3020"}).status_code == 200
    plan = client.post("/inventory/plan", json={"parts": {"3020": 2}}).json()
    assert plan["boxes"][0]["items"][0]["id"] == item["id"] and plan["missing"] == {"3020": 1}
    assert client.post("/inventory/remove", json={"items": [item["id"]]}).json() == {"removed": 1}
    assert client.get("/inventory").json()["parts"] == []
    assert client.post("/inventory/put_back", json={"items": [item["id"]]}).json() == {"returned": 1}
    assert (sandbox.output / "inventory_backup.db").exists()


def test_the_runner_up_is_kept_and_corrections_are_learned_from(module, stock, ctx, sandbox):
    sorter = module.Sorter(stock, 0.8)
    sorter.add({"class_name": "3010", "confidence": 0.6, "alternatives": ["3001", "3009"]}, b"jpeg")
    [item] = stock.items()
    assert item["alternatives"] == ["3001", "3009"] and item["unsure"] and stock.part_weights() == {}
    for _ in range(9):
        stock.correct(stock.add("3010")["item"], "3001")
    stock.correct(stock.add("3020")["item"], "3020")
    stock.correct(stock.add("Unknown")["item"], "Unknown")
    weights = stock.part_weights()
    assert set(weights) == {"3001", "3020"} and 0 < weights["3020"] < weights["3001"] < np.log(5)
    for _ in range(50):
        stock.correct(stock.add("3001")["item"], "3001")
    assert stock.part_weights()["3001"] == pytest.approx(np.log(5))
    assert stock.checked_count() == 0  # none of them has a picture to learn from
    stock.correct(item["id"], "3001")
    assert stock.checked_count() == 1


def test_a_correction_reaches_the_engine_at_once(sandbox):
    client = TestClient(sandbox.load("main_api").app, raise_server_exceptions=False)
    item = sandbox.load("inventory").get_inventory().add("3010", alternatives=["3001"])["item"]
    assert client.get("/inventory/items").json()["items"][0]["alternatives"] == ["3001"]
    assert client.post(f"/inventory/items/{item}/correct", json={"part": "3001"}).status_code == 200
    assert set(sandbox.load("inference").get_inference_engine().part_weights) == {"3001"}


def test_changing_the_box_by_its_barcode(sandbox):
    api, labels = sandbox.load("main_api"), sandbox.load("box_labels")
    client = TestClient(api.app)
    scan = lambda code: client.post("/inventory/boxes/scan", json={"code": code})
    stock = sandbox.load("inventory").get_inventory()
    stock.capacity = 1
    assert scan(labels.code_of(12)).json() == {"box": 12, "message": "Bricks now go into box 12"}
    stock.add("3001")
    status = client.get("/sorting/status").json()
    assert status["box_full"] and status["next_box"] == 1
    assert scan(labels.code_of(12)).json()["detail"] == "Box 12 is full. Use box 1"  # the old box is still there
    assert "label" in scan("5702016").json()["detail"] and stock.current_box()["id"] == 12
    assert client.post("/inventory/boxes/change", json={"box": 1}).json()["box"] == 1
    assert not client.get("/sorting/status").json()["box_full"]
    page = client.get("/inventory/boxes/labels?first=9&count=2").text
    assert "Box 9<" in page and labels.code_of(10) in page and "Box 11<" not in page
    assert client.get("/inventory/boxes/labels?count=0").status_code == 422
