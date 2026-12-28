"""HTTP endpoints for sorting into boxes and finding parts again."""

from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from brick_color import NAMES, colors_called
from inventory import Sorter, get_finder, get_inventory
from training_data import PART_ID

router = APIRouter()
get_camera = open_side_camera = None  # set by main_api, which owns the cameras


class Items(BaseModel):
    items: List[int]


class Correction(BaseModel):
    part: str
    color: Optional[str] = Field(None, description="LEGO colour name. Leave out to keep the one recorded")


class Wanted(BaseModel):
    parts: Dict[str, int] = Field(description="Part number, with a colour if it matters, to how many: {'3001': 2, '3001 red': 1}")


def _engine():
    from inference import get_inference_engine

    return get_inference_engine()


@router.post("/sorting/start")
def start_sorting():
    """Record every brick that passes in the box being filled. A video file is played once."""
    from settings_manager import get_settings_manager

    engine = _engine()
    if engine.capture:
        raise HTTPException(status_code=400, detail="Stop the photo capture first")
    if engine.reference_db is None:
        raise HTTPException(status_code=400, detail="Train a model first")
    if not engine.state.is_calibrated:
        raise HTTPException(status_code=400, detail="Calibrate the background first, with an empty belt")
    if not engine.state.is_running:
        camera = get_camera()
        if camera is None:
            raise HTTPException(status_code=400, detail="Camera not available")
        open_side_camera()
        engine.start(camera)
    if engine.sorter is None:
        engine.part_weights = get_inventory().part_weights()
        engine.start_sorting(Sorter(get_inventory(), get_settings_manager().get("min_confidence", 0.8),
                                    get_finder()))
    return sorting_status()


@router.post("/sorting/stop")
def stop_sorting():
    """Stop recording. The bricks still in view are recorded first."""
    sorter = _engine().stop_sorting()
    if sorter is None:
        raise HTTPException(status_code=400, detail="Sorting is not running")
    return {"message": f"Sorted {sorter.added} bricks", **sorting_status()}


@router.get("/sorting/status")
def sorting_status():
    sorter = _engine().sorter
    inventory = get_inventory()
    return {
        "active": sorter is not None,
        "added": sorter.added if sorter else 0,
        "box_changes": sorter.box_changes[-3:] if sorter else [],
        "current_box": inventory.current_box(),
        "checked": inventory.checked_count(),
        "recent": inventory.items(limit=8),
        "finder": {"waiting": get_finder().waiting, "asked": get_finder().asked, "message": get_finder().message},
        "error": _engine().state.error
    }


@router.get("/inventory")
def search(q: str = ""):
    """Bricks in stock that match every word of q by number, name or colour ('red 2x4'), with their boxes."""
    return {"parts": get_inventory().search(q)}


@router.get("/inventory/boxes")
def boxes():
    return {"boxes": get_inventory().boxes()}


@router.post("/inventory/boxes/close")
def close_box():
    """Stop filling the current box, although it is not full, and start another."""
    return {"next_box": get_inventory().close_box()}


@router.get("/inventory/items")
def items(box: int = None, part: str = None, unsure: bool = False, limit: int = 200, color: str = None):
    """Single bricks. An empty `color` gives those without a recorded colour."""
    return {"items": get_inventory().items(box, part, unsure, min(max(limit, 1), 1000), color)}


@router.get("/inventory/colors")
def colors():
    """Names of the colours that are recognised."""
    return {"colors": NAMES}


@router.get("/inventory/items/{item}/image")
def item_image(item: int):
    image = get_inventory().image(item)
    if image is None:
        raise HTTPException(status_code=404, detail="No picture of this brick")
    return Response(image, media_type="image/jpeg")


@router.post("/inventory/plan")
def plan(wanted: Wanted):
    """Which boxes to open for a list of parts, as few as possible."""
    try:
        return get_inventory().plan(wanted.parts)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/inventory/remove")
def remove(taken: Items):
    """Record that bricks were taken out of their boxes."""
    return {"removed": get_inventory().remove(taken.items)}


@router.post("/inventory/put_back")
def put_back(returned: Items):
    """Undo taking bricks out."""
    return {"returned": get_inventory().put_back(returned.items)}


@router.post("/inventory/items/{item}/correct")
def correct(item: int, correction: Correction):
    """Set the right part number and colour for a brick, or confirm what it has."""
    if not PART_ID.match(correction.part):
        raise HTTPException(status_code=400, detail="That is not a part number")
    color = None
    if correction.color:
        options = colors_called(correction.color)
        if len(options) != 1:
            raise HTTPException(status_code=400, detail=f"Which colour: {', '.join(options)}?" if options
                                else f"'{correction.color}' is not a colour that is recognised")
        color = options[0]
    if not get_inventory().correct(item, correction.part, color):
        raise HTTPException(status_code=404, detail="No such brick")
    _engine().part_weights = get_inventory().part_weights()  # the next bricks profit from it
    return {"message": f"Recorded as {correction.part}{' ' + color if color else ''}"}


@router.post("/inventory/items/{item}/reopen")
def reopen(item: int):
    """Undo a correction: the brick waits to be checked again."""
    if not get_inventory().reopen(item):
        raise HTTPException(status_code=404, detail="No such brick")
    _engine().part_weights = get_inventory().part_weights()
    return {"message": "The brick waits to be checked again"}
