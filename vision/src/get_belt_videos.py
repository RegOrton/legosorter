"""Get pictures of real bricks on a real conveyor belt, to train with.

They come from the series "Video of LEGO bricks on conveyor belt" by T. Boinski, Gdansk University of
Technology, https://mostwiedzy.pl/en/open-research-data/video-of-lego-bricks-on-conveyor-belt-narrow-brics,804033741841736-0
Licence CC BY-NC-SA 4.0: not for commercial use, and credit the author if you publish anything made with them.

    python3 src/get_belt_videos.py            # downloads up to 2.2 GB, once, then takes some 15 minutes
    python3 src/get_belt_videos.py --keep     # keep the downloaded videos

Writes data/belt_videos/train/<part>/*.jpg, which training uses by itself. The bricks are found and
cropped with the same code as in the live engine.
"""
import argparse
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from get_real_photos import download
from training_data import base_dir

PAGE = "https://mostwiedzy.pl/en/open-research-data/video-of-lego-bricks-on-conveyor-belt-{}/download"
PAGES = {
    "Bricks_narrow": "narrow-brics,804033741841736-0",
    "Bricks_special": "special-brics,804033746846822-0",
    "Bricks_wide": "wide-brics,804033744844325-0",
    "Plates_narrow": "narrow-plates,30309180333507-0",
    "Plates_narrow_special": "narrow-special-plates,30309210535810-0",
    "Slopes_arcs_and_rainbows": "slopes-arcs-and-rainbows,303092256356100-0",
    "Tiles_and_panels": "tiles-and-panels,11131028461146771-0",
    "Tiles_with_studs": "tiles-with-studs,11131026521152521-0",
}
# Which part each video shows (checked by eye; the authors do not say), and the seconds at which something is
# recorded that is no single whole brick: pieces of a white brick on the white belt, two bricks as one, or a flap of
# the belt. (20, 30) leaves out everything between these
VIDEOS = {
    "Bricks_narrow-03": ("3622", []),
    "Bricks_narrow-04": ("3005", [1.6, 2.1]),
    "Bricks_narrow-05": ("3004", [0.9]),
    "Bricks_narrow-11": ("3010", [1.9, 4.4, 21.7]),
    "Bricks_narrow-13": ("3008", []),
    "Bricks_narrow-14": ("3009", [12.8, 16.7, 17.2, 32.3]),
    "Bricks_special-03": ("2458", []),
    "Bricks_special-05": ("6232", []),
    "Bricks_special-06": ("6249", []),
    "Bricks_special-10": ("30000", []),
    "Bricks_special-16": ("2653", []),
    "Bricks_special-17": ("30136", [11.6]),
    "Bricks_special-18": ("2877", [7.4]),
    "Bricks_special-19": ("98283", []),
    "Bricks_special-20": ("30236", []),
    "Bricks_special-21": ("95820", []),
    "Bricks_special-22": ("60476", []),
    "Bricks_special-23": ("60475b", []),
    "Bricks_special-25": ("2921", [2.6, 3.5]),
    "Bricks_special-29": ("2357", []),
    "Bricks_wide-01": ("3003", [11.9]),
    "Bricks_wide-03": ("3002", [6.4, 10.7]),
    "Bricks_wide-04": ("3001", [16.2, 45.3]),
    "Bricks_wide-05": ("2456", []),
    "Bricks_wide-06": ("3007", []),
    "Plates_narrow-01": ("3024", []),
    "Plates_narrow-02": ("3023", [13.8]),
    "Plates_narrow-03": ("3666", []),
    "Plates_narrow-04": ("3710", [7.3, 7.8, 10.5, 11.0, 17.4, 17.8]),
    "Plates_narrow-05": ("3460", [5.7]),
    "Plates_narrow-06": ("3623", []),
    "Plates_narrow_special-02": ("63868", []),
    "Plates_narrow_special-03": ("14704", []),
    "Plates_narrow_special-04": ("44302a", []),
    "Plates_narrow_special-05": ("44301a", []),
    "Plates_narrow_special-06": ("14418", []),
    "Plates_narrow_special-10": ("60470b", [1.8, 2.7, 8.7]),
    "Plates_narrow_special-13": ("11476", []),
    "Plates_narrow_special-15": ("92280", [1.3, 7.8, 11.0]),
    "Plates_narrow_special-16": ("2420", []),
    "Slopes_arcs_and_rainbows-01": ("3040b", [4.3, 8.9]),
    "Slopes_arcs_and_rainbows-02": ("3039", []),
    "Tiles_and_panels-02": ("11477", [1.7, 5.6, 13.3, 17.2, 22.1, 26.9, (28.8, 999)]),
    "Tiles_and_panels-03": ("85984", [1.9, 9.7, 14.6, 19.5]),
    "Tiles_and_panels-05": ("15068", [0.9, 7.4, 13.1, 15.5, 16.2, 19.2, 21.1, 23.9, 26.6, 29.4, 32.7, 36.8]),
    "Tiles_and_panels-07": ("87079", [0.5, 2.3, 3.3, 5.6, 8.5, 12.4, 13.4]),
    "Tiles_and_panels-11": ("2431", [3.9, 8.8, 13.6, 17.5, 20.4, 25.3, 29.1]),
    "Tiles_and_panels-12": ("63864", [4.5, 5.2, 10.1]),
    "Tiles_and_panels-14": ("3069b", [2.4, 7.3, 19.0, 23.9, 27.7, 29.3, 32.6, 37.5]),
    "Tiles_and_panels-15": ("3069b", [3.7, 7.1, 10.1, 10.4, 11.6]),
    "Tiles_with_studs-02": ("87580", [0.4, 5.3]),
    "Tiles_with_studs-06": ("15573", [2.7, 7.5]),
}
SKIP_WITHIN = 0.3  # seconds
SIZE = (1280, 720)
BELT = (0.015, 0.055, 0.985, 0.93)  # the part of these pictures that shows the belt
PICTURES = 5  # per brick


def left_out(moment, skip):
    """Whether something at this second is on the list."""
    spans = (s if isinstance(s, tuple) else (s - SKIP_WITHIN, s + SKIP_WITHIN) for s in skip)
    return any(start <= moment <= end for start, end in spans)


def brick_pictures(video, skip=()):
    """
    Play a video and crop every single brick, from where it comes in to where it would be classified.

    Returns:
        List with up to PICTURES pictures for each brick
    """
    from background_diff_detector import BackgroundDiffDetector
    from brick_tracker import BrickTracker
    from camera import Camera

    def shrink(frame):
        return cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)

    belt = Camera(camera_type="video_file", video_file=str(video)).empty_belt()
    if belt is None:
        raise ValueError(f"Cannot read {Path(video).name}")
    detector, tracker = BackgroundDiffDetector(belt_region=BELT), BrickTracker()
    detector.calibrate(shrink(belt), save_to_disk=False)
    source = cv2.VideoCapture(str(video))
    per_second = source.get(cv2.CAP_PROP_FPS) or 30
    crops, bricks, number = {}, [], 0
    while source.grab():
        number += 1
        if number % 2:
            continue
        frame = shrink(source.retrieve()[1])
        ready = tracker.update(detector.detect(frame)[0], frame, detector.belt_box(*SIZE))
        for track in tracker.tracks + ready:
            view = track.best.last_view
            seen = crops.setdefault(track.id, [])
            if view and (not seen or seen[-1] is not view[1]):
                seen.append(view[1])
        for track in ready:
            seen = crops.pop(track.id)
            if track.best.brick_count() == 1 and not track.barely_seen and \
                    not left_out(number / per_second, skip):
                bricks.append([seen[i] for i in np.unique(np.linspace(0, len(seen) - 1, PICTURES).astype(int))])
    source.release()
    return bricks


def save_video(video, name, out):
    """Save the pictures of one video. Returns (part, number of bricks)."""
    cv2.setNumThreads(1)
    part, skip = VIDEOS[name]
    folder = Path(out) / "train" / part
    folder.mkdir(parents=True, exist_ok=True)
    bricks = brick_pictures(video, skip)
    for i, pictures in enumerate(bricks):
        for j, picture in enumerate(pictures):
            cv2.imwrite(str(folder / f"{name}_{i:03d}_{j}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return part, len(bricks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=base_dir("data") / "belt_videos")
    p.add_argument("--parts", help="comma-separated part ids (default: the parts in your settings)")
    p.add_argument("--keep", action="store_true", help="keep the downloaded videos")
    a = p.parse_args()
    if a.parts:
        parts = a.parts.split(",")
    else:
        from settings_manager import get_settings_manager
        parts = get_settings_manager().get("parts")
    wanted = {name for name, (part, _) in VIDEOS.items() if part in parts}
    a.out.mkdir(parents=True, exist_ok=True)
    for series in sorted({name.rsplit("-", 1)[0] for name in wanted}):
        archive = a.out / f"{series}.zip"
        if not archive.exists():
            print(series, flush=True)
            download(archive, PAGE.format(PAGES[series]))
        with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=a.out) as folder:
            jobs = []
            for member in z.namelist():
                name = PurePosixPath(member).stem
                if name in wanted and name.startswith(series):
                    video = Path(folder) / f"{name}.mp4"  # never the path that the archive gives
                    video.write_bytes(z.read(member))
                    jobs.append((video, name))
            with ProcessPoolExecutor(min(4, len(jobs) or 1)) as pool:
                for part, count in pool.map(save_video, *zip(*jobs), [a.out] * len(jobs)) if jobs else ():
                    print(f"{part}: {count} bricks", flush=True)
        if not a.keep:
            archive.unlink()


if __name__ == "__main__":
    main()
