# Validating the vision models

Two tools, both run from `vision/`. Neither touches your live model, settings or calibration: they run a private copy of `src/`.

```bash
pip install -r requirements-test.txt
python -m pytest                    # is the code correct?       (-m "not slow" for a quick run)
python -m validation all            # is the model good enough?  (exit 0 pass, 1 fail, 2 could not run)
```

## Commands

| Command | What it does |
|---|---|
| `validation all` | Trains with the app's own code, then checks the model and the live engine (about 10 minutes on 4 CPU cores) |
| `validation training` | Checks the model alone. Add `--checkpoint` to test an existing one |
| `validation inference --checkpoint M` | Checks the engine with model `M`. Add `--reference-db` to use its database |

To test your live model on real parts:

```bash
python -m validation all --checkpoint output/models/lego_embedder_final.pth \
    --reference-db output/reference_db.npz --ldraw-dir data/ldraw --photos data/validation_photos
```

In Docker, use `docker-compose.test.yml` (commands are at the top of that file).

Results go to `output/validation/<time>/report.html` and `report.json`. A newly trained model is saved beside them in `model/`, so you can rerun `inference` on it. Pass marks are in `gates.json`, each marked as coming from the PRD or chosen by us.

## What is checked

**Training model:** on held-out images, does it name the right part, how weak is its weakest part, and is it better than an untrained network?

**Inference engine:** simulated bricks ride past the real detector, tracker and classifier, once on a belt that stops for each brick and once on a belt that never stops. Is each one classified, counted once, named correctly and handled in time? Are parts it never learned rejected?

The report also shows, without a pass mark:
- accuracy from one perfect crop, which shows whether the model or the engine is at fault
- one view against two (below)
- accuracy by looks alone, and with brick size
- brick colours the detector cannot see on each belt colour

## Two views

Each brick is photographed at two belt positions by the same camera. The camera sees it from a different side each time. The part scores from both are averaged. `same_pose_twice` averages two pictures from one position, so you can tell a gain from the new angle apart from a gain from simply having two pictures.

The live engine does this for every brick it can see fully at two places at least 35% of the frame apart. Otherwise it uses one view.

## Real photos

Simulated results cannot tell you how the model does on your camera. Collect full, uncropped frames like this:

```
validation_photos/
  background.jpg        the empty belt
  3001/001.jpg          one brick, stopped in the centre
  3001/002_a.jpg        the same brick at two
  3001/002_b.jpg        belt positions
  3010/001.jpg          a part the model was not trained on: must be rejected
```

With the API running, `curl -o 001.jpg localhost:8000/video/frame` saves a frame. Do not train on these photos.

### Public photos

You can start before taking your own. Tomasz Boiński's [Images of LEGO bricks](https://mostwiedzy.pl/en/open-research-data/images-of-lego-bricks,621102628628263-0) (Gdańsk University of Technology, CC BY) has 77,638 photos of single bricks, sorted by part number.

```bash
python src/get_real_photos.py       # downloads 1.6 GB into data/, keeps the parts in your settings
python -m validation training --ldraw-dir data/ldraw --parts 3001,3003,3004 \
    --train-photos data/real_photos/train --crops data/real_photos/test
```

`--crops` scores a model on photos already cropped to one brick. It cannot test the detector or the tracker; that still needs full frames from your camera.

## Known defects in the tests

Tests marked `@known_defect` describe bugs that exist today. They show as `xfailed` and do not fail the run. Once you fix one, its test reports `XPASS(strict)` and fails: delete the marker and it becomes a normal regression test.

## Limits

- Without `--ldraw-dir`, eight simplified built-in parts are used. They are simpler than real ones.
- Bricks in the simulated engine check always sit studs up, with no shadows or motion blur. Real bricks land any way up.
- Latency is measured on the machine running the check, not on the Raspberry Pi.
