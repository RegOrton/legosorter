# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Lego Sorter** using "Chaotic Storage" methodology - an automated storage and retrieval system (ASRS) inspired by Amazon's robotic warehouses. Unlike traditional sorters that separate bricks by type, this system stores any mix of bricks in boxes (30 bricks/box) and relies on computer vision identification + database tracking for retrieval.

**Core Concept**: The system doesn't care what's in a container, only where it is. A webcam identifies each brick, the system drops it into the current "Fill Box", and the database records `{BrickID, BoxID}`. For retrieval, the user requests a part, and the system queries the DB for the nearest box containing it.

## Architecture

The system has 4 main components:

1. **The Brain (Core Logic & Database)**: Python (FastAPI) + SQLite - tracks inventory, manages box states, provides API
2. **The Face (User Interface)**: Next.js (React) - visualization and user input
3. **The Eyes (Computer Vision)**: Python (OpenCV + PyTorch) - identifies bricks from webcam stream using metric learning
4. **The Body (Hardware Interface)**: Raspberry Pi + GPIO - controls conveyor, servo, gantry (planned for Phase 4)

**Data Flow**: User ↔ Next.js Frontend ↔ Python Backend API ↔ SQLite DB. Separately: Webcam → Computer Vision → Backend API → Hardware Interface.

## Development Environment

### System Requirements

- **OS**: Development on Windows, Production on Raspberry Pi
- **Docker**: Both vision service and frontend run in Docker containers (recommended)
- **Python**: 3.7+ (for webcam server on Windows host)
- **Node.js**: Optional - only required if running frontend locally (outside Docker)

### Webcam Setup (Windows + Docker)

Docker on Windows cannot directly access webcam. The solution:

1. **Webcam Server** runs on Windows host (port 5000) - streams frames via HTTP
2. **Webcam Client** in Docker container fetches frames from `http://host.docker.internal:5000`

**Start webcam server** (must be running before Docker container):
```bash
python webcam_server.py
```

**Environment variables** (in `vision/docker-compose.yml`):
- `USE_HTTP_WEBCAM=true` - enables HTTP webcam mode
- `WEBCAM_SERVER_URL=http://host.docker.internal:5000` - webcam server URL

## Common Commands

### Frontend (Next.js)

#### Docker Container (Recommended)

```bash
cd frontend

# Start frontend in Docker container
docker-compose up --build

# Run in detached mode
docker-compose up -d

# View logs
docker-compose logs -f

# Stop container
docker-compose down
```

**Frontend dashboard** runs on `http://localhost:3000` when container is running.

#### Local Development (Alternative)

```bash
cd frontend
npm install              # Install dependencies
npm run dev              # Start dev server (http://localhost:3000)
npm run build            # Production build
npm start                # Start production server
npm run lint             # Run ESLint
```

### Vision Service (Docker)

```bash
cd vision

# Start vision API with webcam support
docker-compose up --build

# Run in detached mode
docker-compose up -d

# View logs
docker-compose logs -f

# Execute commands in container
docker-compose exec vision python src/test_webcam.py

# Stop container
docker-compose down
```

**Vision API** runs on `http://localhost:8000` when container is running.

### Working With the Web App

`http://localhost:3000` opens the workflow page. It shows the next step at the top and five stages, each done on the page itself:

1. **Set up**: camera, empty belt, edges of the belt (drag four lines on the picture), seams of the belt, measuring with three bricks. Measuring waits for edges and seams, because a seam would be measured as a brick
2. **Teach**: choose the parts (24 common ones, or 100 with special bricks), download pictures, train
3. **Sort**: start and stop, the latest bricks, barcodes for the boxes. When a box is full, every page says so
4. **Check**: one doubtful brick after another. Press 1 to 9 for the right part, S to skip; every answer can be undone
5. **Find**: a list of parts, and the fewest boxes to open for it

The state comes from `GET /workflow` (`workflow.py`), which only reads. Downloads run in the background: `POST /downloads/photos` or `/downloads/belt_videos`. The other pages remain for details: Live View (the former dashboard), Inventory, Capture Photos, Training Center and Settings.

### Training the Model

Training teaches a MobileNetV3 backbone to sort images into parts, then keeps its 128-number embedding and builds the reference database from it. The live engine switches to the new model by itself.

Which parts are learned is the `parts` setting (workflow page, Settings page, or `POST /settings`). There are two ready-made sets (`training_data.PART_SETS`, `GET /settings/part_sets`): 24 common parts, or 100 that add slopes, curves, wedges, round parts, brackets, hinges and Technic parts. Only pictures of the chosen parts are kept, so choose the parts before downloading. Each needs a file in the LDraw library or `input/dat_files/`.

**Get real photos first (strongly recommended)**. Drawings alone are weaker on a real camera:
```bash
docker-compose exec vision python3 src/get_real_photos.py   # 1.6 GB, once
docker-compose exec vision python3 src/get_belt_videos.py   # up to 2.2 GB, once: 51 parts filmed on a real belt
```
The videos are licensed CC BY-NC-SA: not for commercial use. See Accuracy for what they bring.

**Then capture photos from your own belt** on the Capture Photos page (`http://localhost:3000/capture`), or:
```bash
curl -X POST "http://localhost:8000/capture/start?part=3001"   # run 20 or more 2x4 bricks past the camera
curl -X POST "http://localhost:8000/capture/stop"
```
- Every brick is saved under that part number, cropped as the live engine crops it. One pass in four is kept for testing.
- Training uses the photos by itself, and the new model is scored on the belt photos kept for testing.
- **Checked bricks count as belt photos too**: whatever you confirm or correct on the Inventory page is learned from at the next training, without any capture. In a test on real belt videos, 36 checked bricks of three parts and 10 more epochs raised other bricks of those parts from 24 to 31 of 36 right.
- **Check bricks of all kinds, not just a few**: a part with belt photos wins from look-alikes without them. In that same test, 12 of 20 1x3 bricks were then taken for 2x3, and 9 of 27 1x4 for 2x4. With pictures of 18 parts, the other 6 lost only a point.
- A brick that is run past twice can end up in both sets, which flatters the score. For an honest one, use new bricks with `&test_only=true`.

**Start training via API**:
```bash
curl -X POST "http://localhost:8000/train/start?epochs=30&batch_size=48&dataset=ldview"
```

**Hardcore training** (`&level=hardcore`, or choose it on the Training page):
```bash
curl "http://localhost:8000/train/estimate?level=hardcore"             # measures this machine for some 15 seconds
curl -X POST "http://localhost:8000/train/start?level=hardcore"
```
- The large network, 1500 drawings per part instead of 252, 150 epochs instead of 30, extra practice on the parts that the model mixes up, and the average of the last weights (`train.LEVELS`).
- **About 5 hours on 4 cores of a 2.1 GHz Xeon** without a graphics card: 1 hour for 36,000 drawings (made only once, 3.5 GB in `data/drawings/`), then 97 seconds per epoch, as measured. Standard training takes 40 minutes there, 11 of them for drawings.
- It is saved after every epoch. After an interruption or Stop, the same start call goes on where it was. Changing the parts, epochs or batch size starts anew.
- With an NVIDIA graphics card (not tested): `docker-compose -f docker-compose.yml -f docker-compose.gpu.yml up --build`. The drawings still need the processor.
- With 100 parts it takes some 18 hours there and 15 GB for 150,000 drawings. At full length it was no better on belt videos than a short training, but better on photos: see Accuracy.

**Check training status** (`seconds_left` says how long it still takes):
```bash
curl http://localhost:8000/train/status
```

**Stop training** (what was learned so far is saved):
```bash
curl -X POST "http://localhost:8000/train/stop"
```

**Or use the Frontend Dashboard**: Navigate to `http://localhost:3000/training` for live training images, logs and the new model's score.

### Sorting and Inventory

On the Inventory page (`http://localhost:3000/inventory`), or:
```bash
curl -X POST "http://localhost:8000/sorting/start"          # record every brick that passes
curl -X POST "http://localhost:8000/sorting/stop"
curl "http://localhost:8000/inventory?q=2x4"                # which boxes hold it
curl -X POST "http://localhost:8000/inventory/plan" -H "Content-Type: application/json" -d '{"parts": {"3001": 4, "3020": 1}}'
```

- Records are in `vision/output/inventory.db` (SQLite), with a copy in `inventory_backup.db` made whenever sorting stops.
- Bricks go into the box being filled. At `box_capacity` bricks (setting, 30) it is full. Nothing moves the boxes yet, and nothing stops the belt: a person must put another box there.
- **Full box** (`BoxAlert.tsx`, on every page): four notes, again every 15 seconds, a browser notification and a bar at the bottom, until somebody presses "Box changed" or scans the new box. Until then bricks are recorded in the old box, because that is where they fall. A brick is recorded in view of the camera or as it leaves it, so before it falls: change boxes while none is on its way. Browsers only play sound after a click or key on the page.
- **Barcodes** (`box_labels.py`): Sort > Barcodes for the boxes, or `http://localhost:8000/inventory/boxes/labels?first=1&count=10`, prints labels (EAN-8: a 2, the number of the box in six digits, a check digit). Any USB scanner that types like a keyboard works, with the app's window in front. Tested with imitated typing and OpenCV's reader, not with a real scanner. Any box with room can be scanned, in any order; a full one is refused.
- Without the page: `POST /inventory/boxes/change` with `{"box": 4}`, or `POST /inventory/boxes/scan` with `{"code": "20000042"}`. `/sorting/status` has `box_full` and `next_box`.
- Every brick that is counted is recorded, because it falls into the box either way. Below `min_confidence` (setting, 0.8), or if it could not be classified, it is marked unsure, to be checked by its picture. The Inventory page offers the likeliest alternatives as buttons.
- `plan` opens as few boxes as it can. Box 1 counts as nearest.
- Rows are never deleted: taking a brick out sets `removed_at`, correcting it keeps the first guess in `seen_as`.
- Bricks are recorded with their colour. Search by words (`q=red 2x4`), and put a colour after a part number to plan by it: `{"3001 red": 4, "3020": 1}`. A brick whose colour is doubtful is marked unsure.
- Records from before colours were known are kept, without a colour.

### Testing and Validation

Run from `vision/` after `pip install -r requirements-test.txt`:

```bash
python -m pytest                 # code correctness (-m "not slow" for a quick run)
python -m validation all         # model and engine accuracy against pass marks
```

Bugs that exist today are marked `@known_defect` (strict xfail). When you fix one, delete its marker. See [vision/validation/README.md](vision/validation/README.md).

### Inference

**Start real-time inference**:
```bash
curl -X POST "http://localhost:8000/inference/start"
```

**One-shot classification** (classify current frame):
```bash
curl -X POST "http://localhost:8000/inference/classify_now"
```

**Get inference status**:
```bash
curl http://localhost:8000/inference/status
```

### Nearest-Neighbor Classification System

The vision system uses **embedding-based nearest-neighbor search** for classification instead of a traditional classification head.

#### How It Works

1. **Training**: Model learns to sort images into parts; the layer before the sorting is the embedding
2. **Reference Database**: Pre-computed embeddings for known parts stored in `reference_db.npz`
3. **Classification**: At inference, compute embedding for detected object and find closest match using cosine similarity
4. **Result**: Returns the part (e.g., "3001"), a confidence and up to two alternatives

The **confidence** says how clearly a part leads over all others, not how similar it is. A 2x4 brick on its side looks as much like a 1x4 as like itself, so that is a low confidence at a high similarity. On real belt videos, bricks above 0.8 by similarity were right 54% of the time, above 0.8 by this confidence 71%, above 0.9 79%. It is lowered for bricks that look little like any part the model was taught, and very different ones are "Unknown".

**Corrections teach the sorter which parts to expect**: a part that you confirmed or corrected 20 times counts as five times as likely as one never confirmed (`Inventory.part_weights`). That only decides close calls.

#### Building the Reference Database

Training does this when it finishes. To rebuild it for an existing model, for example after adding photos:

```bash
docker-compose exec vision python3 src/build_reference_db.py
```

`vision/output/reference_db.npz` contains `part_ids`, `embeddings` (one averaged 128-number embedding per part), `sizes` (how large each part can look, in mm), `shape_rows` and `shape_points` (corner points of each part in each way it can lie) and `metadata`.

#### Tracking and Two-View Classification

In AUTO mode the engine follows every brick across the view (`brick_tracker.py`) and classifies each one exactly once. It works on a belt that keeps moving and on one that stops.

- **Two views**: the first and latest fully visible crops are combined once the brick has moved 35% of the frame width. The camera sees a different side at each place. If that never happens, one view is used.
- **Stopped belt**: a centred brick that has been still for 8 frames is classified where it is.
- **Missed detections**: a brick can vanish for up to 8 frames without being counted again.
- **Delays**: with a live camera, positions are predicted from the time between frames, so a stall does not count a brick twice. Six belt videos gave the same count at every 1st, 2nd, 3rd and 5th frame. With repeated stalls of a third of a second, 98 of 120 simulated runs were exact; at half a second, extra counts become common.
- **Seams and flaps of the belt** (`belt_marks.py`): these come round with every turn and would be counted as bricks. Take all bricks off, start the belt, then Settings > Detector > Learn Empty Belt, and stop after one turn. Or `POST /inference/belt/learn` and `/inference/belt/learn/stop`. What passes later at the same height, in the same size and with the same look is not counted. Kept in `output/belt_marks.npz`; `DELETE /inference/belt/learn` forgets it, for example after moving the camera.
- **White bricks on a white belt**: the detector also uses sharp edges that the empty belt does not have, and fills in what they enclose. In 19 real belt videos, this and the belt marks lowered the records that were not one of the 374 single bricks from 80 to 42. About half of those are real bricks, such as pairs that touch. A long white brick on its side can still break up.
- **New bricks come in from the side**: a box that first appears mid-belt, within another or where a group was, is not counted.
- **Touching bricks**: they are followed as one, but classified and recorded separately (`brick_splitter.py`), if most frames show several. It cuts between the notches where two shapes meet, more readily if the two sides differ in colour. Each brick is recorded as unsure, so that the pictures get a look.
  - On pictures of two real bricks pushed together, 36 of 39 were separated in a single frame (39 pairs not used for tuning), but only 10 of 25 pairs of gears and wheels. In 13 whole belt videos (191 passes) no single brick was cut in two, and both real pairs of touching bricks were separated. Two pairs of small black, yellow or grey parts were not.
  - Not separated: bricks lying flush so that they form one plain rectangle, bricks of one colour end to end, about one in five groups of three, bricks on top of each other.
- **Bricks at the edge of the belt**: one that hangs over the edge is never fully visible inside `belt_region`. It is judged by the picture nearest the middle of the view, its colour by all frames, and its size is not used. Set `belt_region` as wide as the belt, because more than a third of the bricks in the real videos hung over it. On those videos 25 of 26 such bricks got the right part number, with a model that had seen some of the same bricks in training.

`auto_state` in `/inference/status` summarises the tracks:

| State | Meaning |
|-------|---------|
| `waiting` | No brick in view |
| `stabilizing` | Following a brick that is not classified yet |
| `classified` | Every brick in view has been classified |

Tell the detector which part of the picture is the belt, so that nothing beside it is mistaken for a brick. Drag the lines under Set up on the start page, or (left, top, right, bottom as fractions):
```bash
curl -X POST "http://localhost:8000/inference/detector/params?belt_region=0,0.06,1,0.93"
```

#### Comparing Outlines

`brick_geometry.py` compares each brick's outline along the belt with the exact LDraw shape of each part. A brick travels without turning, so for each part, way to lie and turn, the outline at every place can be worked out. Off-centre, a brick shows more of its side than a plate, even to a camera that looks straight down. It is off until the camera is calibrated:

1. Calibrate the background, start the belt.
2. Settings > Detector > Calibrate With Three Bricks, or `curl -X POST "http://localhost:8000/inference/camera/calibrate?part=3001"`.
3. Run three bricks of that part past, one at a time, away from the edge. Long ones work best. The result comes after some 15 seconds. If one was seen badly, it asks for another, up to three times.

- The result is the setting `camera_pose`: belt width in mm, elevation, field of view. `calibration_status` shows it under `camera`. If it says something far from where the camera is, the part number was wrong. Repeat when the camera moves.
- It takes some 0.15 seconds per brick on a PC, because only the 8 likeliest parts are compared. It has not been timed on a Raspberry Pi.
- The belt width must be right within some 4%, or it does more harm than good. That is why the calibration below, which is off by up to 10% for tall bricks close to the camera, is not used for this.
- At the edge of the belt, the side that is cut off only says that the brick reaches at least that far.
- Needs a reference database made since this exists: train again, or run `build_reference_db.py`. Not used for bricks that touch each other.

#### Second Camera (Optional)

`side_camera.py`: a camera beside the belt, 35 to 50 degrees above it, that sees the same stretch as the main one. It shows how tall bricks are. The main camera still finds and counts them; the second adds its pictures and outlines to each brick. If it fails, the main camera goes on alone.

1. On Windows, start a second webcam server: `python webcam_server.py --camera 1 --port 5001`. Settings > Detector > Second Camera, or `curl -X POST "http://localhost:8000/side_camera?camera_type=http&url=http://host.docker.internal:5001"`. Also possible: `camera_type=usb&source=1`, or `camera_type=video_file&video_file=...`, which is played in step with the main video.
2. Calibrate the background: does both cameras.
3. Calibrate With Three Bricks: does both, and works out how their places on the belt correspond. The camera may stand on either side of the belt. The setting is `side_pose`.

- Bricks must run from side to side in its picture. Nothing else may move there.
- Mount it above 35 degrees: the model is trained on views from 45 to 90 degrees.
- **Only tested in simulation**, with 111 bricks of 24 parts, drawn by the same ray tracer that made the training images: 95% right with one camera, 99% with a second one at 45 degrees. By looks alone 82% and 97%. Expect less from real cameras; there are no real videos with two cameras to test on.
- Not used for bricks that touch each other, nor in manual mode.

#### Finding Unknown Parts

`part_finder.py`: a brick that the sorter is not sure about is looked up in a catalogue of 2990 ordinary parts from the LDraw library. Everything happens on this computer; nothing is sent anywhere.

1. The outline along the belt is compared with every part. The 60 that fit best remain.
2. Each is drawn exactly as the brick lies under the camera (own ray tracer, not LDView).
3. The edges in the drawings are compared with those in the pictures.

The best five are offered with the brick on the Inventory page ("Check unsure"), with their drawings. Click the right one. The brick keeps its first name until then.

- Needs the camera calibrated with three bricks, and a PC: the package `embreex` does not exist for the Raspberry Pi.
- It runs in a process of its own at low priority, some 10 to 15 seconds per brick. The catalogue (`output/catalogue.npz`) is made at the first unknown brick, in 2 to 5 minutes. Delete the file to make it again after an update of the library.
- Left out: prints, stickers, Duplo, minifigures, animals, electric parts and parts over 14 cm. Moulds that hardly differ, such as 60475a and 60475b, are named once.
- Tested on 113 bricks in 23 real belt videos of special parts, 22 of which the model was never taught (named by eye; the authors do not say what they are). For the 97 fully visible ones, the right part was first for 51% and among the five for 74%. For the 16 at the edge of the belt only 19%. The weight of the outlines was chosen on the same bricks.
- **To be looked up, a brick must be unsure.** Special bricks often got a confident wrong name: 46 in 100. Now the confidence is at most 0.5 if the named part's outline is more than 0.8 mm off. That leaves 28 in 100, and makes 7 in 100 rightly named ordinary bricks unsure.
- Choosing a part only corrects the record. To have it recognised from then on, add its number to the parts in Settings and train again.

#### Accuracy

Measured by playing 19 real belt videos through the engine: 374 single bricks of 18 parts, of which these are the 181 that no training has seen. "Sure" means a confidence above 0.8. The camera was worked out from three 2x4 bricks, as a user would.

| Setup | Right | Right part among the first two | Sure | Right when sure |
|---|---|---|---|---|
| Drawings and downloaded photos | 67% | 86% | 49% | 82% |
| The same, with outlines | 77% | 87% | 72% | 88% |
| Also trained on belt videos, no outlines | 81% | 92% | 74% | 93% |
| Both | 88% | 94% | 85% | 94% |
| Hardcore, a fifth of its length (500 drawings, 30 epochs), with belt marks | 91% | - | 78% | 97% |

- The belt videos in training and test are the same belt, camera and light. On another belt, expect less from them, and more from your own photos and checked bricks.
- Which part the camera was worked out from (3001, 3002, 3010 or 3023) made a difference of two points.
- The weight of the outlines was chosen on the same videos, though anything from two thirds to 1.3 times it gives the same.
- With 181 bricks, differences of 2 or 3 points can be chance. The shortened hardcore training also raised the photo test from 79% to 81%, and the six parts without belt videos from 82% to 88% there.
- Bricks hanging over the edge of the belt: 83% right, 96% of 23 with the shortened hardcore training.
- Still hard: a 1x2 tile taken for the 1x2 cheese slope.
- Six parts were in no video: 2357, 3020, 3021, 3022, 3034 and 3832.
- Measured before parts that do not fit their outline were marked unsure, which lowers "Sure" by some 7 points.
- Not counted here: neighbours that come close can be recorded as one.

**With 100 parts** (the set "common and special"; large network, 300 drawings per part, 20 epochs continued from the 24-part model, 2 h 42 min on 4 cores of the same processor). Same live engine, with outlines and belt marks, on 52 belt videos, only bricks kept out of training:

| Bricks | Model | Right | Sure | Right when sure | Sure but wrong |
|---|---|---|---|---|---|
| 181 of the 18 common kinds | 24 parts | 91% | 72% | 97% | 2% |
| The same | 100 parts | 84% | 71% | 96% | 3% |
| The same | 100 parts, full length | 86% | 72% | 96% | 3% |
| 165 of 33 other kinds, mostly special | 100 parts | 90% | 76% | 98% | 2% |
| The same | 100 parts, full length | 89% | 78% | 98% | 1% |

- **Full length** is all of `level=hardcore`: 1500 drawings per part and 150 epochs, 17 hours. On the belt it makes no measurable difference: of the 346 bricks, 11 that were wrong became right and 9 that were right became wrong. On photos it helps, see below.
- **More parts cost accuracy on the common ones.** If you only have common bricks, keep the set of 24.
- Two more of the 33 kinds' bricks were not recorded as single bricks. Counting them as wrong makes it 89%, and 88% at full length.
- Special bricks were named with confidence but wrongly 46 times in 100 by the 24-part model, before the check of outlines (28 with it). Those were other bricks of partly other kinds, so only roughly comparable.
- Again the same belt, camera and light in training and test, and only 1 to 13 bricks per kind.
- 49 parts were never filmed. On downloaded photos in changed colours they are right 86% of the time (46 parts, 650 photos), the filmed ones 80% (1008 photos). At full length 92% and 87%. How they do on a belt is not known.
- 3062b, 4589 and 50950 have neither videos nor test photos: learned from drawings, not tested.
- Weakest on photos: 3007 (25%), 3622 (38%), 47905 (50%). At full length 3007 (25%), 3004 (52%), 47905 (58%), 3622 (62%).

#### Camera Angle and Brick Size

This older check needs one lying brick and no moving belt. It is not used for a brick whose outline could be compared.


**Tilt the camera to 55-65 degrees above the belt** (90 is straight down). From straight above, a 2x4 brick and a 2x4 plate look the same; tilted, their height shows. In a simulation of 24 parts lying in every way they can land, the right part was found 68% of the time at 85 degrees and 88% at 55. Point the camera across the belt, so that bricks travel left to right in the picture. Then calibrate, giving the angle. The model does not need training again: drawing the training images from the camera's own angle was tried and did not help.

Tells apart parts that look alike but differ in size, such as 2x3 and 2x4 bricks (`brick_size.py`). It is off until calibrated. Calibrate the background, lay one brick flat in the centre with its long side running left to right, then use Settings > Detector > Calibrate Size, or:
```bash
curl -X POST "http://localhost:8000/inference/size/calibrate?part=3001&elevation=57"
```

- The result is the settings `frame_width_mm` (how much belt the middle of the picture shows) and `camera_elevation`. Repeat this when the camera moves.
- With the angle known, sizes are corrected for perspective: on a tilted camera, bricks near the top of the picture are further away. This assumes a 60 degree wide picture; add `&field_of_view=` for a different lens.
- The size is measured from sharp edges, so shadows do not count, and is the median over all frames in which the brick is fully visible.
- The reference database holds the sizes at which each part can be seen, worked out from its LDraw shape and the ways it can lie.
- Size and looks are combined as probabilities. Size alone never rules a part out.
- It cannot separate parts with the same outline. A 2x4 tile upside down looks like a 2x4 plate from any angle.

#### Brick Colour

Names each brick's colour (`brick_color.py`, 34 solid LEGO colours). It needs no training: the colour in the picture is divided by the light on the belt, and compared with the official colours.

- **White belt**: works as soon as the background is calibrated.
- **Any other belt**: put one white brick in view and use Settings > Detector > Calibrate With White Brick, or `curl -X POST "http://localhost:8000/inference/color/calibrate"`. It is the setting `white_brick`; repeat it when the lighting or camera settings change. Until then a dark belt gives no colour.
- The colour is the median over all frames in which the brick is fully visible, taken from its rim. A brick at the edge of the belt gets a colour too, and is marked unsure if little of it was seen.
- Checked by eye on real belt videos, for bricks that were fully visible: 57 of 62 bricks and 49 of 55 gears and wheels that the method was tuned on, and 64 of 89 other gears and wheels. Weak spot: small glossy black parts often come out as Dark Bluish Gray. Transparent, metallic and printed bricks are not handled.

**Switch modes**:
```bash
# Auto mode (detects centered objects automatically)
curl -X POST "http://localhost:8000/inference/mode?mode=auto"

# Manual mode (classify on demand via button)
curl -X POST "http://localhost:8000/inference/mode?mode=manual"
```

## Code Structure

### Vision Service (`vision/src/`)

- **`main_api.py`** - FastAPI server with endpoints for training, inference, video streaming, settings, and camera control
- **`train.py`** - Trains the model in the background, builds the reference database, tests the result and puts it in use
- **`brick_renderer.py`** - Ray-traced drawings of bricks lying on a belt, painted in any colour and light
- **`training_data.py`** - Training images: drawings mixed with cut-out photos; also the two other datasets
- **`get_real_photos.py`** - Downloads real LEGO photos and splits them into training and test sets
- **`get_belt_videos.py`** - Downloads videos of LEGO bricks on a real belt and crops the bricks for training
- **`inventory.py`** - Which brick is in which box: filling boxes, search, picking plans, corrections
- **`workflow.py`** - The state of every step and what to do next, for the start page; downloads in the background
- **`box_labels.py`** - Barcode labels for the boxes: making, printing and reading back their numbers
- **`inventory_api.py`** - HTTP endpoints for sorting and the inventory
- **`photo_capture.py`** - Saves labelled photos of bricks passing the camera, for training and testing
- **`settings_manager.py`** - Persistent settings storage (dataset, epochs, batch_size, camera_type) saved to JSON
- **`model.py`** - LegoEmbeddingNet (MobileNetV3 + metric learning)
- **`synthesizer.py`** - LegoSynthesizer generates synthetic training samples with perspective transforms, shadows, and camera effects (auto-loads calibration background)
- **`generate_backgrounds.py`** - Generates synthetic background images (solid colors, gradients, textures) for training diversity
- **`ldraw_parser.py`** - Parses LDraw .dat files and resolves subfile references to build 3D geometry
- **`ldraw_renderer.py`** - Software 3D renderer for generating multi-view training images from LDraw models
- **`generate_ldraw_dataset.py`** - CLI tool to generate training images from LDraw library
- **`ldview_renderer.py`** - LDView-based renderer for realistic 3D renders
- **`generate_ldview_training_data.py`** - CLI to generate training data using LDView
- **`build_reference_db.py`** - Generates reference embedding database from trained model for nearest-neighbor classification
- **`camera.py`** - Camera wrapper supporting USB, CSI (Raspberry Pi), HTTP webcam, and video file modes
- **`webcam_client.py`** - WebcamClient class for fetching frames from Windows host
- **`inference.py`** - Real-time inference engine: detect, track, crop, then nearest-neighbor search
- **`brick_tracker.py`** - Follows each brick across the view, so it is classified once, from two angles where possible
- **`belt_marks.py`** - Seams and flaps of the belt, learned from the empty belt, which are not counted as bricks
- **`brick_size.py`** - Measures a brick and compares it with the sizes each part can have
- **`brick_geometry.py`** - Compares a brick's outline along the belt with the exact shape of each part, and works out where the camera is
- **`side_camera.py`** - The second camera: which brick it sees where, and what that adds
- **`part_finder.py`** - Looks up unknown bricks in a catalogue of LDraw shapes by drawing the candidates
- **`brick_color.py`** - Names a brick's colour whatever the light, and understands colour words
- **`brick_splitter.py`** - Tells bricks that touch each other apart
- **`background_diff_detector.py`** - Background subtraction detector for object detection with calibration persistence
- **`preprocessor.py`** - Image preprocessing utilities
- **`ingest_rebrickable.py`** - Downloads LEGO part images from Rebrickable API

### Frontend (`frontend/app/`)

- **`page.tsx`** - The workflow: set up, teach, sort, check, find
- **`live/page.tsx`** - Dashboard with live video feed, bounding box visualization, auto-classification pipeline indicator, calibration controls, and machine controls
- **`inventory/page.tsx`** - Sorting into boxes, part search, collecting a list of parts, checking unsure bricks
- **`capture/page.tsx`** - Collect labelled photos on your own belt, and delete bad ones
- **`training/page.tsx`** - Training dashboard with live training images, logs, calibration background display, and training controls
- **`settings/page.tsx`** - Settings page for configuring dataset, training parameters, camera source, and video file upload
- **`layout.tsx`** - Root layout
- **`globals.css`** - Tailwind CSS styles
- **`../components/`** - Shared parts: `api.ts` (calls and types), `BeltEdges.tsx`, `BoxAlert.tsx`, `CheckBricks.tsx`, `PickList.tsx`, `Header.tsx`

### Data Directories

- **`vision/data/`** - Training data (clean brick images, backgrounds, Rebrickable database)
- **`vision/data/real_photos/`** - Downloaded photos, split into train and test
- **`vision/data/belt_videos/`** - Pictures cropped from downloaded belt videos
- **`vision/data/belt_photos/`** - Photos captured on your own belt, split into train and test
- **`vision/data/ldraw_renders/`** - LDraw Python software renderer output
- **`vision/data/ldview_training/`** - LDView realistic 3D renders
- **`vision/input/`** - Input images for processing (includes .dat files for LDView training)
- **`vision/output/`** - Generated outputs
- **`vision/output/models/`** - Trained models (lego_embedder_final.pth)
- **`vision/output/reference_db.npz`** - Reference embedding database for nearest-neighbor classification
- **`vision/output/inventory.db`** - The inventory
- **`vision/output/belt_marks.npz`** - Seams and flaps of the belt
- **`vision/output/catalogue.npz`** - Shapes of 2990 parts, for finding unknown ones
- **`vision/output/calibration_bg_side.npy`** - Saved background of the second camera
- **`vision/output/calibration_bg.npy`** - Saved calibration background (auto-loaded on startup)
- **`vision/output/settings.json`** - Persistent settings (dataset, epochs, batch_size, camera_type, video_file)
- **`vision/output/video_uploads/`** - Uploaded video files for video file mode
- **`vision/output/debug/`** - Debug outputs (test frames, detector visualizations)

## Key Technical Details

### Training Recipe

Shared by the app, `build_reference_db.py` and the validation (`training_data.py`, `train.py`):

- `brick_renderer.py` ray-traces 252 drawings of each part: in the ways it comes to rest, seen from 45 to 90 degrees, with dark hollows, shadows on the belt and gloss. 12 are kept for testing. They are cached in `data/drawings/`. Drawing 24 parts takes some 10 minutes, once. It needs a PC: the package `embreex` does not exist for the Raspberry Pi.
- Light and shape are stored apart from colour, so every training image gets a random colour, light, size, turn and background. Half the backgrounds come from the calibrated belt, if there is one.
- A third of the images of a part are photos, if there are any: downloaded ones (`data/real_photos/train/<part>/`), ones from belt videos (`data/belt_videos/train/<part>/`) and ones from your belt (`data/belt_photos/train/<part>/`) in equal shares.
- Most photos are cut out and given another background and colour. In the archive, every part has its own (all 1x4 bricks are lime, all 2x4 plates lie on white), and a model learns those instead of the shape. Trained the old way, it named 83% of the test photos, but 54% of the same photos in changed colours.
- The loss is cross-entropy on the cosine similarity to one direction per part.
- The finished model is scored on `data/belt_photos/test/`, else on `data/real_photos/test/` in changed colours, else on the held-out drawings. The score is saved in `output/models/lego_embedder_final.json`, and the model before it in `lego_embedder_previous.pth`.
- Training continues from the last model if it used the same recipe. Parts no longer in the setting are forgotten.

### Training Data Sources

The system supports three training data sources (configurable via Settings page or API):

#### 1. LDraw Python Software Renderer

Uses the [LDraw](https://www.ldraw.org/) 3D parts library to generate true multi-view training images:

**Setup:**
```bash
# Download complete.zip from https://library.ldraw.org/library/updates/complete.zip
# Place in vision/ directory, then extract:
cd vision && unzip complete.zip -d data/

# Generate training renders (94 parts × 5 colors × 8 views = 3,760 images):
python vision/src/generate_ldraw_dataset.py --num-parts 100 --views-per-color 8 --num-colors 5
```

**Key files:**
- `ldraw_parser.py` - Parses .dat files, resolves subfile references, extracts 3D geometry
- `ldraw_renderer.py` - Software 3D renderer with orthographic projection, shading, multi-view generation
- `generate_ldraw_dataset.py` - CLI to generate training images

**Advantages:**
- True 3D viewpoint variation (elevation 20-70°, azimuth 0-360°)
- Consistent geometry across all angles
- 23,000+ parts available in LDraw library

#### 2. Ray-Traced Drawings and Photos (Default)

The setting is still called `ldview`, after the program that made the pictures before. Nothing needs to be generated beforehand; see Training Recipe. LDView itself is only used by `generate_ldview_training_data.py` (see `vision/LDVIEW_RENDERER.md`).

#### 3. Rebrickable On-the-Fly Synthesis

Uses single-viewpoint CGI renders from Rebrickable with aggressive real-time augmentation:
- Perspective transforms to simulate angle changes
- Synthetic shadows and camera effects
- Multiple backgrounds generated on-the-fly

**Generate backgrounds:** `python vision/src/generate_backgrounds.py`
**Test augmentations:** `python vision/src/test_synthesizer.py`

### Persistent Settings System

Settings are stored in `vision/output/settings.json` and persist across restarts:

**Default Settings:**
- Dataset: `ldview` (ray-traced drawings plus real photos)
- Epochs: `30`
- Batch Size: `48` (at least 32 is used)
- Parts: 24 common parts
- Camera Type: `usb`
- Video File: `null` (none selected)
- Video Playback Speed: `1.0` (normal speed)

**Configure via Settings Page:**
Navigate to `http://localhost:3000/settings` to configure:
- Dataset source (ldraw, ldview, rebrickable)
- Training parameters (parts, epochs, batch size)
- Camera source (usb, csi, http, video_file)
- Video file selection and upload
- Video playback speed

**Configure via API:**
```bash
# Get current settings
curl http://localhost:8000/settings

# Update settings
curl -X POST http://localhost:8000/settings \
  -H "Content-Type: application/json" \
  -d '{"dataset": "ldview", "epochs": 20, "parts": ["3001", "3003", "3004"], "camera_type": "http"}'

# Reset to defaults
curl -X POST http://localhost:8000/settings/reset
```

### Starting Training

**Via Settings + Frontend (Recommended):**
1. Configure settings at `http://localhost:3000/settings`
2. Click "Save Settings"
3. Navigate to `http://localhost:3000/training`
4. Click "Start Training" (uses saved settings)

**Via API:**
```bash
# Learns the parts in settings.json
curl -X POST "http://localhost:8000/train/start?epochs=20&batch_size=48&dataset=ldview"
```

### Camera System

The `Camera` class in [camera.py](vision/src/camera.py) supports four modes (switchable via Settings page or API):

- **USB Camera** (`usb`): Direct USB webcam via `cv2.VideoCapture(0)`
- **CSI Camera** (`csi`): Raspberry Pi camera module via GStreamer or V4L2
- **HTTP Camera** (`http`): Remote webcam via `WebcamClient` (for Docker on Windows)
- **Video File** (`video_file`): Pre-recorded MP4/AVI/MOV video that loops continuously with configurable playback speed

**Switch camera via API:**
```bash
curl -X POST "http://localhost:8000/camera/type?camera_type=video_file"
```

**Switch camera via Settings page:**
Navigate to `http://localhost:3000/settings` and select camera source.

#### Video File Mode

The video file mode allows you to use pre-recorded videos for testing and development without a physical camera:

**Upload a video:**
1. Navigate to Settings page: `http://localhost:3000/settings`
2. Select "Video File" as camera source
3. Click "Upload Video" and select an MP4, AVI, MOV, MKV, or WebM file
4. Select the uploaded video from the list
5. Adjust playback speed (0.1x to 5.0x)
6. Click "Save Settings"

**Video file storage:**
- Uploaded videos are stored in `vision/output/video_uploads/`
- Videos loop automatically when playback reaches the end
- Playback speed can be adjusted in real-time

**Working without a camera:** the video file mode can stand in for the whole belt. "Calibrate" works out the empty belt from the video by itself, and a photo capture plays the video once from the beginning, so no brick is saved twice. Real belt videos to try: [Bricks](https://mostwiedzy.pl/en/open-research-data/video-of-lego-bricks-on-conveyor-belt-wide-brics,804033744844325-0) (T. Boiński, Gdańsk University of Technology, CC BY-NC-SA, non-commercial). Each video shows one kind of brick: 01 is 2x2 (3003), 03 is 2x3 (3002), 04 is 2x4 (3001), 05 is 2x6 (2456) and 06 is 2x8 (3007).

**Video management API:**
```bash
# Upload video
curl -X POST -F "file=@myvideo.mp4" http://localhost:8000/video/upload

# List uploaded videos
curl http://localhost:8000/video/list

# Delete video
curl -X DELETE http://localhost:8000/video/{filename}

# Set playback speed
curl -X POST "http://localhost:8000/video/playback_speed?speed=2.0"
```

## Important Conventions

### API Port Mapping
- **Vision API**: `8000` (Docker container port 8000 → host port 8000)
- **Webcam Server**: `5000` (Windows host only)
- **Frontend**: `3000` (Next.js dev server)

### Frontend API Configuration
The frontend hardcodes the Vision API URL in `frontend/app/training/page.tsx`:
```typescript
const API_URL = "http://localhost:8000";
```

If running Vision API on a different host/port, update this variable.

### Docker Host Networking
The vision container uses `extra_hosts` to access the Windows host:
```yaml
extra_hosts:
  - "host.docker.internal:host-gateway"
```

This allows the container to reach `http://host.docker.internal:5000` for the webcam server.

### Model Checkpointing
Trained models are saved to `/app/output/models/` inside the container, which maps to `vision/output/models/` on the host via Docker volume mount.

Final model: `lego_embedder_final.pth`

### Environment Variables
The vision service reads:
- `PYTHONUNBUFFERED=1` - ensures logs appear immediately
- `USE_HTTP_WEBCAM=true` - enables HTTP webcam mode
- `WEBCAM_SERVER_URL` - webcam server URL

## Development Workflow

### Starting from Scratch (Containerized - Recommended)

1. **Start webcam server** (Windows terminal 1):
   ```bash
   python webcam_server.py
   ```

2. **Start vision API** (terminal 2):
   ```bash
   cd vision
   docker-compose up --build
   ```

3. **Start frontend** (terminal 3):
   ```bash
   cd frontend
   docker-compose up --build
   ```

4. **Access dashboards**:
   - Main: http://localhost:3000
   - Training: http://localhost:3000/training
   - Settings: http://localhost:3000/settings
   - Vision API docs: http://localhost:8000/docs

### Local Development (Alternative)

If you prefer to run the frontend locally without Docker:

1. **Start webcam server** (Windows terminal 1):
   ```bash
   python webcam_server.py
   ```

2. **Start vision API** (terminal 2):
   ```bash
   cd vision
   docker-compose up --build
   ```

3. **Start frontend** (terminal 3):
   ```bash
   cd frontend
   npm install  # First time only
   npm run dev
   ```

**Note:** See [DASHBOARD_SETUP.md](./DASHBOARD_SETUP.md) for additional deployment options.

### Testing Webcam Access

Inside the vision container:
```bash
docker-compose exec vision python src/test_webcam.py
```

This captures a test frame and saves to `vision/output/test_webcam_frame.jpg`.

## Project Status

**Current Phase**: Phase 1-2 (Computer Vision + Initial Frontend)

Completed:
- ✅ Docker-based vision service with FastAPI
- ✅ HTTP webcam streaming for Windows development
- ✅ Metric learning model architecture (MobileNetV3)
- ✅ Three dataset options: LDraw Python, LDView, Rebrickable
- ✅ Synthetic data generation pipeline
- ✅ Training API with live status updates
- ✅ Frontend training dashboard with live visualization
- ✅ Dedicated Settings page with persistent storage
- ✅ Camera switching (USB, CSI, HTTP)
- ✅ Video streaming endpoints
- ✅ Settings management API
- ✅ Inventory in SQLite, with box filling, search and picking plans
- ✅ Colour recognition

In Progress:
- 🚧 Inference engine refinement

Planned:
- Phase 3: Developer mode for the hardware
- Phase 4: Hardware interface (Raspberry Pi GPIO, motors, servos)

## Troubleshooting

### "Failed to connect to webcam server"
- Ensure `webcam_server.py` is running on Windows host
- Check firewall isn't blocking port 5000
- Test: `curl http://localhost:5000/status` from host

### "Camera not opening on Windows"
- Close other apps using webcam (Teams, Zoom, etc.)
- Try different camera index: `python webcam_server.py --camera 1`
- Check Windows Privacy Settings → Camera

### Frontend can't reach Vision API
- Ensure vision container is running: `docker-compose ps`
- Check API is responding: `curl http://localhost:8000/health`
- Verify port 8000 is mapped in `docker-compose.yml`

### Training stops with an ERROR
- "No LDraw file for ...": check the part number in Settings, or put its `.dat` file in `vision/input/dat_files/`
- "The LDraw library was not found": run inside Docker, which includes it

## References

See project documentation:
- [ARCHITECTURE.md](./ARCHITECTURE.md) - System architecture details
- [BACKGROUND.md](./BACKGROUND.md) - Chaotic storage methodology explained
- [PRD.md](./PRD.md) - Product requirements and KPIs
- [WEBCAM_SETUP.md](./WEBCAM_SETUP.md) - Detailed webcam setup guide
- [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) - Development roadmap
