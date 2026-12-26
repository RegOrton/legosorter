# Connecting the machine to the software

The control program does not exist yet. This page says what it has to do, and where the machine and the existing repo disagree.

## Hardware the software sees

| Device | Connection | Job |
|---|---|---|
| Webcam | USB | Looks straight down at the drop, about 20 cm above the fast belt |
| Relay 1 | USB | Starts and stops the slow belt |
| Relay 2 | USB | Starts and stops the bin belt |
| Fast belt | None | Runs all the time at full speed |

## Feed rules

1. Run the fast belt at full speed, about 76 mm/s. Set the slow belt to its slowest, about 18 mm/s.
2. **Stop the slow belt** as soon as a brick appears in the first 60 mm after the drop.
3. **Restart it** once that patch has been clear for 0.4 s.
4. If the patch stays blocked for 5 s, stop and beep. A brick may be stuck.
5. Count and identify each brick once, as it leaves the guards.
6. If bricks overlap in the picture, mark that bin for a recount.

The simulation assumed 0.2 s from a brick landing to the slow belt stopping. At 0.5 s, an earlier layout had more overlap (23%).

## Bin swap rules

1. At the target count (80 or 100), stop the slow belt.
2. Wait 7 s after the last brick leaves the guards, so the fast belt is empty.
3. Run the bin belt far enough to move one bin, 165 mm. At 40 mm/s that is about 4 s.
4. Restart the slow belt and count into the next bin number.
5. Before the next swap, wait until the full bin has been taken off and an empty one added.

A brick or two may land after the last one counted. Log them in the bin they fell into. Bins are loaded in number order, so nothing has to scan the barcodes.

## Where the machine and the vision code disagree

This is the biggest gap in the project. It was found by reading the code, not by running it.

**`vision/src/inference.py` classifies one still brick in the middle of the frame.** In AUTO mode a brick must be centred and stay within 5 pixels for 8 frames. On the fast belt a brick moves about 2.5 mm every frame at 30 fps, so it is unlikely ever to count as stable.

| The machine needs | The code does now |
|---|---|
| Several bricks in view at once | Tracks one centred brick |
| Bricks moving at about 76 mm/s | Waits for a brick to stop |
| Touching bricks told apart | `background_diff_detector.py` finds outlines, so touching bricks would probably merge into one |
| Each brick counted once | No tracking from frame to frame |
| A fast "brick has landed" signal | Not there. It can be simple frame differencing, separate from classification |

Two ways forward:

- **Stop and look.** Stop both belts for each picture. That fits the current code better, but costs speed, needs a relay on the fast belt too, and still leaves several bricks in view.
- **Track and classify.** Detect every brick, follow it across frames, classify its best views and log it as it leaves. This suits the machine, and is new work.

The same steady background helps both: a white belt, a fixed lamp and a fixed camera.

## Where the machine and the PRD disagree

The PRD was written before this design. It has **not** been changed, so someone needs to decide which one wins.

| PRD | This design |
|---|---|
| 30 bricks per box (FR-LOG-02) | 80 to 100 per bin |
| Single file with 10 mm gaps (FR-VIS-01) | Spread out, with about 1 in 6 overlapping |
| Raspberry Pi with GPIO (FR-HW-01) | PC with USB relays |
| Servo gate to reject bricks (FR-HW-02) | No reject path. Unsure bricks go in the bin and get flagged |
| Gantry or carousel (FR-HW-02) | A bin belt, or swapping by hand |
| Physical emergency stop (FR-HW-03) | None yet |
| 500 ms to process a brick (FR-VIS-04) | Fine for naming a brick, but the landing signal needs about 200 ms |
| At least 30 bricks a minute | 62 to 78 in simulation |

## What to store

At least `brick_id`, `colour`, `confidence`, `bin_id` and `timestamp` for each brick, as the PRD's inventory ledger asks. For each bin, also store the count and a `needs_recount` flag.
