# Connecting the machine to the software

**If you are working on the software, start here.** This page lists what the machine gives you, what it needs from you, and how it meets the needs found in your code.

Software checked: branch `claude/ldview-renderer-training-01HMhTFJwH5UdDs6Uzs1aZ44` at commit `30290b7` (31 December 2026). It was read, not run. Later commits may change what is below.

## What the software still has to do

| # | Job | Detail |
|---|---|---|
| S1 | Drive three USB relays | Slow belt, fast belt, bin belt. Nothing in the code does this yet |
| S2 | Stop button on screen | Switch off all three relays at once. Nothing may restart by itself (FR-HW-04) |
| S3 | Meter the slow belt | See "Feed rules" |
| S4 | Swap bins | See "Bin swap rules". Now a full box only alerts a person |
| S5 | Ask for a 1280 x 720 picture | `webcam_server.py` asks for 640 x 480. If the webcam crops to do that, a 2x8 near the front edge moves only 26% of the picture width while wholly in view. The tracker wants 35% |
| S6 | Set `box_capacity` to 80 | The default is 30 |
| S7 | Set `belt_region` to the belt's two edges | The next bin and the bin belt can show in the top right corner of the picture, and they move at a swap. The orange arm shows along the bottom |
| S8 | Flag overlapping bricks | Bricks on top of each other are not separated now. Mark the box `NEEDS_RECOUNT` |
| S9 | Alert on a jam | See "Jams" |
| S10 | Optional: print a 63 x 35 mm label | The 90 x 50 mm label is taller than the bin's 40 mm front, so it has to be printed at 70% |

## Hardware the software sees

| Device | Connection | Job |
|---|---|---|
| Webcam | USB, straight into the PC | Looks across the fast belt, 60 degrees up, from 130 mm away |
| Relay 1 | USB hub | Slow belt |
| Relay 2 | USB hub | Fast belt |
| Relay 3 | USB hub | Bin belt |
| Light bar | USB hub, power only | Always on |
| Emergency stop | None | Cuts mains to all three belt adapters. The software cannot see it |

Because the software cannot see the emergency stop, treat "no bricks for a while" as a stop. After one, a person must press start on the switch **and** in the program.

## The picture

![What the webcam should see](../images/camera_view.png)

Rendered from the design with a 60 degree lens, not photographed. The thin diagonal line stands for the belt's seam.

- Bricks enter on the **left** and leave on the right, at about 76 mm/s.
- About 16 cm of belt fills the picture's width.
- A brick takes about 2 seconds from the drop to the picture, and about 1 second from the picture to the bin.

## Feed rules

1. Run the fast belt flat out, about 76 mm/s. Run the slow belt at its slowest, about 18 mm/s.
2. **Stop the slow belt** when a brick shows in the first 40 mm at the left of the picture. The simulation assumed this takes 0.2 s.
3. **Restart it** once that strip has been clear for 0.4 s.
4. Count each brick once, as it leaves the picture.

**Without any camera signal,** a timer also works: slow belt on for 0.3 s, off for 0.8 s, and repeat. It feeds about half as fast, with less overlap. See [SIMULATION.md](SIMULATION.md).

## Jams

The camera no longer sees the drop, so it cannot see a brick stuck there.

- A brick that stays in the picture for 5 s without moving: stop everything and alert.
- No brick for 30 s while the slow belt should be feeding: stop and alert. The hopper is empty, something is stuck at the drop, or the emergency stop was pressed. The longest gap in simulation was 9 s with the camera and 22 s with the timer.

These limits are a starting point and have not been tested.

## Bin swap rules

1. At 80 bricks, stop the slow belt. A few more are still on the way, and they belong in the **same** bin, so keep counting.
2. Wait until no brick has left the picture for 7 s.
3. Run the bin belt far enough to move one bin, 165 mm. At 40 mm/s that is about 4 s.
4. Register the change with `POST /inventory/boxes/change`, then restart the slow belt.
5. Before the next swap, stop and alert until a person has lifted off the full bin and added an empty one behind.

## How the machine meets the software's needs

| Need, and where it was found | State |
|---|---|
| Bricks enter the picture from the side (`brick_tracker.py`) | **Met on paper.** The guards end before the picture starts |
| A brick moves 35% of the width while wholly in view (`view_separation`) | **Met on paper at 1280 x 720:** 37 to 52% for a 2x8. See S5 |
| Camera 55 to 65 degrees up, looking across the belt | **Met on paper:** 60 degrees |
| Camera and light never move after calibration | **Unknown.** Rigid printed arm, clamped on. Estimated sag 0.4 mm after a year. Knocks, vibration and the clamp's grip are untested |
| The belt's whole width in view | **Met on paper** |
| Nothing but bricks moving in view | **Met only with S7** |
| White belt, steady light, no hard shadows | **Unknown.** Flicker, glare and shadows need a real test |
| Few bricks on top of each other | **Not met.** 20 to 24% overlap with camera metering. 5 to 7% are more than 30% hidden |
| About 60 degrees of view | **Unknown.** The webcam is listed as 65 degrees. Its close focus is not confirmed |
| Brick recorded before it falls | **Met on paper** |
| Label on the front of each bin | **Met at 70% size.** A real scan is untested |

A second camera beside the belt is optional in the software. This design has none.

## Where the machine falls short of the PRD

- **FR-VIS-01** allows 20% overlap. Camera metering gives 20 to 24% in simulation. The timer gives 11 to 18%, but at half the speed.
- **FR-HW-04** needs S1 and S2 for the stop on screen. The physical button is in the design but has not been bought or tested.

## What to store

At least `PartID`, `ColorID`, `ConfidenceScore`, `BoxID` and `Timestamp` for each brick, as FR-LOG-03 asks. For each bin, also the count and a `NEEDS_RECOUNT` flag.
