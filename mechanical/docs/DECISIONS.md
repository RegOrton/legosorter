# Design decisions

Why the machine looks the way it does, oldest first. Rates are from simulation unless it says otherwise.

## The job

- About 30 lb (13.6 kg) of mixed LEGO. At a **guessed** 300 to 400 pieces a pound, that is 9,000 to 12,000 bricks. These notes use 10,000.
- Fill bins with random bricks and record what is in each one. Do not sort by type.
- Everything is 3D printed or bought online.
- Keep it simple.

## 1. Printed conveyors: dropped

The first design was a full line with a vibrating V-trough and printed conveyors. The belts needed 142 printed links pinned together with filament.

**Why it was dropped:** far too much fiddly printing. **Rule since then: conveyors are bought.**

## 2. Step lift and rotating disc: dropped

A moving set of steps lifted bricks onto a slow disc, and a spiral pushed them over the rim in single file.

| Version | Single bricks a minute | All bricks a minute | Filament |
|---|---|---|---|
| Reworked for speed | 31 | 48 | 934 g |
| Final, with covers | 30 | 45 | 1,436 g |

**Why it was dropped:** it solved the wrong problem. Single file only matters if each brick goes to its own bin. Here they all go into the same bin, so the camera only has to see them all.

If the goal ever changes to sorting by part type, single file matters again, and this idea is worth another look. Its CAD is not in this repo.

## 3. Two bought belts: kept

A slow belt feeds a faster one, which stretches the gaps between bricks.

| Version | Bricks a minute | Overlapping | Filament |
|---|---|---|---|
| Boxed in, with a camera hood | 57 | 15% | 807 g |
| No shrouding | 80 | 20% | 508 g |
| Guards at the drop, stackable bins, bin belt | 78 | 16% | 935 g |
| **Current: camera moved downstream, second camera and cradle added** | **84** | **22%** | **1,335 g** |

- **No shrouding.** The hood, boxed chute, LED strip, light beam and Raspberry Pi came out. It got faster and simpler, but about 1 brick in 100 bounced out.
- **Guards at the drop.** Two 95 mm guards went back in, only at the drop. They stopped nearly all the escapes. They are now 145 mm long, see section 6.
- **The slow belt overlaps the fast one by 60 mm.** With less overlap, a brick fell behind the fast belt.
- **The webcam does the light beam's job.** It stops the slow belt when a brick enters the picture.

## 4. Bins

- **From 20 to 100 bricks per bin.** At 20, 10,000 bricks would need 500 bins.
- **Open-front stacking bins, not tubs with lids.** You can reach into a stack without taking it apart, and they have a label slot.
- **Bins travel front to back.** Moving them sideways left only a few millimetres to spare each side of the belt.
- **650 ml takeaway tubs overflowed** at 100 bricks. About 13 in every 100 missed or sat on the rim.
- **The end lip matters.** Without it, 4 to 9 of every 100 bricks fell down the gap beside the bin.

## 5. Fixing with foam tape

The camera arms are the exception. They hang on a printed cradle with no tape, because foam creeps. See section 9.

The hopper, strips, guards, lip and stands hook over the conveyors and hold with 2 mm foam tape. Nothing depends on where the conveyors' screw holes are, because no listing shows them.

## 6. Camera moved off the drop

The webcam used to look straight down at the drop from a gooseneck. The vision software was then rebuilt to track moving bricks, and that position stopped suiting it. Its code and notes ask for bricks that enter from the side of the picture, a camera 55 to 65 degrees up looking across the belt, and a mount that never moves. See [INTEGRATION.md](INTEGRATION.md).

- **One printed arm holds the webcam and light,** 330 mm from the fast belt's start.
- **No side strips on the fast belt.** They would hide bricks from a tilted camera. The cost is that round pieces can roll off.
- **Guards 145 mm long that narrow by 4 mm a side.** Straight ones lost 9 bricks and jammed once in about 590 with grippy plastic. Narrowing by 7 mm jammed twice.
- **The picture's entry strip meters the feed,** because the camera can no longer see bricks land. Overlap rose from 16% to 22%.

## 7. Emergency stop

A bought no-volt-release switch plugs in ahead of the three belt adapters. It needs no wiring and no software, and is meant to stay off until someone presses start. Each belt also has its own relay, so the software can stop all three.

## 8. Second webcam

The main camera looks down steeply, so a 2x4 brick on its side and a 1x4 brick look nearly the same. The software already supports a second, lower camera that shows height.

- **It sits at the back, facing the main one,** 45 degrees up. The software allows either side, and there it stays clear of the light's arm.
- **Its arm is the first arm's design without the light,** on the same cradle.
- **There is still one light.** A second at the back would probably put glare in the main picture. This may change after a test with real webcams.

## 9. G-clamps dropped for a cradle

Each camera arm used to be held to the conveyor's side plate by a G-clamp. That needed a gap under the plate that nobody has measured, and one listing says the plates are PVC.

- **The fast belt now sits in one printed cradle,** pressed against its straight front wall by a wedge pushed in by hand.
- **Both camera arms hang on that cradle,** each with a tongue in a groove, a side stop and one M6 wing bolt. So they shouldn't drift apart, and they have a fixed place to go back to.
- **Camera height no longer depends on the guessed step** between the belt and the side plate.
- **The cost** is two more printed pieces, about 250 g and 9 hours.

## The option with no machine

Tip about 100 bricks on a lit tray, shake them flat, take one photo and pour them into a bin. That is about 100 trays. At a guessed two minutes each, it is under 3.5 hours, with nothing to build. It also tests the vision software, so it is worth doing first.
