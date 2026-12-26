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
| **Current: guards at the drop, stackable bins, bin belt** | **78** | **16%** | **935 g** |

- **No shrouding.** The hood, boxed chute, LED strip, light beam and Raspberry Pi came out. It got faster and simpler, but about 1 brick in 100 bounced out.
- **Guards at the drop.** Two 95 mm guards went back in, only at the drop. They stopped nearly all the escapes. The webcam clips onto one of them.
- **The slow belt overlaps the fast one by 60 mm.** With less overlap, a brick fell behind the fast belt.
- **The webcam does the light beam's job.** It sees each brick land and stops the slow belt.

## 4. Bins

- **From 20 to 100 bricks per bin.** At 20, 10,000 bricks would need 500 bins.
- **Open-front stacking bins, not tubs with lids.** You can reach into a stack without taking it apart, and they have a label slot.
- **Bins travel front to back.** Moving them sideways left only a few millimetres to spare each side of the belt.
- **650 ml takeaway tubs overflowed** at 100 bricks. About 13 in every 100 missed or sat on the rim.
- **The end lip matters.** Without it, 4 to 9 of every 100 bricks fell down the gap beside the bin.

## 5. Fixing with foam tape

The hopper, strips, guards, lip and stands hook over the conveyors and hold with 2 mm foam tape. Nothing depends on where the conveyors' screw holes are, because no listing shows them.

## The option with no machine

Tip about 100 bricks on a lit tray, shake them flat, take one photo and pour them into a bin. That is about 100 trays. At a guessed two minutes each, it is under 3.5 hours, with nothing to build. It also tests the vision software, so it is worth doing first.
