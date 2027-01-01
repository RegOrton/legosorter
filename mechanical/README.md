# Mechanical design: two-belt brick feeder

The machine that feeds loose LEGO bricks past the camera and into numbered bins.

![The feeder: hopper, two belts, two webcams, light, stop button and bin belt](images/overview.png)

**Status: designed and simulated. Nothing has been built, bought or measured.** Last updated 1 January 2027.

**Do not print these parts yet.** The conveyor is drawn wrong, so they may not fit the real one. See [docs/OPEN_ITEMS.md](docs/OPEN_ITEMS.md).

New here, or back after a break? Read [docs/OPEN_ITEMS.md](docs/OPEN_ITEMS.md) first. It says what to do next.

## What it does

1. Bricks are tipped into a printed **hopper** over a **slow belt**.
2. The slow belt drops them onto a **fast belt**, which pulls them apart.
3. Two **webcams** on rigid arms look across the fast belt from both sides. The main one finds and counts each brick. The second sits lower and shows how tall it is.
4. The bricks fall into a **bin**. When the bin is full, a **bin belt** moves the next one into place.

The bins hold random bricks. This is the repo's chaotic storage idea: the machine does not sort by type, it only has to know what went into which bin. So bricks need to be **spread out, not in single file**. That one decision is why the machine is this simple.

## Key figures

| | |
|---|---|
| Feed rate, simulated | About 80 bricks a minute when the camera meters the feed, about 40 on a timer |
| Bricks overlapping another in the picture | 20 to 24% with the camera, 11 to 18% on a timer |
| Bin | 1 litre open-front stacking bin, 165 x 100 x 75 mm |
| Bricks per bin | 80 recommended, 100 is about the limit |
| Largest brick | 2x8. Pull out anything wider than two studs by hand |
| Conveyors | Three identical bought ones, 500 x 100 x 73 mm, 80 mm belt, 12 V |
| Printed parts | 14 pieces, 11 STL files, about 1,335 g of PETG, about 50 hours of printing |
| Printer | Bambu A1 mini (180 mm bed), 7 plates |
| Fixings | 2 mm foam tape, a printed wedge, two M6 wing bolts, cable ties |
| Emergency stop | Plug-in no-volt-release switch ahead of all three belts |
| Control | A PC with two USB webcams and three USB relays. **The belt control is not written yet** |

## Before you print or buy

- **Test the camera software first.** If it cannot name bricks on a moving belt, the machine is no use. See [docs/INTEGRATION.md](docs/INTEGRATION.md).
- **Measure a real conveyor and bin before printing, then print one side strip as a gauge.** All bought-part sizes come from shop listings, and some are guesses.
- Have someone qualified check the design before it is used.

## Documents

| File | What it holds |
|---|---|
| [docs/OPEN_ITEMS.md](docs/OPEN_ITEMS.md) | What is done, what is not, and what to do next |
| [docs/DECISIONS.md](docs/DECISIONS.md) | What was tried, what was dropped, and why |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | What the software must do, and how the machine meets its needs |
| [docs/BOM.md](docs/BOM.md) | What to buy and print |
| [docs/ASSEMBLY.md](docs/ASSEMBLY.md) | What to measure, then how to put it together |
| [docs/DFM.md](docs/DFM.md) | How each part prints and fits, what was fixed, and limits to keep |
| [docs/SIMULATION.md](docs/SIMULATION.md) | Test results, what they leave out, and how to rerun them |

## Files

| Folder | What it holds |
|---|---|
| `cad/` | The editable source, in Partdown, the text format of Claude's 3D Builds. `main.asm.txt` is the assembly |
| `export/two_belt_feeder.step` | The whole machine, for Fusion, Onshape, FreeCAD and so on |
| `export/stl/` | One STL for each printed shape, already lying on the bed |
| `export/3mf/` | Seven plates laid out for the A1 mini, with walls and infill set |
| `images/` | The whole machine, and what each webcam should see |
| `sim/` | The feed and bin-fill simulations and their results |

`cad/` is the source. If you change it, export the STEP, STL and 3MF files again, because nothing here regenerates them.
