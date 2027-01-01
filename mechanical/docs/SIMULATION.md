# Simulation results

Physics simulations in MuJoCo. **They are estimates, not proof.** Nothing has been tried with real bricks.

## Feed

Rerun on 1 January 2027 for the camera downstream of the drop. Four 2-minute runs for each row, starting with 80 bricks in the hopper. Friction is brick on plastic.

"Camera" stops the slow belt when a brick is in the first 40 mm of the picture, and restarts it after 0.4 s clear. "Timer" runs it for 0.3 s and stops it for 0.8 s.

| Metering | Friction | Bricks a minute | Each run | Overlapping | More than 30% hidden | Fell off | Longest gap |
|---|---|---|---|---|---|---|---|
| **Camera** | 0.4 | **84** | 105, 67, 101, 61 | 22% | 6.6% | 4 of 620 | 7.1 s |
| Camera | 0.5 | 80 | 71, 94, 83, 70 | 24% | 4.7% | 1 of 592 | 8.3 s |
| Timer | 0.4 | 43 | 53, 52, 29, 37 | 18% | 4.3% | 2 of 318 | 22.2 s |
| Timer | 0.5 | 34 | 50, 32, 27, 25 | 11% | 1.3% | 0 of 260 | 21.2 s |
| Camera, 1 in 6 pieces round | 0.4 | 82 | 83, 95, 101, 50 | 20% | 5.5% | 7 of 608, 6 of them round | 8.9 s |

Runs vary a lot, so treat a difference of a few bricks or a few percent as noise. Other guard shapes that were tried are in `feed_tried.txt`.

## Camera arms

Stress tests in the design file, all estimates. "Factor" is how many times the load the part should take before it breaks.

| Test | Load | Result | Needed |
|---|---|---|---|
| Main arm, sag after a year at 35 °C | Webcam 1.5 N, light 1 N | 0.51 mm, factor 19.5 | 1.5 mm, factor 3 |
| Second arm, sag after a year at 35 °C | Webcam 1.5 N | 0.24 mm, factor 25.7 | 1.5 mm, factor 3 |
| Main arm, knocked sideways | 30 N at the light | Factor 2.1. Flexes 5.2 mm | Factor 2 |
| Second arm, knocked sideways | 30 N | Factor 2.6 | Factor 2 |
| Cradle, same knock plus the wedge | 30 N | Factor 2.45 | Factor 2 |

The knock results are close to the limit. **If the layers bond badly, the main arm (0.73) and the cradle (0.82) would break.** The tests leave out motor vibration and an arm slipping on its bolt.

## Bin filling

From 26 December 2026. Not rerun, because the bin and end lip have not changed.

Three runs for each row, bricks dropped one at a time into the 1 litre bin.

| Setup | Landed properly | Heaped above the rim | On the bench |
|---|---|---|---|
| 100 bricks, bin centred | 294 of 300 | 5 | 1 |
| 100 bricks, bin 15 mm off centre | 288 of 300 | 10 | 2 |
| **80 bricks, bin centred** | **239 of 240** | 0 | 1 |

## What the simulations leave out

- **Real friction, static and dust.** This matters most. Test it first.
- **Real brick shapes.** Bricks are plain blocks with a raised top. Apart from one row with plain cylinders, there are no wheels, slopes, Technic parts or minifigures.
- **Clipped-together bricks.** They would go through as one.
- **Wide pieces.** Nothing wider than two studs or longer than eight was included.
- **A full hopper.** 80 bricks is far less than it holds.
- **The camera software.** The simulation knows where every brick is. The real software will miss some.
- **Vibration and belt wander.**

## Run them again

```bash
pip install mujoco numpy shapely
cd mechanical/sim
python run_feed.py    # the feed table
python bin_fill.py    # the bin table
```

Both take several minutes. They write to the screen. The saved output is in `feed_results.txt` and `bin_results.txt`.

`feed_model.py` holds the model. Its settings are in the dictionary `D` near the top, and `run_feed.py` overrides some of them. The machine's sizes are typed into the scripts, so **a change in `cad/` does not reach the simulation by itself**.

`camera_view.py` drew both pictures of what the webcams see, and measured the figures in `camera_view.txt`. It needs a mesh export of the design named `d.json` beside it, which is not in the repo, so it will not run as it stands.
