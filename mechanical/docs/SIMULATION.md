# Simulation results

Physics simulations in MuJoCo. **They are estimates, not proof.** Nothing has been tried with real bricks.

## Feed

Four 2-minute runs for each row, starting with 80 bricks in the hopper. Friction is brick on plastic.

| Setup | Bricks a minute | Each run | Overlapping | More than 30% hidden | Escaped | Longest gap |
|---|---|---|---|---|---|---|
| **95 mm guards, friction 0.4 (the design)** | **78** | 89, 87, 82, 55 | 16% | 4.9% | 0 | 8.5 s |
| 95 mm guards, friction 0.5 | 62 | 65, 67, 58, 56 | 17% | 3.0% | 1 | 7.5 s |
| 60 mm guards, friction 0.4 | 51 | 85, 0, 61, 57 | 22% | 5.9% | 2 | 105.7 s |
| 130 mm guards, friction 0.4 | 78 | 95, 77, 80, 62 | 17% | 4.7% | 1 | 7.9 s |

With 60 mm guards, one run stalled almost from the start. That is why the guards are 95 mm.

## Bin filling

Three runs for each row, bricks dropped one at a time into the 1 litre bin.

| Setup | Landed properly | Heaped above the rim | On the bench |
|---|---|---|---|
| 100 bricks, bin centred | 294 of 300 | 5 | 1 |
| 100 bricks, bin 15 mm off centre | 288 of 300 | 10 | 2 |
| **80 bricks, bin centred** | **239 of 240** | 0 | 1 |

## What the simulations leave out

- **Real friction, static and dust.** This matters most. Test it first.
- **Real brick shapes.** Bricks are plain blocks with a raised top. There are no wheels, slopes, Technic parts or minifigures.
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
