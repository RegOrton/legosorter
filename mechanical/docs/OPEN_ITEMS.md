# Status and next steps

Last updated 26 December 2026.

## Where things stand

| Item | State |
|---|---|
| Mechanical design | Done on screen, exported |
| Feed and bin-fill simulation | Done, see [SIMULATION.md](SIMULATION.md) |
| Physical build | Not started |
| Parts bought | None recorded |
| Conveyor and bin measurements | Not done. Sizes are from listings |
| Webcam test on real bricks | Not done |
| Control program | Not written |
| Wiring | Outline only, in [ASSEMBLY.md](ASSEMBLY.md) |

## Do these in order

1. **Buy the webcam only.** Clamp it over 100 mixed bricks and see how many the vision code names correctly. Include bricks on their side and dark grey ones.
2. If that works, **buy one conveyor and a few bins**. Measure them against the table in [ASSEMBLY.md](ASSEMBLY.md).
3. Update the sizes in `cad/`, export again, and print the hopper and one stand.
4. Run bricks through the hopper on that one belt. Real friction is the biggest unknown.
5. Buy the other conveyors, print the rest, then write the control program.

## Decisions still open

- **The bin belt.** On a 500 mm belt it fills two bins, then someone must take the full one off and add an empty. At 78 bricks a minute and 80 per bin, that is about every two minutes. Either:
  - use a 1 metre conveyor, which should queue five or six bins, or
  - leave the bin belt out and swap bins by hand.

Settled in PRD version 1.2: 80 bricks per bin with a limit of 100, a PC instead of a Raspberry Pi, and no reject path.

## Known risks

- **Overlap.** About 1 brick in 6 overlaps another at the camera. The software must cope with it.
- **Friction.** Grippier plastic cut the rate from 78 to 62 a minute in simulation.
- **A full hopper is untested.** The simulation used 80 bricks. The hopper holds about two litres.
- **Tall stands barely fit the printer.** They are 177 mm tall as assembled, on a 180 mm bed. A taller bin would need a different stand.
- **No emergency stop, and no relay on the fast belt.** The PRD needs both a physical and an on-screen stop that cut all motors. Design this before the belts are powered. See [INTEGRATION.md](INTEGRATION.md).
- **Open belt ends.** Nothing guards the rollers. Keep fingers, hair and sleeves clear.
- **Stuck bricks.** One stalled run is on record, with shorter drop guards. The program should beep if the drop stays blocked for 5 seconds.
