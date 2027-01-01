# Status and next steps

Last updated 1 January 2027, after the [manufacture review](DFM.md).

## Stop: do not print anything yet

Photos of the real conveyor, seen on 1 January 2027, show that **the one in `cad/` is drawn wrong**. The drawing has a flat side plate along each side, the full length. The real one has:

- grey brackets at each end only, which stand out from the sides
- a shallow aluminium rail between them, set further in
- small feet under the rail, and the motor underneath
- a toothed drive belt on the outside of one end

The hopper, strips, guards, stands, end lip and camera cradle all hook onto or rest against that side plate, so **none of them can be trusted to fit**. They need redrawing around a measured conveyor. The feed simulation is less affected, because it depends mostly on the belts, hopper and guard surfaces.

The photos are of the AliExpress listings in [BOM.md](BOM.md). The Amazon one has nearly the same description and is probably the same, but its photos have not been seen.

## Where things stand

| Item | State |
|---|---|
| Mechanical design | Suits the vision software, but **needs redrawing to fit the real conveyor** |
| Feed simulation | Rerun for the new layout, see [SIMULATION.md](SIMULATION.md) |
| Bin-fill simulation | Not rerun. The bin and end lip did not change |
| Vision software | Tracks several moving bricks, on its own branch. Not merged with this one |
| Belt control software | **Not written.** The list is in [INTEGRATION.md](INTEGRATION.md) |
| Physical build | Not started |
| Parts bought | None recorded |
| Conveyor and bin measurements | Not done. Sizes are from listings |

## Do these in order

1. **Buy one webcam and the light bar.** Prop the webcam 130 mm from a sheet of white card, 60 degrees up. Check that it focuses, that about 16 cm fills the width at 1280 x 720, and that the light does not flicker. Then try it from the other side, 45 degrees up, to see whether the shaded side is bright enough. If it all works, buy a second webcam the same.
2. **Buy one conveyor and a few bins.** Measure them against [ASSEMBLY.md](ASSEMBLY.md), and check that the side plates are flat where the camera cradle goes. AliExpress may be cheaper, see [BOM.md](BOM.md).
3. Update the sizes in `cad/`, export again, and print one side strip to check the fit. Then print the cradle, its wedge, both camera arms and a short stand.
4. Film mixed bricks on that one belt and run the vision software on it.
5. If it names them well enough, print the hopper and test the feed. Real friction is the biggest unknown there.
6. Buy the rest, then write the belt control.

## Decisions still open

- **Speed or overlap.** The camera meters about 80 bricks a minute, with 20 to 24% overlapping. The timer gives about 40, with 11 to 18%. The PRD allows 20%. Start with the camera and measure.
- **The bin belt.** On a 500 mm belt it fills two bins, then someone must take the full one off and add an empty, about every minute at full speed. A 1 metre conveyor should queue five or six. Leaving it out and swapping by hand also works, and is what the software expects today.

## Known risks

- **Round pieces can roll off.** With 1 in 6 pieces round, 7 of 608 fell off, 6 of them round. Some had already passed the camera, so they would be logged in a bin they never reached. Short strips after the picture might catch them. Not designed or tested.
- **Overlap.** The software cannot separate bricks that lie on top of each other.
- **The camera arms must not move.** Both hang on one cradle. If one takes a hard knock, check the picture and recalibrate. Check the wedge after a day's running.
- **The second camera sees the shaded side.** The only light is at the front. A second light at the back would probably put glare in the main picture.
- **The gain from a second camera is unproven.** It was only tested in simulation.
- **Friction, and a full hopper,** are untested with real bricks.
- **The tall stands barely fit an A1 mini.** They are 177 mm long on a 180 mm bed, with no room for a brim.
- **The emergency stop is untested.** Check it before loading bricks: all three belts must stop, and stay stopped until start is pressed.
- **Open belt ends.** Nothing guards the rollers. Keep fingers, hair and sleeves clear.
