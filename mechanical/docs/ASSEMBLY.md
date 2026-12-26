# Measuring and assembly

You need a ruler, scissors, wire strippers and a small screwdriver.

## Measure before you print

Every size below came from a shop listing or is a guess. If yours differs, change it in `cad/` and export again.

| Measure | Design value | If it differs, change |
|---|---|---|
| Conveyor's outside width | 100 mm. The clamping parts suit 98.4 to 102.4 mm | `saddle` in the hopper, strip and drop guard, and `seat` in the riser |
| Belt width | 80 mm, and at least 79 mm | `lane` in the hopper, strip and drop guard |
| Belt height above its base | 73 mm | `belt` in `main.asm.txt`. The stands follow it |
| Step from the belt down to the side plate's top (**a guess**) | 4 mm | `plate_drop` in the hopper, strip and drop guard |
| Side plates end level with the belt (**a guess**) | Yes | The end lip tapes onto them |
| Bin | 165 deep x 100 wide x 75 mm high | `length`, `width` and `high` in `bin.part.txt`. The stands follow the height |

Bins up to 76 mm high and 102 mm wide should suit. A taller bin makes the tall stands too big for the A1 mini.

## Put it together

1. **Slow belt.** Stick foam tape on the seats of both tall stands. Set one near each end, with the front one's lugs pointing toward the bins. Lower the conveyor in, motor at the far end. It should stick out 60 mm past the front stand's lugs.
2. **Fast belt.** Tape a short stand under each end. Slide the fast belt under the slow one until its first stand touches the tall stand's lugs. The slow belt should hang about 4 mm above it. Tape all four stands to the bench.
3. **Hopper.** Tape the inside of both skirts and leave the backing on. Lower it until its feet rest on the side plates, and check that the walls clear the belt by about 1 mm. Then peel and press.
4. **Guards and strips.** Hook the two tall guards on right at the drop. Put two strips before them on the slow belt, and two after them on the fast belt.
5. **End lip.** Tape its upright to the ends of the fast belt's side plates, with the slope pointing down and away. Leave about 1 mm to the belt. Turn the belt by hand to check that it never rubs.
6. **Webcam.** Clip it to the back guard's ledge. Point the lens straight down at the drop, about 20 cm above the fast belt. Focus by turning the lens.
7. **Bin belt.** Slide it across the end until it is about 1 mm from the lip, motor at the front. Tape it down.
8. **Bins.** Stick a barcode on each scooped front. Set one bin under the lip and the next behind it, touching. Keep them in number order. The place in front stays empty for the first full bin.
9. **Lamp.** Light the drop from the side, not straight down, to cut glare.

## Wiring outline

This is an outline, not a checked wiring plan. **Unplug everything first.** Only the 12 V side is touched. Never open a mains adapter.

1. Stick both relays down on foam tape, so their undersides touch nothing.
2. On the slow belt, cut **one** of the two wires between the speed control and the motor. Join both ends to a relay's COM and NO screws.
3. Do the same on the bin belt with the other relay.
4. Plug both relays and the webcam into the PC. The fast belt needs no wiring.

## First run

1. Run it empty for five minutes and check that nothing rubs.
2. Set the count to five, tip in ten bricks and watch one bin swap.
3. If the next bin stops off centre, change the bin belt's run time.

Keep fingers, hair and sleeves away from the belt ends while it runs.
