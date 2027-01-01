# Measuring and assembly

You need a ruler, scissors, wire strippers, a small screwdriver and a printer for the labels.

## Measure before you print

Every size below came from a shop listing or is a guess. If yours differs, change it in `cad/` and export again.

| Measure | Design value | If it differs, change |
|---|---|---|
| Conveyor's outside width | 100 mm. The wedge and hooked parts suit 98.4 to 102.4 mm | `saddle` in the hopper, strip and drop guard, and `seat` in the riser |
| Belt width | 80 mm, and at least 79 mm | `lane` in the hopper, strip and drop guard |
| Belt height above its base | 73 mm | `belt` in `main.asm.txt`. The stands follow it |
| Step from the belt down to the side plate's top (**a guess**) | 4 mm | `plate_drop` in the hopper, strip, drop guard and camera arm |
| Side plates end level with the belt (**a guess**) | Yes | The end lip tapes onto them |
| Side plates 308 to 352 mm from the fast belt's end under the slow belt | Flat, with no screw heads | The camera cradle sits there. Move it, or file a hollow for the screw |
| Bin | 165 deep x 100 wide x 75 mm high | `length`, `width` and `high` in `bin.part.txt`. The stands follow the height |

Bins up to 76 mm high and 102 mm wide should suit. A taller bin makes the tall stands too big for the A1 mini.

## Print a gauge first

Print one side strip and hook it over a side plate with its tape in place. It should go on by hand, rest on its feet and leave about 1 mm under its inner wall. If it doesn't, fix the sizes before you print the rest.

## Put it together

1. **Slow belt.** Stick foam tape on the seats of both tall stands. Set one near each end, with the front one's lugs pointing toward the bins. Lower the conveyor in, motor at the far end. It should stick out 60 mm past the front stand's lugs.
2. **Camera cradle.** Slide an M6 nut into the slot in the end of each wall. Stand the cradle where the fast belt will go, slots toward the bins, its middle 330 mm from the end under the slow belt.
3. **Fast belt.** Tape a short stand under each end, and sit its middle in the cradle with **no tape there**, because foam would let the cameras creep. Slide the fast belt under the slow one until its first stand touches the tall stand's lugs. The slow belt should hang about 4 mm above it. Tape all four stands, the cradle and its two long heels to the bench.
4. **Wedge.** Push the conveyor against the cradle's straight front wall. Drop the wedge behind it, thin end down and flat side toward the conveyor, and press it down hard with both thumbs. Check it after a day.
5. **Hopper.** Tape the inside of both skirts. Leave the backing on, with a folded end sticking out below to pull. Do the same for the strips and guards. Lower it until its feet rest on the side plates, and check that the walls clear the belt by about 1 mm. Then peel and press.
6. **Guards and strips.** Put the two strips on the slow belt. Hook the two tall guards, a front and back pair, onto the fast belt right at the drop, with the ends that narrow the lane pointing toward the camera. Leave the rest of the fast belt bare, because anything tall beside it hides bricks from the camera.
7. **End lip.** Tape its upright to the ends of the fast belt's side plates, with the slope pointing down and away. Leave about 1 mm to the belt. Turn the belt by hand to check that it never rubs.
8. **Camera arms.** Lower the tall arm onto the cradle's front wall, so its tongue drops into the groove. Slide it against the side stop and tighten the wing bolt by hand. Hang the short arm on the back wall the same way. Neither should rock.
9. **Webcam and light.** Fix the webcam to the tilted shelf with a 16 mm long 1/4 inch bolt or cable ties, lens toward the belt. Tape and tie the light bar under the arm's tip, facing down. Focus on a brick on the belt. Both belt edges should show, with about 16 cm of belt across the picture.
10. **Second webcam.** Fix it to the short arm the same way. It looks back at you, 45 degrees up. Both belt edges should show. It has no light of its own.
11. **Bin belt.** Slide it across the end until it is about 1 mm from the lip, motor at the front. Tape it down.
12. **Bins.** Print the software's own labels at 70%, and stick one on each scooped front. Set one bin under the lip and the next behind it, touching. Keep them in number order. The place in front stays empty for the first full bin.

## Wiring outline

This is an outline, not a checked wiring plan. **Unplug everything first.** Only the 12 V side is cut. Never open a mains adapter or cut a mains lead.

1. Stick the three relays down on foam tape, so their undersides touch nothing.
2. On the slow belt, cut **one** of the two wires between the speed control and the motor. Join both ends to a relay's COM and NO screws.
3. Do the same on the fast belt and the bin belt, each with its own relay.
4. Plug the relays and light into a powered USB hub, and both webcams straight into the PC.
5. Plug the stop switch into the wall and a 4-way lead into the switch. Plug **only** the three belt adapters into that lead. The PC, hub and light go to another socket.
6. Put the switch at the front, where you can hit it without reaching over a belt.

## First run

1. **Test the stop first.** With no bricks loaded, start all three belts and press the red button. All three must stop, and stay stopped until you press green.
2. Run it empty for five minutes and check that nothing rubs.
3. Set up both webcams in the vision software and calibrate. The steps are in [INTEGRATION.md](INTEGRATION.md). Redo this if an arm, a webcam or the light is ever knocked.
4. Once the belt control is written, set the count to five, tip in ten bricks and watch one bin swap.
5. If the next bin stops off centre, change the bin belt's run time.

Keep fingers, hair and sleeves away from the belt ends while it runs.
