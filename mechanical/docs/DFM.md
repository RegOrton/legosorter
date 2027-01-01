# Design for manufacture review

Done on 1 January 2027 on the two-webcam design. It was done on screen and in a slicer. **Nothing has been printed.**

## What was found

| Part | Problem | What was done | State |
|---|---|---|---|
| Both camera arms | A brace ran against the back of the camera shelf and blocked every bolt and cable-tie hole. Neither webcam could have been fitted | The brace is now a thicker leg that stops below the shelf | Fixed |
| Seven of the nine STL files | They stood in their use position, not on the bed | All nine exported again, lying flat. The 3MF plates were never affected | Fixed |
| Both camera arms | Clamped through foam tape, which can creep and move the camera | The pad sits straight on the side plate, with no tape | Fixed on paper |
| Webcam bolt | 25 mm was too long. It would hit the bottom of a tripod thread before it gripped | Now 1/4-20 UNC x 16 mm | Fixed |
| Main camera arm | 177.7 x 176.7 mm on a 180 mm bed, with no room for a brim | Corners trimmed to 172.8 x 171 mm | Fixed. A 3 mm brim fits |
| Light bar | The arm's tip had nothing for the cable ties to loop through | Two slots added | Fixed |
| Drop guards | A 94 mm tall wall hung free | One 2 mm wall tied to both feet. The side that bricks touch did not change | Fixed |
| End lip | 98 mm tall on only 122 mm² of bed | Print it with a 5 mm brim | An instruction, not a shape change |
| Tall stands | 177 mm long on a 180 mm bed | Feet corners rounded | **Still tight.** No room for a brim |
| Hopper, strips and guards | The tape's backing is hard to peel once the part is on | Leave a folded end sticking out | An instruction |

## Part count

Still 12 pieces in 9 shapes. Merging was looked at and nothing was worth it. The guards must be a mirrored pair because their slope faces the camera, and the two arms hold different angles.

## Before and after

| | Before | After |
|---|---|---|
| PETG | 1,124 g | 1,082 g. Still two 1 kg spools |
| Print time for all pieces | 42.3 h | 40.8 h |
| Pieces that need supports | 0 | 0 |

Times are estimates from PrusaSlicer with assumed A1 mini speeds and no brims. The longest single print is the hopper, at 7.8 hours.

## What only real parts can settle

- **The conveyor.** Outside width (98.4 to 102.4 mm suits), the step from belt to side plate (guessed at 4 mm), whether the side plates end level with the belt, and whether a G-clamp can reach up inside them. If it can't, the camera arms need another fixing.
- **The webcam.** The lens is assumed to be 35 mm above its base. Its depth and tripod thread are also unknown.
- **A real print.** Warping on the tall stands and main arm, and whether the end lip stays on the bed.
- **The clamps' grip** against knocks and motor vibration.

**Print one side strip first.** It is the smallest piece that hooks over a conveyor, so it checks the sizes for about 35 g of plastic.

## Limits to keep if you change the design

- Bin height plus belt height must stay at or under 151 mm. It is 148 mm now. Above that the tall stands no longer fit the bed.
- Keep the underside of each camera shelf clear, so a bolt and ties can go through.
