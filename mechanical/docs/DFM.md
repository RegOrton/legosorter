# Design for manufacture review

Done on 1 January 2027 on the two-webcam design, then updated when a cradle replaced the G-clamps. It was done on screen and in a slicer. **Nothing has been printed.**

## What was found

| Part | Problem | What was done | State |
|---|---|---|---|
| Both camera arms | A brace ran against the back of the camera shelf and blocked every bolt and cable-tie hole. Neither webcam could have been fitted | The brace is now a thicker leg that stops below the shelf | Fixed |
| Seven of the nine STL files | They stood in their use position, not on the bed | All nine exported again, lying flat. The 3MF plates were never affected | Fixed |
| Both camera arms | Clamped through foam tape, which can creep and move the camera | The arms now hang on a printed cradle, with no tape and no clamps | Fixed on paper |
| Webcam bolt | 25 mm was too long. It would hit the bottom of a tripod thread before it gripped | Now 1/4-20 UNC x 16 mm | Fixed |
| Main camera arm | 177.7 x 176.7 mm on a 180 mm bed, with no room for a brim | Now 170.4 x 168.9 mm | Fixed. A brim of about 4 mm fits |
| Light bar | The arm's tip had nothing for the cable ties to loop through | Two slots added | Fixed |
| Drop guards | A 94 mm tall wall hung free | One 2 mm wall tied to both feet. The side that bricks touch did not change | Fixed |
| End lip | 98 mm tall on only 122 mm² of bed | Print it with a 5 mm brim | An instruction, not a shape change |
| Tall stands | 177 mm long on a 180 mm bed | Feet corners rounded | **Still tight.** No room for a brim |
| Hopper, strips and guards | The tape's backing is hard to peel once the part is on | Leave a folded end sticking out | An instruction |

## Part count

14 pieces in 11 shapes. The cradle and its wedge added two. Merging was looked at and nothing was worth it. The guards must be a mirrored pair because their slope faces the camera, and the two arms hold different angles.

## Before and after

| | Before the review | After it | With the cradle |
|---|---|---|---|
| PETG | 1,124 g | 1,082 g | 1,335 g. Still two 1 kg spools |
| Print time for all pieces | 42.3 h | 40.8 h | 50.0 h |
| Pieces that need supports | 0 | 0 | 0 |

Times are estimates from PrusaSlicer with assumed A1 mini speeds and no brims. The longest single print is the hopper, at 7.8 hours.

## What only real parts can settle

- **The conveyor.** Outside width (98.4 to 102.4 mm suits), the step from belt to side plate (guessed at 4 mm), whether the side plates end level with the belt, and whether they are flat where the cradle goes, 308 to 352 mm from the fast belt's end under the slow belt. A screw head there would stop it fitting.
- **The webcam.** The lens is assumed to be 35 mm above its base. Its depth and tripod thread are also unknown.
- **A real print.** Warping on the tall stands and main arm, and whether the end lip stays on the bed.
- **The cradle.** Whether its wedge loosens with vibration, and whether a hard knock shifts an arm on its bolt. By a rough hand estimate that could start around 20 N.
- **Print quality.** With poor bonding between layers, the main arm and the cradle would break in the 30 N knock test. Print them dry and hot enough, with the settings in the 3MF.

**Print one side strip first.** It is the smallest piece that hooks over a conveyor, so it checks the sizes for about 35 g of plastic.

## Limits to keep if you change the design

- Bin height plus belt height must stay at or under 151 mm. It is 148 mm now. Above that the tall stands no longer fit the bed.
- The `wall` sizes in both camera arms must match the cradle's outer walls.
- Keep the underside of each camera shelf clear, so a bolt and ties can go through.
