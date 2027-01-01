# Parts list

Listings were found in search results on 26 December 2026 and 1 January 2027. The pages themselves could not be opened, so **check the price, stock and sizes before you buy**. Nothing has been ordered or tested.

## Bought

| Part | Qty | Listing | Price seen |
|---|---|---|---|
| Desktop conveyor, 10 x 50 cm, white belt, 12 V, adjustable speed | 3 (2 without the bin belt) | [Amazon UK B0DY17CQ5Y](https://www.amazon.co.uk/dp/B0DY17CQ5Y) | £98.33 each |
| Webcam, Papalook PA452, 1080p, manual focus, listed as 65 degrees | 2. **Buy one and test it first** | [Amazon UK B07MSGG15N](https://www.amazon.co.uk/PAPALOOK-PA452-Microphone-Recording-Compatible/dp/B07MSGG15N) | Not seen |
| USB light bar, MASUNN, 35 cm, 5 W, rigid | 1 | [Amazon UK B077QK4S28](https://www.amazon.co.uk/MASUNN-SMD5630-24LEDs-Rigid-Switch/dp/B077QK4S28) | Not seen |
| Emergency stop: no-volt-release switch with UK plug and socket | 1 | [Amazon UK B0HKJNND82](https://www.amazon.co.uk/dp/B0HKJNND82) | Not seen |
| USB relay, 1 channel, pack of 2 | 2 packs, one relay spare | [Amazon UK B081JNLWVG](https://www.amazon.co.uk/dp/B081JNLWVG) | £9.99 |
| Open-front stacking bin, 1 litre, 165 x 100 x 75 mm | 100 to 125 | [Solent Plastics XL2ECO](https://www.solentplastics.co.uk/1-ltr-eco-grey-small-parts-component-picking-bin) | £1.20 each |
| The same size of bin, pack of 20 | | [Amazon UK B09T3GZYF1](https://www.amazon.co.uk/dp/B09T3GZYF1) | £32.95 a pack |
| Plain sticky labels or label sheets, for the software's own labels at 63 x 35 mm | 1 a bin | Any | |
| Double-sided foam tape, 2 mm thick, about 15 mm wide | 5 m | Any | |
| Two-core wire, 0.5 mm² | 3 m | Any | |
| USB cables for the relays, usually the square printer kind | 3 | Any | |
| M6 x 20 mm wing bolt | 2 | Any | |
| M6 hex nut | 2 | Any | |
| 4-way mains lead, UK | 1 | Any | |
| USB hub, 4 ports or more, with its own power supply | 1 | Any | |
| Cable ties, 300 mm | 10 | Any | |
| 1/4 inch bolt (1/4-20 UNC), **16 mm** long, with washer, if the webcams have a tripod thread | 2 | Any | |

**No longer needed:** the gooseneck webcam (B0DKXKN8LK), which would not hold still enough, and the pre-numbered barcode labels (B0783HVBB1), which the software does not use. The G-clamps are gone too.

### Cheaper conveyors

Seen in search results on 1 January 2027. AliExpress pages could not be opened, so there are no direct links.

| Search AliExpress for | Price seen | Note |
|---|---|---|
| 10x50CM DIY Elevator Model Friction Experimental Device Mini Electric Desktop Conveyor Belt 0-116RPM White | $61 to $68 | Looks like the same conveyor. Only 1 sold |
| 10x30cm 10x40cm 10x50cm Desktop Conveyor Belt Adjustable Speed | From $40.45 | Probably the 30 cm price |

- UK VAT is normally added at checkout on orders up to £135. Order one at a time to stay under that.
- Postage was not seen, and returns would be harder.
- Lookalikes are listed as 70 mm or 73 mm high. Ask the seller, and do not mix them unless they measure the same.

### What to check on the conveyor

- The belt is about 80 mm wide, and the whole unit about 100 mm wide.
- It has a speed control, and the motor wires can be reached. Each belt needs one low-voltage wire cut for a relay.
- It comes with a UK plug, or a 12 V adapter you can swap.
- All of them are the same model.
- The belt is white or light. Dark bricks may not show up on a black one.

### What to check on the webcam, light and stop

- **Webcam:** it gives 1280 x 720, focuses at 130 mm, and sees about 60 degrees from left to right. A listed 65 degrees may be corner to corner.
- **Two webcams at once:** both run together at 1280 x 720 on your PC. Plug them straight into the PC, not a hub.
- **Light bar:** it does not flicker on camera. If it does, use another.
- **Stop switch:** it has a UK socket as well as a plug, and does not restart when power returns.

## Printed

PETG, 14 pieces, about 1,335 g in all, so buy two 1 kg spools. Walls and infill are set in the 3MF files.

| Part | Qty | STL |
|---|---|---|
| Hopper | 1 | `hopper.stl` |
| Side strip, for the slow belt | 2 | `side_strip.stl` |
| Drop guards, a mirrored pair | 1 of each | `drop_guard_front.stl`, `drop_guard_back.stl` |
| Camera arm, for the main webcam and light | 1 | `camera_arm.stl` |
| Second camera arm | 1 | `side_arm.stl` |
| Camera cradle, which holds both arms | 1 | `camera_cradle.stl` |
| Wedge for the cradle | 1 | `cradle_wedge.stl` |
| Tall stand, for the slow belt | 2 | `tall_stand.stl` |
| Short stand, for the fast belt | 2 | `short_stand.stl` |
| End lip | 1 | `end_lip.stl` |

`export/3mf/` has all 14 pieces on seven A1 mini plates.

- No piece should need supports the way they are laid out.
- The end lip prints standing on its narrow end, so use a 5 mm brim.
- The tall stands only just fit the bed, so leave the brim off them. The main camera arm has room for about 4 mm at most.
- Print one side strip first, to check the sizes. See [ASSEMBLY.md](ASSEMBLY.md).
