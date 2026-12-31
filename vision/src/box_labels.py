"""
Barcode labels for the boxes.

The code is an EAN-8, which every barcode scanner reads. It starts with 2, a range kept free for use within
a shop, so it is no product's code. Then come the number of the box in six digits and a check digit.
"""

LEFT = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
MAX_BOX = 999999

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Box labels</title>
<style>
@page {{ margin: 10mm }}
body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; color: #000; background: #fff }}
header {{ padding: 5mm }}
button {{ font: inherit; font-weight: bold; padding: 2mm 5mm }}
main {{ display: grid; grid-template-columns: repeat(auto-fill, 90mm); justify-content: center }}
section {{ box-sizing: border-box; width: 90mm; height: 50mm; border: 0.2mm dashed #999; display: flex; flex-direction: column;
          align-items: center; justify-content: center; break-inside: avoid }}
h2 {{ margin: 0 0 2mm; font-size: 11mm; line-height: 1 }}
p {{ margin: 1mm 0 0; font-size: 3.5mm; letter-spacing: 1mm }}
@media print {{ header {{ display: none }} }}
</style>
</head>
<body>
<header><button onclick="print()">Print</button> Print at 100%, cut along the lines, and stick one on the front of each box.</header>
<main>{labels}</main>
</body>
</html>"""


def _check_digit(digits):
    return -sum(int(d) * (3 if i % 2 == 0 else 1) for i, d in enumerate(digits)) % 10


def code_of(box):
    """The eight digits on a box."""
    if not 1 <= box <= MAX_BOX:
        raise ValueError(f"Boxes are numbered 1 to {MAX_BOX}")
    digits = f"2{box:06d}"
    return f"{digits}{_check_digit(digits)}"


def box_of(code):
    """The number of the box that a code is on, or None if it is not one of these labels."""
    code = code.strip()
    if len(code) != 8 or not (code.isascii() and code.isdigit()) or code[0] != "2" or _check_digit(code[:7]) != int(code[7]):
        return None
    return int(code[1:7]) or None


def bars(code):
    """The barcode as 67 stripes: '1' is black."""
    right = [stripes.translate(str.maketrans("01", "10")) for stripes in LEFT]
    return "101" + "".join(LEFT[int(d)] for d in code[:4]) + "01010" + "".join(right[int(d)] for d in code[4:]) + "101"


def _label(box):
    code = code_of(box)
    stripes = "".join(f'<rect x="{i + 7}" width="1.02" height="30"/>' for i, bar in enumerate(bars(code)) if bar == "1")
    # 81 stripes with the white space that scanners need on both sides, 0.7 mm each
    return (f'<section><h2>Box {box}</h2><svg viewBox="0 0 81 30" width="56.7mm" height="21mm" shape-rendering="crispEdges" '
            f'role="img" aria-label="Barcode {code}">{stripes}</svg><p>{code}</p></section>')


def sheet(boxes):
    """A page with a label for each box, to be printed from the browser."""
    return PAGE.format(labels="".join(_label(box) for box in boxes))
