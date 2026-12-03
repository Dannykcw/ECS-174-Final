"""Assemble the report figure from the saved 224px benchmark panels."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

PATCHES = ('0004', '1062')
PANELS = (
    ('damaged', 'Damaged input'),
    ('artgan', 'ArtGAN (2021)'),
    ('unet-v2', 'PRM v2 ungated'),
    ('clean', 'Clean reference'),
)
SIZE, GAP, ROW_LABEL, HEADER = 224, 8, 58, 27


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    panel_stride = SIZE + GAP
    figure = Image.new(
        'RGB',
        (ROW_LABEL + len(PANELS) * panel_stride - GAP, HEADER + len(PATCHES) * panel_stride - GAP),
        'white',
    )
    draw = ImageDraw.Draw(figure)
    for col, (name, title) in enumerate(PANELS):
        x = ROW_LABEL + col * panel_stride
        draw.text((x + SIZE // 2, HEADER // 2), title, fill='black', anchor='mm', font_size=17)
        for row, patch in enumerate(PATCHES):
            y = HEADER + row * panel_stride
            if col == 0:
                draw.text((ROW_LABEL // 2, y + SIZE // 2), patch, fill='black', anchor='mm', font_size=17)
            source = args.gallery / f'{patch}-{name}.png'
            with Image.open(source) as panel:
                if panel.size != (SIZE, SIZE) or panel.mode != 'RGB':
                    raise ValueError(f'{source}: expected {SIZE} × {SIZE} RGB')
                figure.paste(panel, (x, y))
    with args.output.open('xb') as stream:
        figure.save(stream, format='PNG')


if __name__ == '__main__':
    main()
