"""On-demand synthetic damage transforms for artwork patches."""
from __future__ import annotations

import math
import random

from PIL import Image, ImageChops, ImageDraw, ImageEnhance


class Fading:
    """Reduce saturation and contrast globally without adding a tint.

    Pass a fixed severity or a (minimum, maximum) tuple in [0, 1]. Ranges
    are sampled uniformly with the caller's RNG. Severity zero preserves
    pixels exactly. At severity one the saturation and contrast factors
    reach 0.25 and 0.50, respectively.

    With return_mask=True, return a grayscale mask of the applied region
    alongside the damaged image. Positive severity marks the entire patch.
    """

    def __init__(self, severity: float | tuple[float, float], *, return_mask: bool = False):
        low, high = severity if isinstance(severity, tuple) else (severity, severity)
        if not 0 <= low <= high <= 1:
            raise ValueError("Fading severity must satisfy 0 <= minimum <= maximum <= 1")
        self.severity = severity
        self.return_mask = return_mask

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        severity = rng.uniform(*self.severity) if isinstance(self.severity, tuple) else self.severity
        retained_color = 1 - 0.75 * severity
        retained_contrast = 1 - 0.5 * severity
        faded = ImageEnhance.Color(clean).enhance(retained_color)
        damaged = ImageEnhance.Contrast(faded).enhance(retained_contrast)
        if self.return_mask:
            return damaged, Image.new("L", clean.size, 255 if severity else 0)
        return damaged


class _LocalizedDamage:
    _opaque = False

    def __init__(self, severity: float | tuple[float, float], *, return_mask: bool = False):
        low, high = severity if isinstance(severity, tuple) else (severity, severity)
        if not 0 <= low <= high <= 1:
            raise ValueError("Severity must satisfy 0 <= minimum <= maximum <= 1")
        self.severity = severity
        self.return_mask = return_mask

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        severity = rng.uniform(*self.severity) if isinstance(self.severity, tuple) else self.severity
        mask = Image.new("L", clean.size)
        damaged = clean.copy()
        if severity:
            self._draw_mask(mask, rng, severity)
            tone = Image.new("RGB", clean.size, self._tone).convert(clean.mode)
            fill = tone if self._opaque else Image.blend(clean, tone, 0.4 + 0.4 * severity)
            damaged.paste(fill, mask=mask)
        if self.return_mask:
            return damaged, mask
        return damaged


def _stroke(start, angle, length, segments, jitter, rng):
    """Return a polyline that advances along an axis with lateral jitter."""
    x, y = start
    dx, dy = math.cos(angle), math.sin(angle)
    points = [(round(x), round(y))]
    for step in range(1, segments + 1):
        distance = length * step / segments
        offset = rng.uniform(-jitter, jitter) * length
        points.append((
            round(x + dx * distance - dy * offset),
            round(y + dy * distance + dx * offset),
        ))
    return points


class Scratches(_LocalizedDamage):
    """Draw narrow, irregular light scuffs.

    Use a fixed severity or a uniformly sampled (minimum, maximum) in [0, 1].
    Higher severity adds longer, stronger strokes. Zero preserves every pixel.
    Set return_mask=True to inspect the binary applied region.
    """

    _tone = (236, 221, 196)

    def _draw_mask(self, mask, rng, severity):
        width, height = mask.size
        scale = min(mask.size)
        draw = ImageDraw.Draw(mask)
        for _ in range(1 + int(6 * severity)):
            start = (rng.uniform(0.2, 0.8) * (width - 1), rng.uniform(0.2, 0.8) * (height - 1))
            angle = rng.uniform(0, math.tau)
            length = scale * (0.10 + 0.26 * severity) * rng.uniform(0.65, 1)
            points = _stroke(start, angle, length, 4, 0.055, rng)
            draw.line(points, fill=255, width=max(1, round(scale / 128)))


class Cracks(_LocalizedDamage):
    """Draw dark, jagged fissures with branches connected to each main line.

    Use a fixed severity or a uniformly sampled (minimum, maximum) in [0, 1].
    Higher severity extends and darkens the fissures and adds branching.
    Zero preserves every pixel. Set return_mask=True for the binary footprint.
    """

    _tone = (30, 22, 19)

    def _draw_mask(self, mask, rng, severity):
        width, height = mask.size
        scale = min(mask.size)
        draw = ImageDraw.Draw(mask)
        angle = rng.uniform(0, math.tau)
        length = scale * (0.22 + 0.43 * severity)
        start = (
            (width - 1) * rng.uniform(0.4, 0.6) - math.cos(angle) * length / 2,
            (height - 1) * rng.uniform(0.4, 0.6) - math.sin(angle) * length / 2,
        )
        trunk = _stroke(start, angle, length, 8, 0.055, rng)
        draw.line(trunk, fill=255, width=max(1, round(scale / 96)))
        branch_count = 1 + int(4 * severity)
        for index, anchor in enumerate(rng.sample(trunk[1:-1], branch_count)):
            turn = rng.uniform(0.55, 1.25) * (-1 if index % 2 else 1)
            reach = length * rng.uniform(0.26, 0.48)
            branch = _stroke(anchor, angle + turn, reach, 4, 0.09, rng)
            draw.line(branch, fill=255)


class MissingPaint(_LocalizedDamage):
    """Cover irregular filled regions with a light ground color.

    Use a fixed severity or a uniformly sampled (minimum, maximum) in [0, 1].
    Higher severity adds more and larger regions. Zero preserves every pixel.
    Set return_mask=True to inspect the binary applied region.
    """

    _tone = (196, 174, 145)
    _opaque = True

    def _draw_mask(self, mask, rng, severity):
        width, height = mask.size
        scale = min(mask.size)
        draw = ImageDraw.Draw(mask)
        for _ in range(1 + int(5 * severity)):
            x = rng.uniform(0.15, 0.85) * (width - 1)
            y = rng.uniform(0.15, 0.85) * (height - 1)
            radius = scale * (0.03 + 0.12 * severity) * rng.uniform(0.7, 1)
            rotation = rng.uniform(0, math.tau)
            vertices = []
            for index in range(10):
                angle = rotation + index * math.tau / 10
                reach = radius * rng.uniform(0.45, 1)
                vertices.append((round(x + math.cos(angle) * reach), round(y + math.sin(angle) * reach)))
            draw.polygon(vertices, fill=255)


class DamageSequence:
    """Apply (effect class, severity) pairs in the listed order.

    Each effect accepts a fixed severity or a (minimum, maximum) tuple in
    [0, 1]. Every effect uses the caller's RNG, and an empty sequence leaves
    the patch unchanged. With return_mask=True, return the union of the
    applied regions as a grayscale mask. Positive fading covers the entire
    patch, and zero severity contributes no pixels.
    """

    def __init__(self, effects, *, return_mask: bool = False):
        self._effects = tuple(effect(severity, return_mask=return_mask) for effect, severity in effects)
        self.return_mask = return_mask

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        damaged = clean
        if self.return_mask:
            combined_mask = Image.new("L", clean.size)
            for effect in self._effects:
                damaged, mask = effect(damaged, rng)
                combined_mask = ImageChops.lighter(combined_mask, mask)
            return damaged, combined_mask

        for effect in self._effects:
            damaged = effect(damaged, rng)
        return damaged
