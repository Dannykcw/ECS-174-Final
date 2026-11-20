"""On-demand synthetic damage transforms for artwork patches."""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter


class _Damage:
    """Shared severity handling.

    A severity is either a fixed value or a (minimum, maximum) tuple in
    [0, 1] that the caller's RNG samples uniformly. Zero severity must
    leave every pixel untouched, which the offline generator and the
    ablation recipes both rely on.
    """

    localized = False

    def __init__(self, severity: float | tuple[float, float], *, return_mask: bool = False):
        low, high = severity if isinstance(severity, tuple) else (severity, severity)
        if not 0 <= low <= high <= 1:
            raise ValueError("Severity must satisfy 0 <= minimum <= maximum <= 1")
        self.severity = severity
        self.return_mask = return_mask

    def _sample(self, rng: random.Random) -> float:
        return rng.uniform(*self.severity) if isinstance(self.severity, tuple) else self.severity

    def _whole_patch(self, clean: Image.Image, severity: float) -> Image.Image:
        return Image.new("L", clean.size, 255 if severity else 0)


class Fading(_Damage):
    """Reduce saturation and contrast globally without adding a tint.

    Pass a fixed severity or a (minimum, maximum) tuple in [0, 1]. Ranges
    are sampled uniformly with the caller's RNG. Severity zero preserves
    pixels exactly. At severity one the saturation and contrast factors
    reach 0.25 and 0.50, respectively.

    With return_mask=True, return a grayscale mask of the applied region
    alongside the damaged image. Positive severity marks the entire patch.
    """

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        severity = self._sample(rng)
        retained_color = 1 - 0.75 * severity
        retained_contrast = 1 - 0.5 * severity
        faded = ImageEnhance.Color(clean).enhance(retained_color)
        damaged = ImageEnhance.Contrast(faded).enhance(retained_contrast)
        if self.return_mask:
            return damaged, self._whole_patch(clean, severity)
        return damaged


class Yellowing(_Damage):
    """Tint the patch toward aged varnish and darken it slightly.

    Fading drains color without shifting hue, so this is its complementary
    global effect: old varnish both yellows and absorbs light. Pass a fixed
    severity or a (minimum, maximum) tuple in [0, 1]. Severity zero preserves
    pixels exactly. At severity one the varnish tone contributes 35% of every
    pixel and brightness falls to 0.85.

    With return_mask=True, return a grayscale mask alongside the damaged
    image. Positive severity marks the entire patch.
    """

    _tone = (214, 168, 88)

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        severity = self._sample(rng)
        varnish = Image.new("RGB", clean.size, self._tone).convert(clean.mode)
        tinted = Image.blend(clean, varnish, 0.35 * severity)
        damaged = ImageEnhance.Brightness(tinted).enhance(1 - 0.15 * severity)
        if self.return_mask:
            return damaged, self._whole_patch(clean, severity)
        return damaged


class Noise(_Damage):
    """Add zero-mean gaussian grain, as a scan of an aged print would.

    Pass a fixed severity or a (minimum, maximum) tuple in [0, 1]. The
    standard deviation runs from 2 to 26 of the 255 levels across that
    range. Severity zero preserves pixels exactly. Samples are clipped, so
    highlights and shadows pick up less grain than midtones.

    With return_mask=True, return a grayscale mask alongside the damaged
    image. Positive severity marks the entire patch.
    """

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        severity = self._sample(rng)
        if severity:
            source = np.asarray(clean.convert("RGB"), dtype=np.float32)
            spread = 255 * (0.008 + 0.094 * severity)
            grain = np.random.default_rng(rng.getrandbits(64)).normal(0.0, spread, source.shape)
            noisy = np.clip(source + grain, 0, 255).astype(np.uint8)
            damaged = Image.fromarray(noisy, mode="RGB").convert(clean.mode)
        else:
            damaged = clean.copy()
        if self.return_mask:
            return damaged, self._whole_patch(clean, severity)
        return damaged


class _LocalizedDamage(_Damage):
    """Paste a tone through a drawn mask covering part of the patch.

    Subclasses draw into the mask and set _tone. _opaque replaces the
    covered pixels outright instead of blending with them. _feather is a
    gaussian blur radius as a fraction of the patch's shorter side, applied
    to the mask so the damage does not end on a hard pixel boundary; pass
    feather= to override it per instance.
    """

    localized = True
    _opaque = False
    _feather = 0.0
    _tone: tuple[int, int, int]

    def _draw_mask(self, mask: Image.Image, rng: random.Random, severity: float) -> None:
        """Paint the damaged region into the mask with 255 for full coverage."""
        raise NotImplementedError

    def __init__(self, severity: float | tuple[float, float], *, return_mask: bool = False,
                 feather: float | None = None):
        super().__init__(severity, return_mask=return_mask)
        if feather is not None and feather < 0:
            raise ValueError("feather must be a non-negative fraction of the patch's shorter side")
        self.feather = self._feather if feather is None else feather

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        severity = self._sample(rng)
        mask = Image.new("L", clean.size)
        damaged = clean.copy()
        if severity:
            self._draw_mask(mask, rng, severity)
            if self.feather:
                mask = mask.filter(ImageFilter.GaussianBlur(self.feather * min(clean.size)))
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


def _blotch(size, rng):
    """Return a round, lobed patch of coverage that fades out toward its rim."""
    size = max(round(size), 3)
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    angle = np.arctan2(y, x)
    rim = np.full_like(angle, 0.72)
    for harmonic in (2, 3, 5):
        rim += rng.uniform(0.04, 0.12) * np.cos(harmonic * angle + rng.uniform(0, math.tau))
    coverage = np.clip(1.0 - np.hypot(x, y) / rim, 0.0, 1.0) ** 1.6
    return Image.fromarray((coverage * 255).astype(np.uint8), mode="L")


class Scratches(_LocalizedDamage):
    """Draw narrow, irregular light scuffs.

    Use a fixed severity or a uniformly sampled (minimum, maximum) in [0, 1].
    Higher severity adds longer, stronger strokes. Zero preserves every pixel.
    Set return_mask=True to inspect the applied region.
    """

    _tone = (236, 221, 196)
    _feather = 0.003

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
    Zero preserves every pixel. Set return_mask=True for the applied footprint.
    """

    _tone = (30, 22, 19)
    _feather = 0.003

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
    Set return_mask=True to inspect the applied region.
    """

    _tone = (196, 174, 145)
    _opaque = True
    _feather = 0.006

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


class Stains(_LocalizedDamage):
    """Soak brown blotches into the patch, as foxing or water damage would.

    Use a fixed severity or a uniformly sampled (minimum, maximum) in [0, 1].
    Higher severity adds more and larger blotches. Each blotch fades out
    radially, so this mask is continuous where the drawn ones are nearly
    binary. Zero preserves every pixel.
    """

    _tone = (123, 89, 51)
    _feather = 0.004

    def _draw_mask(self, mask, rng, severity):
        width, height = mask.size
        scale = min(mask.size)
        for _ in range(1 + int(4 * severity)):
            radius = scale * (0.06 + 0.16 * severity) * rng.uniform(0.6, 1)
            blotch = _blotch(radius * 2, rng)
            left = round(rng.uniform(0.1, 0.9) * (width - 1) - radius)
            top = round(rng.uniform(0.1, 0.9) * (height - 1) - radius)
            box = (left, top, left + blotch.width, top + blotch.height)
            # Overlapping blotches merge at their strongest coverage rather
            # than compounding; crop() zero-pads where a blotch runs off-patch.
            mask.paste(ImageChops.lighter(mask.crop(box), blotch), box)


class DamageSequence:
    """Apply (effect class, severity) pairs in the listed order.

    Each effect accepts a fixed severity or a (minimum, maximum) tuple in
    [0, 1]. Every effect uses the caller's RNG, and an empty sequence leaves
    the patch unchanged. With return_mask=True, return the union of the
    applied regions as a grayscale mask, and zero severity contributes no
    pixels.

    Global effects such as Fading, Yellowing and Noise apply to every pixel,
    so a positive severity on any of them fills the whole union mask. Pass
    mask_scope='localized' for a mask of only the effects that cover part of
    the patch, which is what an inpainting-style loss needs.
    """

    def __init__(self, effects, *, return_mask: bool = False, mask_scope: str = "applied"):
        if mask_scope not in {"applied", "localized"}:
            raise ValueError("mask_scope must be applied or localized")
        self._effects = tuple(effect(severity, return_mask=return_mask) for effect, severity in effects)
        self.return_mask = return_mask
        self.mask_scope = mask_scope

    def __call__(self, clean: Image.Image, rng: random.Random) -> Image.Image | tuple[Image.Image, Image.Image]:
        damaged = clean
        if self.return_mask:
            combined_mask = Image.new("L", clean.size)
            for effect in self._effects:
                damaged, mask = effect(damaged, rng)
                if self.mask_scope == "applied" or effect.localized:
                    combined_mask = ImageChops.lighter(combined_mask, mask)
            return damaged, combined_mask

        for effect in self._effects:
            damaged = effect(damaged, rng)
        return damaged


# Named severity presets. The order within a recipe follows the physical
# order of the damage: paint is lost and cracks open first, varnish yellows
# over whatever is left, and the scan adds its grain last. The single-effect
# recipes exist for the ablation table.
RECIPES: dict[str, tuple[tuple[type[_Damage], float | tuple[float, float]], ...]] = {
    "light": (
        (Cracks, (0.05, 0.2)),
        (Scratches, (0.1, 0.3)),
        (Fading, (0.1, 0.3)),
        (Yellowing, (0.1, 0.25)),
        (Noise, (0.05, 0.2)),
    ),
    "medium": (
        (MissingPaint, (0.1, 0.3)),
        (Cracks, (0.2, 0.5)),
        (Scratches, (0.2, 0.5)),
        (Stains, (0.1, 0.4)),
        (Fading, (0.25, 0.55)),
        (Yellowing, (0.2, 0.5)),
        (Noise, (0.1, 0.35)),
    ),
    "heavy": (
        (MissingPaint, (0.35, 0.7)),
        (Cracks, (0.5, 0.9)),
        (Scratches, (0.4, 0.8)),
        (Stains, (0.35, 0.75)),
        (Fading, (0.5, 0.85)),
        (Yellowing, (0.4, 0.8)),
        (Noise, (0.25, 0.6)),
    ),
    "cracks": ((Cracks, (0.2, 0.8)),),
    "scratches": ((Scratches, (0.2, 0.8)),),
    "missing_paint": ((MissingPaint, (0.2, 0.7)),),
    "stains": ((Stains, (0.2, 0.7)),),
    "fading": ((Fading, (0.2, 0.8)),),
    "yellowing": ((Yellowing, (0.2, 0.8)),),
    "noise": ((Noise, (0.15, 0.6)),),
}


def build(recipe: str, *, return_mask: bool = False, mask_scope: str = "applied") -> DamageSequence:
    """Return the named recipe from RECIPES as a DamageSequence."""
    if recipe not in RECIPES:
        raise KeyError(f"Unknown damage recipe {recipe!r}. Available: {sorted(RECIPES)}")
    return DamageSequence(RECIPES[recipe], return_mask=return_mask, mask_scope=mask_scope)
