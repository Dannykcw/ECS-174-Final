"""Properties the training pipeline relies on for every damage transform."""
from __future__ import annotations

import random

import pytest
from PIL import Image

from src.augmentation import (
    RECIPES,
    Cracks,
    DamageSequence,
    Fading,
    MissingPaint,
    Noise,
    Scratches,
    Stains,
    Yellowing,
    build,
)

EFFECTS = [Fading, Yellowing, Noise, Scratches, Cracks, MissingPaint, Stains]
LOCALIZED = [Scratches, Cracks, MissingPaint, Stains]
SIZE = (64, 48)


def patch(seed: int = 7) -> Image.Image:
    """A small patch with varied color, so saturation changes are visible."""
    rng = random.Random(seed)
    image = Image.new("RGB", SIZE)
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256))
                   for _ in range(SIZE[0] * SIZE[1])])
    return image


def pixels(image: Image.Image) -> list:
    return list(image.get_flattened_data())


@pytest.mark.parametrize("effect", EFFECTS)
def test_zero_severity_is_identity(effect):
    damaged, mask = effect(0.0, return_mask=True)(patch(), random.Random(0))
    assert pixels(damaged) == pixels(patch())
    assert mask.getbbox() is None


@pytest.mark.parametrize("effect", EFFECTS)
def test_same_seed_repeats(effect):
    transform = effect((0.2, 0.9), return_mask=True)
    first, first_mask = transform(patch(), random.Random(123))
    second, second_mask = transform(patch(), random.Random(123))
    assert pixels(first) == pixels(second)
    assert pixels(first_mask) == pixels(second_mask)


@pytest.mark.parametrize("effect", EFFECTS)
def test_different_seed_differs(effect):
    transform = effect((0.2, 0.9))
    first = transform(patch(), random.Random(1))
    second = transform(patch(), random.Random(2))
    assert pixels(first) != pixels(second)


@pytest.mark.parametrize("effect", EFFECTS)
def test_input_is_not_mutated(effect):
    clean = patch()
    effect(0.8, return_mask=True)(clean, random.Random(5))
    assert pixels(clean) == pixels(patch())


@pytest.mark.parametrize("effect", EFFECTS)
def test_output_shape_and_mask(effect):
    clean = patch()
    damaged, mask = effect(0.6, return_mask=True)(clean, random.Random(11))
    assert damaged.size == clean.size and damaged.mode == clean.mode
    assert mask.size == clean.size and mask.mode == "L"


@pytest.mark.parametrize("effect", EFFECTS)
def test_full_severity_changes_pixels(effect):
    damaged = effect(1.0)(patch(), random.Random(3))
    assert pixels(damaged) != pixels(patch())


@pytest.mark.parametrize("effect", EFFECTS)
def test_severity_range_is_validated(effect):
    with pytest.raises(ValueError):
        effect(1.5)
    with pytest.raises(ValueError):
        effect(-0.1)
    with pytest.raises(ValueError):
        effect((0.7, 0.2))


@pytest.mark.parametrize("effect", LOCALIZED)
def test_localized_damage_leaves_pixels_alone(effect):
    """A localized effect must not repaint the whole patch."""
    damaged = effect(0.4)(patch(), random.Random(9))
    untouched = sum(a == b for a, b in zip(pixels(damaged), pixels(patch()), strict=True))
    assert 0 < untouched < len(pixels(damaged))


@pytest.mark.parametrize("effect", [Scratches, Cracks, MissingPaint])
def test_feathering_softens_a_drawn_mask(effect):
    """The drawn masks are binary until feathered."""
    _, soft = effect(0.5, return_mask=True)(patch(), random.Random(4))
    _, hard = effect(0.5, return_mask=True, feather=0.0)(patch(), random.Random(4))
    assert set(pixels(hard)) <= {0, 255}
    assert sum(0 < v < 255 for v in pixels(soft)) > 0


def test_stain_coverage_fades_without_feathering():
    """Stains fade out radially, so its mask is soft before any blur."""
    _, mask = Stains(0.5, return_mask=True, feather=0.0)(patch(), random.Random(4))
    assert sum(0 < v < 255 for v in pixels(mask)) > 0


def test_feather_must_be_non_negative():
    with pytest.raises(ValueError):
        Cracks(0.5, feather=-0.1)


def test_sequence_mask_is_the_union_of_its_effects():
    effects = [(Cracks, 0.5), (MissingPaint, 0.5)]
    combined = DamageSequence(effects, return_mask=True)
    _, union = combined(patch(), random.Random(21))
    parts = []
    rng = random.Random(21)
    damaged = patch()
    for effect, severity in effects:
        damaged, mask = effect(severity, return_mask=True)(damaged, rng)
        parts.append(mask)
    expected = [max(values) for values in zip(*(pixels(mask) for mask in parts), strict=True)]
    assert pixels(union) == expected


def test_empty_sequence_is_identity():
    damaged, mask = DamageSequence([], return_mask=True)(patch(), random.Random(0))
    assert pixels(damaged) == pixels(patch())
    assert mask.getbbox() is None


def test_localized_mask_scope_excludes_global_effects():
    effects = [(Cracks, 0.5), (Fading, 0.8), (Yellowing, 0.8), (Noise, 0.5)]
    _, applied = DamageSequence(effects, return_mask=True)(patch(), random.Random(2))
    _, localized = DamageSequence(effects, return_mask=True,
                                  mask_scope="localized")(patch(), random.Random(2))
    assert set(pixels(applied)) == {255}
    assert 0 < sum(v > 0 for v in pixels(localized)) < len(pixels(localized))


def test_mask_scope_is_validated():
    with pytest.raises(ValueError):
        DamageSequence([], mask_scope="everything")


@pytest.mark.parametrize("recipe", sorted(RECIPES))
def test_recipes_build_and_damage(recipe):
    damaged, mask = build(recipe, return_mask=True)(patch(), random.Random(13))
    assert damaged.size == SIZE and damaged.mode == "RGB"
    assert pixels(damaged) != pixels(patch())
    assert mask.getbbox() is not None


def test_unknown_recipe_is_rejected():
    with pytest.raises(KeyError):
        build("sunfaded")
