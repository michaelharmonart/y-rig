import re

from .models import AnimationSettings


def validate_name(name: str) -> str:
    name = name.strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"Invalid animation name: {name!r}")

    return name


def resolve_character_code(
    character: str,
    character_code: str | None = None,
) -> str:
    """Resolve a supplied character code or generate a fallback."""

    if character_code and character_code.strip():
        return validate_name(character_code).upper()

    cleaned_name = re.sub(
        r"[^A-Za-z0-9]",
        "",
        character,
    )

    if not cleaned_name:
        raise ValueError(
            f"Cannot generate character code for {character!r}"
        )

    return cleaned_name[:3].upper()


def resolve_base_name(
    shot_name: str,
    settings: AnimationSettings,
) -> str:
    if settings.override_name:
        return validate_name(settings.custom_name)

    return validate_name(shot_name)


def resolve_animation_name(
    base_name: str,
    suffix: str = "",
    *,
    character_code: str | None = None,
    instance: str | None = None,
) -> str:
    """Generate a unique, readable animation name."""

    parts = [validate_name(base_name)]

    if character_code:
        parts.append(validate_name(character_code).upper())

    if instance:
        parts.append(f"i{validate_name(instance)}")

    if suffix:
        parts.append(validate_name(suffix))

    return "_".join(parts)