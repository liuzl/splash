"""The request fields every API reads alike.
Standard library only: the launcher imports it before .venv exists."""

import hashlib

from . import protocol as wire
from .errors import APIError
from .metrics import is_finite_number

_PRIORITIES = {priority.name.lower(): priority for priority in wire.RequestPriority}

# Every dialect hands these to Chat, so that a bad value gets the same 400 everywhere.
CHAT_GENERATION_FIELDS = (
    *wire.SAMPLING_FIELDS,
    "logit_bias",
    "ignore_eos",
    "seed",
    "priority",
    "cache_salt",
    "steering",
)


MIN_FLOAT32_SUBNORMAL = float.fromhex("0x1p-149")
FLOAT32_MAX = float.fromhex("0x1.fffffep127")
# Each number's default, the values the engine accepts and how a 400 names them. A
# nonzero top_p or repetition_penalty must not round to zero in the engine's float32.
SAMPLING_NUMBERS = {
    "temperature": (
        1.0,
        lambda value: 0 <= value <= 2,
        "a number in [0, 2]",
    ),
    "top_p": (
        1.0,
        lambda value: MIN_FLOAT32_SUBNORMAL <= value <= 1,
        "a number in (0, 1]",
    ),
    "presence_penalty": (0.0, lambda value: -2 <= value <= 2, "a number in [-2, 2]"),
    "frequency_penalty": (0.0, lambda value: -2 <= value <= 2, "a number in [-2, 2]"),
    "repetition_penalty": (
        1.0,
        lambda value: MIN_FLOAT32_SUBNORMAL <= value <= FLOAT32_MAX,
        "a positive number",
    ),
    "min_p": (0.0, lambda value: 0 <= value <= 1, "a number in [0, 1]"),
}
assert set(SAMPLING_NUMBERS) | {"top_k"} == set(wire.SAMPLING_FIELDS)


def sampling_refusal(name, value):
    """Why `value` is refused for the sampling option `name`, or None."""
    if name == "top_k":
        if isinstance(value, int) and not isinstance(value, bool) and value >= -1:
            return None
        return "top_k must be 0 or -1 (disabled) or a positive integer"
    _, accepts, requirement = SAMPLING_NUMBERS[name]
    if is_finite_number(value) and accepts(value):
        return None
    return f"{name} must be {requirement}"


def generation(body):
    """Whether a generation request streams its answer, and its request flags."""
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise APIError(400, "stream must be a boolean")
    progress = body.get("return_progress", False)
    if not isinstance(progress, bool) or (progress and not stream):
        raise APIError(
            400, "return_progress requires stream: true and must be a boolean"
        )
    flags = wire.RequestFlag.RETURN_PROGRESS if progress else wire.RequestFlag(0)
    return stream, flags


def priority(body):
    priority_name = body.get("priority", "normal")
    if not isinstance(priority_name, str) or priority_name not in _PRIORITIES:
        raise APIError(400, "priority must be foreground, normal, or background")
    return _PRIORITIES[priority_name]


def cache_salt(body):
    """The salt as the engine keys its cache: 128 bits of its hash, zero without one."""
    salt = body.get("cache_salt")
    if salt is None:
        return 0
    if not isinstance(salt, str) or not salt:
        raise APIError(400, "cache_salt must be a non-empty string")
    digest = hashlib.blake2b(
        salt.encode("utf-8", "surrogatepass"), digest_size=16, person=b"splash-salt"
    ).digest()
    return int.from_bytes(digest, "little")


def steering(body, preset=("", 0.0, 0.0)):
    """Optional runtime activation steering `(vector_name, proj_scale, add_scale)`.

    An explicit ``steering`` object overrides `preset` (e.g. from a
    ``--steering-alias`` model name).
    """
    spec = body.get("steering")
    if spec is None:
        return preset
    if not isinstance(spec, dict):
        raise APIError(400, "steering must be an object")
    vector = spec.get("vector", "")
    if not isinstance(vector, str):
        raise APIError(400, "steering.vector must be a string")
    if len(vector.encode("utf-8")) > 256:
        raise APIError(400, "steering.vector exceeds 256 bytes")
    proj_scale = spec.get("proj_scale", 0.0)
    add_scale = spec.get("add_scale", 0.0)
    if not is_finite_number(proj_scale) or not is_finite_number(add_scale):
        raise APIError(400, "steering scales must be finite numbers")
    proj_scale = float(proj_scale)
    add_scale = float(add_scale)
    if (proj_scale != 0.0 or add_scale != 0.0) and not vector:
        raise APIError(
            400, "steering.vector is required when steering scales are non-zero"
        )
    return vector, proj_scale, add_scale
