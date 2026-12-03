"""Readable, stable filenames for the four study walkthroughs."""

EPISODE_SLUGS = {
    1: "surrogate-modelling-and-optimization",
    2: "liquid-argon-optical-map",
    3: "read-the-results-decide-what-to-try-next",
    4: "work-with-the-research-agent",
}


def episode_filename(number: int, *, preview: bool = False) -> str:
    """Include both the episode number and its subject in a downloadable filename."""
    try:
        slug = EPISODE_SLUGS[number]
    except KeyError as exc:
        raise ValueError(f"Unknown episode {number}; choose 1, 2, 3 or 4") from exc
    suffix = "-PREVIEW" if preview else ""
    return f"episode-{number}-{slug}{suffix}.mp4"
