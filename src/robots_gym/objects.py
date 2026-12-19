"""The real objects of furnished rooms, which are too large to come with the package."""

import os
from pathlib import Path


def objects_folder() -> Path:
    folder = os.environ.get("ROBOTS_OBJECTS")
    if folder is None:
        raise FileNotFoundError(
            "furnished rooms need real objects: prepare them with `go-task objects:get` in the "
            "objects module, and set ROBOTS_OBJECTS to their folder"
        )
    return Path(folder)
