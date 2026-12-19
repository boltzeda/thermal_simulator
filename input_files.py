from pathlib import Path
from shutil import copyfile
from typing import Callable, Union


PathLike = Union[str, Path]
Downloader = Callable[[PathLike, PathLike], object]


def stage_input_file(
    source_path: PathLike,
    destination_path: PathLike,
    downloader: Downloader,
) -> Path:
    """Stage a local file directly or download a storage object."""
    source = Path(source_path)
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if source.is_file():
        copyfile(source, destination)
        print(f"Copied local input: {source} -> {destination}")
    else:
        downloader(source_path, destination)

    return destination
