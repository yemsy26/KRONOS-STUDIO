"""Launch ComfyUI with recoverable model directory caching, without editing its install."""

import runpy
import sys
from pathlib import Path


def guard_cache(paths):
    cached = getattr(paths, "cached_filename_list_", None)
    if not callable(cached):
        return

    def lookup(name):
        try:
            return cached(name)
        except OSError as exc:
            if not isinstance(exc, (FileNotFoundError, NotADirectoryError)) and getattr(
                exc, "winerror", None
            ) not in (15, 21, 1167):
                raise
            # ComfyUI rebuilds only this category. Keep the paths for hot reconnection.
            return None

    paths.cached_filename_list_ = lookup


if __name__ == "__main__":
    sys.argv.pop(0)
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths

    guard_cache(folder_paths)
    runpy.run_path(sys.argv[0], run_name="__main__")
