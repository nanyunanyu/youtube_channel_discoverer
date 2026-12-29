"""Allow running via `python3 -m youtube_channel_discoverer`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
