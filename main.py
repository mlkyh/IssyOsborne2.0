from __future__ import annotations

from issy_osborne.gui.app import IssyOsborneApp


def main() -> int:
    """Launch IssyOsborne GUI."""
    IssyOsborneApp().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
