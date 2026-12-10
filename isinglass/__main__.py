"""Allow ``python -m isinglass``."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
