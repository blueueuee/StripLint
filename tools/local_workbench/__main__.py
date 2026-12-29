"""Single-command launcher for the StripLint Stage 5 local engineering workbench."""

from __future__ import annotations

import argparse

import uvicorn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch the localhost-only StripLint Stage 5 engineering workbench."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(
            f"Refusing to bind local workbench to non-loopback host {args.host!r}; use 127.0.0.1."
        )
    uvicorn.run("tools.local_workbench.app:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
