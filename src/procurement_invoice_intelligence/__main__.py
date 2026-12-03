from __future__ import annotations

import argparse

import uvicorn

from procurement_invoice_intelligence.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Procurement & Invoice Intelligence FastAPI server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )
    parser.add_argument("--log-level", default="info", help="Uvicorn log level.")
    args = parser.parse_args()

    configure_logging(args.log_level.upper())
    uvicorn.run(
        "procurement_invoice_intelligence.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
        lifespan="on",
    )


if __name__ == "__main__":
    main()
