#!/usr/bin/env python
"""
Launcher script for SAS Landscape Explorer (SLE).
Run with:
    python run_sle.py
Or with CLI arguments:
    python run_sle.py --port 8050 --debug
"""

import argparse
from sle.interface.app import run_app


def main():
    parser = argparse.ArgumentParser(description="Run SAS Landscape Explorer (SLE)")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port (default: 8050)")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug mode")
    args = parser.parse_args()

    print(f"Starting SAS Landscape Explorer at http://{args.host}:{args.port}")
    run_app(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
