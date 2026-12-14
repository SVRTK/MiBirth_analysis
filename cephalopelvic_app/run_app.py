"""
Start the cephalopelvic Dash app (research prototype - not for clinical use).

    python run_app.py                 # http://127.0.0.1:8050
    python run_app.py --port 8060
    python run_app.py --debug         # Dash dev tools + auto-reload

Serves only on this machine (127.0.0.1) by default.
"""

import argparse

from app.app import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
