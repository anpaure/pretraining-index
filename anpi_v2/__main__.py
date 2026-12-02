"""Command-line entry point for replaying ANPI and exporting model traces."""

import argparse
from pathlib import Path

from anpi_v2 import (
    analyze_v2,
    audit_v2,
    build_v2_page,
    build_writeup,
    evidence,
    writeup_numbers,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "build", help="rebuild the official v2 results, leaderboard and write-up"
    )
    commands.add_parser("audit", help="independently replay the published estimates")
    for cmd in ("pack", "unpack"):
        p = commands.add_parser(cmd, help=f"{cmd} a collection of model traces")
        p.add_argument(
            "directory",
            type=Path,
            help="logical directory, e.g. runs/anpi_v2_cloze_traces",
        )
    args = parser.parse_args(argv)
    if args.command == "build":
        analyze_v2.main()
        build_v2_page.main()
        writeup_numbers.main()
        build_writeup.main()
    elif args.command == "audit":
        audit_v2.main()
    elif args.command == "pack":
        evidence.pack(args.directory)
    else:
        for path in evidence.files(args.directory):
            evidence.materialize(path)


if __name__ == "__main__":
    main()
