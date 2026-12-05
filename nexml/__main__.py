"""NEXML CLI: `nexml` or `python -m nexml` prints the release banner."""

import sys

import nexml

BANNER = r"""
  ███╗   ██╗███████╗██╗  ██╗███╗   ███╗██╗
  ████╗  ██║██╔════╝╚██╗██╔╝████╗ ████║██║
  ██╔██╗ ██║█████╗   ╚███╔╝ ██╔████╔██║██║
  ██║╚██╗██║██╔══╝   ██╔██╗ ██║╚██╔╝██║██║
  ██║ ╚████║███████╗██╔╝ ██╗██║ ╚═╝ ██║███████╗
  ╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝
"""


def main() -> None:
    """Entry point for the `nexml` CLI command."""
    print(BANNER)
    print(f"  NEXML v{nexml.__version__} — \"{nexml.__codename__}\"")
    print("  Nonlinear Evolutionary eXtensible Mathematical Learning")
    print("  Model-agnostic ML failure diagnosis, label quality analysis,")
    print("  and validated recovery — for classification and regression.")
    print()
    print(f"  Python {sys.version.split()[0]}")
    print("  MIT License · https://github.com/sam-x-specx/nexml-aegisv1.0.0")
    print()


if __name__ == "__main__":
    main()
