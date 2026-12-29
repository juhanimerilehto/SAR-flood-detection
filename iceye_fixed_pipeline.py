"""Compatibility entry point for calibrated ICEYE dB water mapping."""

from iceye_pipeline import main as run_legacy


def main():
    run_legacy("iceye_fixed")


if __name__ == "__main__":
    main()
