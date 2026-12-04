#!/usr/bin/env python3
"""Compatibility entry point for Hann-only exports."""

from process_echoes import main


if __name__ == '__main__':
    raise SystemExit(main(default_window='hann'))
