"""Shared paths and episode names retained for existing reader imports.

Continuous GS-JEM queries native radar fields through gs_jem/sampling.py.
The retired fixed-candidate generator has been removed.
"""
import argparse
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[3]
MODULE = Path(__file__).resolve().parents[1]


def episode_name(value):
    if value.isdigit():
        value = f'episode_{int(value):06d}'
    if not re.fullmatch(r'episode_\d{6}', value):
        raise argparse.ArgumentTypeError('Expected episode number or episode_XXXXXX')
    return value
