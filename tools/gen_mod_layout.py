#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Generate a C include header with mod folder and serial lists from scripts/mod_layout.json."""
import argparse
import json
from pathlib import Path
import sys


def c_array(name, items):
    quoted = ', '.join(json.dumps(s) for s in items)
    return f'static const char *const {name}[] = {{{quoted}}};\n'


def main():
    default_json = Path(__file__).resolve().parent.parent / 'scripts/mod_layout.json'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout_json', nargs='?', type=Path, default=default_json)
    parser.add_argument('-o', '--output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.layout_json.read_text(encoding='utf-8'))
    folders = data['game_folders']
    serials = data['serials']
    text = ('/* Generated from scripts/mod_layout.json by tools/gen_mod_layout.py. */\n'
            + c_array('ios_game_folders', folders)
            + c_array('ios_serials', serials))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
