#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Generate a TSV of live redirect and patch sites from gpu/shim/bbport_live_sites.def."""
import argparse
from pathlib import Path
import re
import sys

REDIR_RE = re.compile(r'BB_LIVE_REDIRECT\(\s*(0x[0-9a-fA-F]+)\s*,\s*0x[0-9a-fA-F]+\s*,\s*\w+\s*\)')
PATCH_RE = re.compile(r'BB_LIVE_PATCH\(\s*\d+\s*,\s*(0x[0-9a-fA-F]+)\s*,\s*(\d+)\s*,\s*([^)]+)\)')


def parse_def(path: Path):
    redirects = []
    patches = []
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.split('//', 1)[0].strip()
        if not line or line.startswith('#'):
            continue
        m = REDIR_RE.search(line)
        if m:
            redirects.append(int(m.group(1), 16))
            continue
        m = PATCH_RE.search(line)
        if m:
            off = int(m.group(1), 16)
            size = int(m.group(2), 10)
            byte_strs = [b.strip() for b in m.group(3).split(',') if b.strip()]
            data = bytes(int(b, 16) for b in byte_strs)
            if len(data) != size:
                raise ValueError(f'{path}: patch at {off:#x} declares size {size} but lists {len(data)} bytes')
            patches.append((off, data))
            continue
        if 'BB_LIVE_' in line:
            raise ValueError(f'{path}: unrecognized live-site entry: {line}')
    redirects.sort()
    patches.sort(key=lambda item: item[0])
    return redirects, patches


def main():
    default_def = Path(__file__).resolve().parent.parent / 'gpu/shim/bbport_live_sites.def'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('def_file', nargs='?', type=Path, default=default_def)
    parser.add_argument('-o', '--output', type=Path)
    args = parser.parse_args()
    redirects, patches = parse_def(args.def_file)
    lines = [f'redirect\t{site:#x}\n' for site in redirects]
    lines += [f'patch\t{off:#x}\t{data.hex()}\n' for off, data in patches]
    text = ''.join(lines)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
