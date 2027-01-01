"""The commands with a model of an ONNX file in docs-site/modes.md and modes.ja.md, carried out: what they print is
compared with what the page quotes (`...` in a quoted line stands for anything). The other commands of the pages are
run by crates/dyne-split/tests/guide.rs, which needs no Python.

    python scripts/docs_modes_check.py target/release/dyne        (needs numpy and onnx)

Written by an AI assistant (Claude Code), 2027-01-01 (issue #578).
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fits(line, quoted):
    before, dots, after = quoted.partition('...')
    return line.startswith(before) and line.endswith(after) and len(line) >= len(before) + len(after) if dots else line == quoted


def carry_out(page, dyne):
    with open(os.path.join(ROOT, 'docs-site', page), encoding='utf-8') as f:
        text = f.read()
    count = 0
    with tempfile.TemporaryDirectory() as folder:
        make = os.path.join(ROOT, 'examples', 'structure-native', 'make_models.py')
        subprocess.run([sys.executable, make, os.path.join(folder, 'models')], check=True, capture_output=True)
        for name, content in re.findall(r'^```\w+ (\S+)\n(.*?)^```$', text, re.M | re.S):
            with open(os.path.join(folder, name), 'w', encoding='utf-8', newline='\n') as f:
                f.write(content)
        for block in re.findall(r'^```text\n(\$ dyne .*?)^```$', text, re.M | re.S):
            for run in re.split(r'^\$ dyne ', block, flags=re.M)[1:]:
                command, _, quoted = run.partition('\n')
                done = subprocess.run([dyne, *command.split()], cwd=folder, capture_output=True, encoding='utf-8')
                if done.returncode:
                    sys.exit(f'{page}: dyne {command}\n{done.stderr}')
                got, want = done.stdout.splitlines(), quoted.splitlines()
                if len(got) != len(want) or not all(map(fits, got, want)):
                    sys.exit(f'{page}: dyne {command} prints\n{done.stdout}\nand the page quotes\n{quoted}')
                count += 1
    if count != 6:
        sys.exit(f'{page}: {count} commands, not 6')


if __name__ == '__main__':
    for page in ('modes.md', 'modes.ja.md'):
        carry_out(page, os.path.abspath(sys.argv[1]))
    print('docs-modes PASS')
