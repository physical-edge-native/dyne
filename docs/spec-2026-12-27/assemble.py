"""Assembles docs/STATUS_REPORT.md, docs/SPEC_MAPPING.md and docs/OPEN_QUESTIONS.md (issue #561) from the files
of the four areas in this directory: <area>-status.md, <area>-mapping.md, <area>-questions.md (area = a, b, c, d),
with status-head.md first in the status report. Headings of the parts are moved one level down.

    python3 docs/spec-2026-12-27/assemble.py

Written by an AI assistant (Claude Code), 2026-12-27.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.dirname(HERE)
HEADS = {
    'mapping': ('SPEC_MAPPING.md', '# Mapping from the instructions to the code (issue #561)\n\n'
                'Written by an AI assistant (Claude Code), 2026-12-27. Assembled by '
                '`docs/spec-2026-12-27/assemble.py` from the files `<area>-mapping.md` in `docs/spec-2026-12-27/`; '
                'edit those, not this file. It records which names in the code play the roles named in the '
                "maintainer's instructions of 2026-12-27, the choices the instructions leave to the implementation, "
                'and the points that differ from them.\n'),
    'questions': ('OPEN_QUESTIONS.md', '# Open questions for the maintainer (issue #561)\n\n'
                  'Written by an AI assistant (Claude Code), 2026-12-27. Assembled by '
                  '`docs/spec-2026-12-27/assemble.py` from the files `<area>-questions.md` in '
                  '`docs/spec-2026-12-27/`; edit those, not this file. Each question says what was done in the '
                  'meantime.\n'),
}


def part(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        return ''
    with open(path, encoding='utf-8') as f:
        text = f.read().strip()
    out, fenced = [], False
    for line in text.split('\n'):
        if line.startswith('```'):
            fenced = not fenced
        out.append('#' + line if not fenced and re.match(r'#+ ', line) else line)
    return '\n' + '\n'.join(out) + '\n'


def write(name, text):
    with open(os.path.join(DOCS, name), 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def main():
    with open(os.path.join(HERE, 'status-head.md'), encoding='utf-8') as f:
        status = f.read().rstrip() + '\n'
    write('STATUS_REPORT.md', status + ''.join(part(f'{a}-status.md') for a in 'cabd'))
    for kind, (name, head) in HEADS.items():
        write(name, head + ''.join(part(f'{a}-{kind}.md') for a in 'abcd'))


if __name__ == '__main__':
    main()
