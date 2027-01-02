"""Every fenced block of the documentation's sources is one block of its built page, with the same text: a fence the
site builder does not understand pairs the fences wrongly and swallows the text between two blocks.

    mkdocs build --strict && python scripts/docs_blocks_check.py site

Written by an AI assistant (Claude Code), 2027-01-01 (issue #578).
"""
import collections
import glob
import html
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FENCED = re.compile(r'^( *)```[^\n]*\n(.*?)^\1```$', re.MULTILINE | re.DOTALL)


def pages():
    """Each source with the folder of its page."""
    for path in sorted(glob.glob(os.path.join(ROOT, 'docs-site', '**', '*.md'), recursive=True)):
        name = os.path.relpath(path, os.path.join(ROOT, 'docs-site')).replace(os.sep, '/')[:-3]
        language, name = ('ja/', name[:-3]) if name.endswith('.ja') else ('', name)
        yield path, language + ('' if name == 'index' else name)


def bare(text):
    return re.sub(r'\s+', '', text)


def main(site):
    blocks, wrong = 0, []
    for path, folder in pages():
        with open(path, encoding='utf-8') as f:
            want = collections.Counter(bare(m[1]) for m in FENCED.findall(f.read()))
        with open(os.path.join(site, folder, 'index.html'), encoding='utf-8') as f:
            built = re.findall(r'<pre[^>]*>(.*?)</pre>', f.read(), re.DOTALL)
        got = collections.Counter(bare(html.unescape(re.sub(r'<[^>]+>', '', b))) for b in built)
        blocks += sum(want.values())
        wrong += [f'{os.path.relpath(path, ROOT)}: not a block of its own: {b[:60]}' for b in want - got]
    if wrong or not blocks:
        sys.exit('\n'.join(wrong) or 'no blocks found')
    print(f'docs-blocks PASS ({blocks} blocks)')


if __name__ == '__main__':
    main(sys.argv[1])
