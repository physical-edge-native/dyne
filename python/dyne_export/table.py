"""The table of operators by model from the records of the exports (issue #561).

    python -m dyne_export.table LABEL=DIR/export.json [LABEL=DIR/export.json ...]

Prints a Markdown table: one row per operator kind, one column per model with the number of occurrences, and
the number of models that use the operator; sorted by that number (most models first), then by the total of
occurrences, then by name. This is the order in which Dyne's own operators are written.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import json
import sys


def table(records):
    """`records`: [(label, {operator: count})] -> the lines of the Markdown table."""
    operators = sorted({op for _, counts in records for op in counts})
    rows = []
    for op in operators:
        counts = [c.get(op, 0) for _, c in records]
        rows.append((-sum(1 for n in counts if n), -sum(counts), op, counts))
    rows.sort()
    lines = ['| operator | ' + ' | '.join(label for label, _ in records) + ' | models | occurrences |',
             '|---|' + '---:|' * (len(records) + 2)]
    for models, total, op, counts in rows:
        lines.append(f'| {op} | ' + ' | '.join(str(n) if n else '' for n in counts) + f' | {-models} | {-total} |')
    lines.append('| **nodes** | ' + ' | '.join(str(sum(c.values())) for _, c in records) + ' | | |')
    lines.append('| **operator kinds** | ' + ' | '.join(str(len(c)) for _, c in records) + f' | | {len(operators)} |')
    return lines


def main():
    records = []
    for arg in sys.argv[1:]:
        label, _, path = arg.partition('=')
        with open(path, encoding='utf-8') as f:
            records.append((label, json.load(f)['operators']))
    if not records:
        sys.exit(__doc__)
    print('\n'.join(table(records)))


if __name__ == '__main__':
    main()
