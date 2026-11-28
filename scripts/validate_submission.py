"""Validate submission format and exact ID set; no hidden labels required."""
import argparse
import csv
import math
from pathlib import Path


def validate_submission(submission, test, expected_count=596, test_id_column='id'):
    with Path(test).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or test_id_column not in reader.fieldnames:
            raise ValueError(f'Test must contain column {test_id_column!r}')
        test_ids = [row[test_id_column] for row in reader]
    if len(test_ids) != expected_count:
        raise ValueError(f'Test has {len(test_ids)} rows; expected {expected_count}')
    if any(not x or not x.strip() for x in test_ids) or len(set(test_ids)) != len(test_ids):
        raise ValueError('Test IDs must be nonempty and unique')
    with Path(submission).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['id', 'priority']:
            raise ValueError('Submission header must be exactly id,priority')
        rows = list(reader)
    if len(rows) != expected_count:
        raise ValueError(f'Submission has {len(rows)} rows; expected {expected_count}')
    ids = []
    for line, row in enumerate(rows, 2):
        if None in row or row.get('priority') is None:
            raise ValueError(f'Malformed CSV at line {line}')
        paper_id = row.get('id')
        if not paper_id or not paper_id.strip():
            raise ValueError(f'Empty ID at line {line}')
        ids.append(paper_id)
        try:
            value = float(row['priority'])
        except (TypeError, ValueError):
            raise ValueError(f'Non-numeric priority at line {line}') from None
        if not math.isfinite(value):
            raise ValueError(f'Non-finite priority at line {line}')
        if value < 0:
            raise ValueError(f'Negative priority at line {line}')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate submission IDs')
    if set(ids) != set(test_ids):
        raise ValueError(f'ID mismatch: missing={len(set(test_ids)-set(ids))}, extra={len(set(ids)-set(test_ids))}')
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', required=True, type=Path)
    parser.add_argument('--test', required=True, type=Path)
    parser.add_argument('--test-id-column', default='id')
    args = parser.parse_args()
    try:
        count = validate_submission(args.submission, args.test, test_id_column=args.test_id_column)
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f'INVALID: {exc}\n')
    print(f'VALID: {count} unique test IDs; finite priorities; header id,priority')


if __name__ == '__main__':
    main()
