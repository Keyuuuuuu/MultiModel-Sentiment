"""Build a local, offline view of the pinned local-check outcomes."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pin(entry):
    path = (ROOT / entry['path']).resolve()
    assert path.is_file() and path.is_relative_to(ROOT)
    assert sha(path.read_bytes()) == entry['sha256'], f'Digest mismatch: {path}'
    return path


def main():
    raw = (HERE / 'numeric_R1.json').read_bytes()
    data = json.loads(raw)
    assert Counter(row['status'] for row in data['rows']) == {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8}
    assert len({row['case_id'] for row in data['rows']}) == 32
    for source in data['sources']:
        read_pin(source)
    for row in data['rows']:
        if row['status'] == 'withheld':
            assert row['pairs'] is None and row['directions'] is None
            continue
        assert len(row['pairs']) == 4 and len(row['directions']) == 2
        assert {(p['direction'], str(p['step'])) for p in row['pairs']} == {
            (d, h) for d in range(2) for h in ('0.00003', '0.00001')}
        path = read_pin(row['proof']['quality_report'])
        row['report_href'] = Path(os.path.relpath(path, HERE)).as_posix()
    template = (HERE / 'numeric_view.html').read_text(encoding='utf-8')
    script = (HERE / 'numeric_view.js').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = template.replace('@@DATA@@', payload).replace('@@SCRIPT@@', script).encode()
    (HERE / 'index.html').write_bytes(page)
    receipt = dict(numeric_sha256=sha(raw), page_sha256=sha(page), page_bytes=len(page), cases=len(data['rows']), model_calls=0)
    (HERE / 'build_receipt_R1.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
