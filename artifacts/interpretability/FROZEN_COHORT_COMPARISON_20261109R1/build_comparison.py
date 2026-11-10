"""Build the local browser view from the frozen comparison projection."""

from collections import Counter
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_file(path, digest):
    resolved = path.resolve()
    assert resolved.is_relative_to(ROOT) and resolved.is_file() and not path.is_symlink()
    assert sha(resolved.read_bytes()) == digest, f'Digest mismatch: {resolved}'


def main():
    raw = (HERE / 'comparison_R1.json').read_bytes()
    data = json.loads(raw)
    assert Counter(row['status'] for row in data['rows']) == {'complete': 17, 'excluded_quality_gate': 7, 'withheld': 8}
    assert len({row['case_id'] for row in data['rows']}) == 32
    for source in data['sources']:
        verify_file(ROOT / source['path'], source['sha256'])
    for row in data['rows']:
        assert (row['probability'] is not None and row['logit'] is not None) == (row['status'] == 'complete')
        if row['link']:
            verify_file(HERE / row['link']['href'], row['link']['sha256'])
    template = (HERE / 'comparison_view.html').read_text(encoding='utf-8')
    script = (HERE / 'comparison_view.js').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    page = template.replace('@@DATA@@', payload).replace('@@SCRIPT@@', script).encode()
    (HERE / 'index.html').write_bytes(page)
    receipt = dict(comparison_sha256=sha(raw), page_sha256=sha(page), page_bytes=len(page), rows=len(data['rows']), model_calls=0)
    (HERE / 'build_receipt_R1.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
