"""Protect project artifacts outside the new experiment directory."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def inventory():
    result = {}
    for folder, directories, files in os.walk(WORK):
        directories[:] = [name for name in directories if not name.startswith('.') and name not in
                          {ROOT.name, 'cache', '__pycache__', 'node_modules'}]
        for name in files:
            path = Path(folder) / name
            result[path.relative_to(WORK).as_posix()] = sha(path)
    return result


def protect():
    path = ROOT / 'audit/integrity_before.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    current = inventory()
    if not path.exists():
        path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding='utf-8')
        return {'protected_file_count': len(current), 'recorded': True}
    before = json.loads(path.read_text(encoding='utf-8'))
    result = {'protected_file_count': len(before),
              'changed_or_missing': [p for p, h in before.items() if current.get(p) != h],
              'new_files_in_existing_directories': sorted(set(current) - set(before)),
              'exclusions': 'hidden directories, environments, caches and this experiment directory'}
    result['passed'] = not result['changed_or_missing'] and not result['new_files_in_existing_directories']
    (ROOT / 'audit/integrity_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    assert result['passed'], result
    return result
