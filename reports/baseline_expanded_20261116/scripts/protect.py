"""Hash existing project artifacts before and after table generation."""
import hashlib
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def inventory():
    files = {}
    for folder, directories, names in os.walk(WORK):
        directories[:] = [name for name in directories
                          if not name.startswith('.') and name not in
                          {'reports/baseline_expanded_20261116', '__pycache__', 'cache', 'node_modules'}]
        for name in names:
            path = Path(folder) / name
            files[path.relative_to(WORK).as_posix()] = sha(path)
    return files


def check():
    audit = OUT / 'audit'
    audit.mkdir(parents=True, exist_ok=True)
    manifest = audit / 'integrity_before.json'
    current = inventory()
    if not manifest.exists():
        manifest.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Recorded {len(current)} protected files.')
        return
    before = json.loads(manifest.read_text(encoding='utf-8'))
    result = {'protected_file_count': len(before),
              'changed_or_missing': [p for p, h in before.items() if current.get(p) != h],
              'new_files_in_existing_directories': sorted(set(current) - set(before)),
              'excluded_directories': 'hidden directories, cache, __pycache__, node_modules and new output directory'}
    result['passed'] = not result['changed_or_missing'] and not result['new_files_in_existing_directories']
    (audit / 'integrity_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    assert result['passed'], result
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    check()
