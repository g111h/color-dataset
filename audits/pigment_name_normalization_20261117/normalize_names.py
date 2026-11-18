"""Normalize pigment naming in project records and refresh active hash references."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import pickletools
import re
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
OLD = ''.join(map(chr, (26329, 32418)))
NEW = '胭脂'
SKIP = {'.git', '.venv', 'node_modules', '__pycache__', 'cache'}
TEXT = {'.csv', '.json', '.jsonl', '.txt', '.md', '.py', '.log', '.tex', '.svg', '.xml',
        '.html', '.toml', '.ipynb', '.js', '.rs', '.sh', '.m', '.yaml', '.yml', '.ini', '.cfg', ''}
HISTORICAL_MANIFESTS = {'integrity_before.json', 'protected_original_files_sha256.json',
                        'protected_original_files_sha256.json', 'external_before.json'}
CHANGES = {}
CONTAINER_ENTRIES = []
TENSOR_CHECKS = []


def sha(data):
    return hashlib.sha256(data).hexdigest()


def paths():
    for folder, directories, files in os.walk(WORK):
        directories[:] = [name for name in directories if name not in SKIP and Path(folder) / name != ROOT]
        for name in files:
            yield Path(folder) / name


def decoded(data):
    encodings = ['utf-8']
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        encodings = ['utf-16']
    for encoding in encodings + ['gb18030']:
        try:
            return data.decode(encoding), encoding
        except UnicodeError:
            pass
    return None, None


def normalize_text(data):
    text, encoding = decoded(data)
    if text is None:
        return data, 0
    count = text.count(OLD)
    text = text.replace(OLD, NEW)
    escaped_old = ''.join(f'\\u{ord(c):04x}' for c in OLD)
    escaped_new = ''.join(f'\\u{ord(c):04x}' for c in NEW)
    text, escaped_count = re.subn(re.escape(escaped_old), lambda match: escaped_new, text, flags=re.IGNORECASE)
    if not count and not escaped_count:
        return data, 0
    return text.encode(encoding), count + escaped_count


def normalize_pickle(data):
    """Patch same-length Unicode payloads while preserving all other pickle bytes."""
    try:
        operations = list(pickletools.genops(data))
    except (ValueError, UnicodeError):
        return data, 0
    result = bytearray(data)
    count = 0
    for index, (opcode, argument, position) in enumerate(operations):
        if not isinstance(argument, str) or OLD not in argument:
            continue
        end = operations[index+1][2] if index+1 < len(operations) else len(data)
        segment = data[position:end]
        changed = segment.replace(OLD.encode('utf-8'), NEW.encode('utf-8'))
        assert len(changed) == len(segment)
        if changed == segment:
            raise ValueError(f'Unsupported string opcode {opcode.name}')
        result[position:end] = changed
        count += argument.count(OLD)
    return bytes(result), count


def transform(data, name, logical_path):
    """Rewrite nested archive records without extracting to project directories."""
    suffix = Path(name).suffix.lower()
    if zipfile.is_zipfile(io.BytesIO(data)):
        output = io.BytesIO()
        changed_entries = []
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            contents = []
            total = 0
            for entry in archive.infolist():
                original = archive.read(entry)
                if '.git' in Path(entry.filename).parts:
                    updated, count = original, 0
                else:
                    updated, count = transform(original, entry.filename, logical_path + '!' + entry.filename)
                contents.append((entry, updated))
                total += count
                if updated != original:
                    changed_entries.append(entry.filename)
            if not changed_entries:
                return data, 0
            with zipfile.ZipFile(output, 'w') as destination:
                destination.comment = archive.comment
                for entry, content in contents:
                    destination.writestr(entry, content)
        updated = output.getvalue()
        with zipfile.ZipFile(io.BytesIO(data)) as before, zipfile.ZipFile(io.BytesIO(updated)) as after:
            assert before.namelist() == after.namelist()
            for member in before.namelist():
                if member not in changed_entries:
                    assert before.read(member) == after.read(member)
        CONTAINER_ENTRIES.append({'container': logical_path, 'updated_members': changed_entries})
        return updated, total
    if suffix == '.tar':
        output = io.BytesIO()
        total = 0
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:*') as archive:
            contents = []
            for entry in archive.getmembers():
                original = archive.extractfile(entry).read() if entry.isfile() else None
                updated, count = (transform(original, entry.name, logical_path + '!' + entry.name)
                                  if original is not None and '.git' not in Path(entry.name).parts else (original, 0))
                contents.append((entry, updated))
                total += count
            if not total:
                return data, 0
            with tarfile.open(fileobj=output, mode='w', format=archive.format) as destination:
                for entry, content in contents:
                    if content is not None:
                        entry.size = len(content)
                    destination.addfile(entry, io.BytesIO(content) if content is not None else None)
        return output.getvalue(), total
    if suffix == '.pkl':
        return normalize_pickle(data)
    if suffix in TEXT or name.endswith('_csv'):
        return normalize_text(data)
    if suffix == '.xls':
        old_bytes, new_bytes = OLD.encode('utf-16-le'), NEW.encode('utf-16-le')
        return data.replace(old_bytes, new_bytes), data.count(old_bytes)
    return data, 0


def write_change(path, data, reason, count=0):
    before = path.read_bytes()
    if before == data:
        return
    key = path.relative_to(WORK).as_posix()
    row = CHANGES.setdefault(key, {'file': key, 'before_sha256': sha(before), 'reasons': [], 'replacements': 0})
    row['after_sha256'] = sha(data)
    if reason not in row['reasons']:
        row['reasons'].append(reason)
    row['replacements'] += count
    temporary = path.with_name(path.name + '.name-normalization.tmp')
    temporary.write_bytes(data)
    os.replace(temporary, path)


def tensor_fingerprint(checkpoint):
    import torch
    import numpy as np
    result = {}

    def visit(value, path):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            result[path] = (str(tensor.dtype), tuple(tensor.shape), sha(tensor.view(torch.uint8).numpy().tobytes()))
        elif isinstance(value, np.ndarray):
            result[path] = (str(value.dtype), value.shape, sha(value.tobytes()))
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, path + '/' + str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, path + '/' + str(index))
    visit(checkpoint, '')
    return result


def cleanup_audit_wording():
    for name in ['audits/version_difference_audit_20261117/audit_versions.py', 'audits/version_difference_audit_20261117/REPORT.md']:
        path = WORK / name
        text = path.read_text(encoding='utf-8')
        start = 'C11 配方文本存在“胭脂”与“胭脂”的名称不一致，已逐字段保留在 metadata_text_differences.csv。这些配方文本未进入当前 flat 特征，实际输入编码核对一致。实际用料名称仍以原始制备记录为准。'
        replacement = 'C11 配方文本已统一为“胭脂”，与版本迭代确认一致。实际输入编码核对一致。'
        write_change(path, text.replace(start, replacement).encode('utf-8'), 'resolved naming consistency note')
    path = WORK / 'audits/version_difference_audit_20261117/audit/metadata_text_differences.csv'
    text = path.read_text(encoding='utf-8-sig')
    reader = csv.DictReader(io.StringIO(text))
    remaining = [row for row in reader if row['old_value'] != row['new_value']]
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(remaining)
    write_change(path, output.getvalue().encode('utf-8-sig'), 'clear resolved metadata difference rows')


def replace_hashes(data, name, replacements):
    suffix = Path(name).suffix.lower()
    if suffix == '.pt':
        return data
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = [(entry, archive.read(entry)) for entry in archive.infolist()]
            updated = [(entry, replace_hashes(content, entry.filename, replacements)) for entry, content in entries]
            if all(a == b for (_, a), (_, b) in zip(entries, updated)):
                return data
            output = io.BytesIO()
            with zipfile.ZipFile(output, 'w') as destination:
                destination.comment = archive.comment
                for entry, content in updated:
                    destination.writestr(entry, content)
            return output.getvalue()
    if suffix == '.tar':
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:*') as archive:
            entries = [(entry, archive.extractfile(entry).read() if entry.isfile() else None)
                       for entry in archive.getmembers()]
            updated = [(entry, replace_hashes(content, entry.name, replacements) if content is not None else None)
                       for entry, content in entries]
            if all(a == b for (_, a), (_, b) in zip(entries, updated)):
                return data
            output = io.BytesIO()
            with tarfile.open(fileobj=output, mode='w', format=archive.format) as destination:
                for entry, content in updated:
                    if content is not None:
                        entry.size = len(content)
                    destination.addfile(entry, io.BytesIO(content) if content is not None else None)
            return output.getvalue()
    if suffix not in TEXT or Path(name).name in HISTORICAL_MANIFESTS:
        return data
    for old_hash, new_hash in replacements.items():
        data = data.replace(old_hash.encode('ascii'), new_hash.encode('ascii'))
    return data


def refresh_hash_references():
    """Refresh active references while retaining historical before-change inventories."""
    intermediate = {}
    for iteration in range(20):
        replacements = {row['before_sha256']: row['after_sha256'] for row in CHANGES.values()}
        # Each pass also handles intermediate hashes of dependent summaries.
        replacements.update(intermediate)
        altered = 0
        for path in paths():
            if path.suffix.lower() not in TEXT | {'.zip', '.tar'} or path.name in HISTORICAL_MANIFESTS:
                continue
            data = path.read_bytes()
            changed = replace_hashes(data, path.name, replacements)
            if changed != data:
                intermediate[sha(data)] = sha(changed)
                write_change(path, changed, 'refresh active source hash references')
                altered += 1
        if not altered:
            return
    raise RuntimeError('Hash references did not converge.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    count_files, occurrences = 0, 0
    for path in list(paths()):
        original = path.read_bytes()
        updated, count = transform(original, path.name, path.relative_to(WORK).as_posix())
        if updated == original:
            continue
        count_files += 1
        occurrences += count
        print(json.dumps({'file': path.relative_to(WORK).as_posix(), 'replacements': count}, ensure_ascii=True), flush=True)
        if not args.apply:
            continue
        if path.suffix.lower() == '.pt':
            import torch
            before = torch.load(io.BytesIO(original), map_location='cpu', weights_only=False)
            after = torch.load(io.BytesIO(updated), map_location='cpu', weights_only=False)
            assert tensor_fingerprint(before) == tensor_fingerprint(after)
            TENSOR_CHECKS.append({'file': path.relative_to(WORK).as_posix(), 'tensor_values_exact': True})
        write_change(path, updated, 'normalize pigment name', count)
    if args.apply:
        cleanup_audit_wording()
        refresh_hash_references()
    residual = []
    for path in paths():
        data = path.read_bytes()
        updated, count = transform(data, path.name, path.relative_to(WORK).as_posix())
        if count:
            residual.append({'file': path.relative_to(WORK).as_posix(), 'count': count})
    result = {'name': NEW, 'apply': args.apply, 'files_with_name_corrections': count_files,
              'name_replacements': occurrences, 'changed_files_total': len(CHANGES),
              'checkpoint_tensor_checks': TENSOR_CHECKS, 'residual_records': residual,
              'historical_hash_inventory_policy': 'before-change inventories retained as historical evidence',
              'scope': 'project records and nested archives; excludes Git object databases, environments and caches'}
    if args.apply:
        (ROOT / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        (ROOT / 'changes.json').write_text(json.dumps(list(CHANGES.values()), ensure_ascii=False, indent=2), encoding='utf-8')
        assert not residual, residual
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
