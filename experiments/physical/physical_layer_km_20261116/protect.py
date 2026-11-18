"""Record and check all pre-existing experiment files without changing them."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
WORK = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def inventory():
    result = {}
    for root in WORK.iterdir():
        if root == ROOT or root.name.startswith('.'):
            continue
        paths = root.rglob('*') if root.is_dir() else [root]
        for path in paths:
            if path.is_file() and '.git' not in path.parts:
                result[str(path.relative_to(WORK))] = digest(path)
    return result


def git_state(path):
    return subprocess.run(['git','-C',str(path),'status','--porcelain=v1','-uall'],
                          capture_output=True,text=True,encoding='utf-8').stdout


def external_state():
    result = {}
    for name in ['painting_tools','Pigmento-PaintingAnalysis']:
        folder = ROOT/'external'/name
        files = subprocess.run(['git','-C',str(folder),'ls-files'],capture_output=True,text=True,encoding='utf-8',check=True).stdout.splitlines()
        result[name] = {'commit':subprocess.run(['git','-C',str(folder),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip(),
                        'tracked_sha256':{p:digest(folder/p) for p in files},'git_status':git_state(folder)}
    return result


if __name__=='__main__':
    audit=ROOT/'audit'
    audit.mkdir(exist_ok=True)
    initial=audit/'integrity_before.json'
    if not initial.exists():
        initial.write_text(json.dumps(inventory(),ensure_ascii=False,indent=2),encoding='utf-8')
        (audit/'git_before.txt').write_text(git_state(WORK),encoding='utf-8')
        (audit/'external_before.json').write_text(json.dumps(external_state(),indent=2),encoding='utf-8')
        print('Recorded original-file and upstream-code protection baselines.')
    else:
        before=json.loads(initial.read_text(encoding='utf-8'))
        after=inventory()
        external_before=json.loads((audit/'external_before.json').read_text(encoding='utf-8'))
        external_after=external_state()
        result={'protected_file_count':len(before),'changed_or_missing':[p for p,h in before.items() if after.get(p)!=h],
                'new_files_in_existing_directories':sorted(set(after)-set(before)),
                'git_status_equal':git_state(WORK)==(audit/'git_before.txt').read_text(encoding='utf-8'),
                'upstream_tracked_files_unchanged':external_before==external_after}
        (audit/'integrity_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        assert not result['changed_or_missing'] and not result['new_files_in_existing_directories']
        assert result['git_status_equal'] and result['upstream_tracked_files_unchanged']
        print(json.dumps(result))
