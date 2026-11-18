"""One-time authorized migration. Refuses to overwrite any destination."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
import re
import shutil

AUDIT=Path(__file__).resolve().parent
PROJECT=AUDIT.parents[1]
WORK=PROJECT.parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def write(name,value):
    (AUDIT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    with (WORK/'directory_audit_20261118/migration_map.csv').open(encoding='utf-8-sig') as f:
        moves=list(csv.DictReader(f))
    mapping={x['current_path']:str(Path(x['proposed_path']).relative_to('color-dataset')).replace('\\','/') for x in moves}
    for row in moves:
        src=(WORK/row['current_path']).resolve(); dst=(WORK/row['proposed_path']).resolve()
        assert src.is_relative_to(WORK) and src!=WORK
        assert dst.is_relative_to(PROJECT) and dst!=PROJECT
        assert src.exists() != dst.exists(),(src,dst)
    inventory=[]
    has_inventory=(AUDIT/'files_before.json').exists()
    if has_inventory:
        inventory=json.loads((AUDIT/'files_before.json').read_text(encoding='utf-8'))
    for row in moves:
        if has_inventory: break
        src=WORK/row['current_path']; dst=WORK/row['proposed_path']
        paths=src.rglob('*') if src.is_dir() else [src]
        for p in paths:
            if p.is_file() and not any(s in {'.git','.venv','__pycache__','cache'} for s in p.parts):
                suffix=p.relative_to(src) if src.is_dir() else None
                target=dst/suffix if suffix is not None else dst
                inventory.append({'old':p.relative_to(WORK).as_posix(),'new':target.relative_to(PROJECT).as_posix(),'sha256_before':sha(p)})
    # Initial inventory is immutable across recovery from a partial move.
    if not (AUDIT/'files_before.json').exists():write('files_before.json',inventory)
    write('migration_map.json',mapping)
    for row in moves:
        src=WORK/row['current_path']; dst=WORK/row['proposed_path']
        if not src.exists():continue
        dst.parent.mkdir(parents=True,exist_ok=True)
        # Both resolved paths checked above; same-volume rename preserves bytes.
        try:os.rename(src,dst)
        except PermissionError:
            # Installed environments and nested Git metadata stay at their
            # original locations. Move all research content without them.
            assert src.is_dir()
            for base,children,names in os.walk(src):
                children[:]=[c for c in children if c not in {'.git','.venv'}]
                here=Path(base); target=dst/here.relative_to(src)
                target.mkdir(parents=True,exist_ok=True)
                for name in names:
                    a=here/name;b=target/name
                    assert a.resolve().is_relative_to(WORK) and b.resolve().is_relative_to(PROJECT)
                    assert not b.exists()
                    os.rename(a,b)
            # No recursive deletion: remove empty directories only.
            for base,children,names in os.walk(src,topdown=False):
                p=Path(base)
                if any(c in {'.git','.venv'} for c in p.relative_to(src).parts):continue
                try:p.rmdir()
                except OSError:pass
    for r in inventory:
        assert sha(PROJECT/r['new'])==r['sha256_before'],r['new']
    write('move_verification.json',{'files_checked':len(inventory),'all_moved_bytes_identical':True,'moves':len(moves)})
    patched=[]
    root_expr="next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file() and (p / 'src/color_mix').is_dir())"
    for old,new in mapping.items():
        folder=PROJECT/new
        if not folder.is_dir() or new.startswith('archive/'):continue
        for p in folder.rglob('*.py'):
            if any(s in {'source_snapshot','external','cache','__pycache__'} for s in p.parts):continue
            text=p.read_text(encoding='utf-8-sig'); original=text
            # Keep local ROOT/OUT definitions; make the shared WORK root explicit.
            text=re.sub(r'(?m)^(WORK\s*=\s*)(?:ROOT\.parent|OUT\.parent|ROOT\.parents\[1\]|Path\(__file__\)\.resolve\(\)\.parents\[2\])\s*$',lambda m:m[1]+root_expr,text)
            if p.name=='run_multiseed_driver.py':
                text=re.sub(r'(?m)^PROJECT = HERE\.parents\[1\]$', 'PROJECT = '+root_expr,text)
                text=text.replace('WORKSPACE = PROJECT.parent','WORKSPACE = PROJECT')
            text=re.sub(r"\b(WORK|WORKSPACE)\s*/\s*(['\"])color-dataset\2",r'\1',text)
            text=re.sub(r"\b(WORK|WORKSPACE)\s*/\s*(['\"])color-dataset/",r'\1 / \2',text)
            # String literals starting with a former workspace-relative path.
            for source,target in sorted(mapping.items(),key=lambda x:-len(x[0])):
                text=re.sub(r"(['\"])"+re.escape(source)+r"(?=/|['\"])",lambda m:m[1]+target,text)
            text=re.sub(r"\bWORK\s*/\s*(['\"])\.venv",r'WORK.parent / \1.venv',text)
            # Absolute historical paths in manifests/configs are not edited.
            ast.parse(text,filename=str(p))
            if text!=original:
                backup=AUDIT/'original_scripts'/p.relative_to(PROJECT)
                backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,backup)
                p.write_text(text,encoding='utf-8')
                patched.append({'path':p.relative_to(PROJECT).as_posix(),'before':sha(backup),'after':sha(p)})
    write('script_changes.json',patched)
    changed={x['path']:x for x in patched}
    for r in inventory:
        r['sha256_after']=sha(PROJECT/r['new'])
        assert r['sha256_after']==r['sha256_before'] or r['new'] in changed,r['new']
    write('files_after.json',inventory)
    for old,new in mapping.items():
        d=PROJECT/new
        if not d.is_dir() or new.startswith('archive/'):continue
        (d/'MIGRATION_20261118.md').write_text(
            '# 2026-11-18 目录迁移\n\n'
            f'旧工作区路径：`{old}`。新仓库路径：`{new}`。\n\n'
            '数据、模型权重、预测和历史审计记录按原字节保留。活跃脚本仅调整项目根目录和跨包路径；修改前源码及逐文件哈希位于 `audits/directory_migration_20261118/`。\n\n'
            '原 README/报告中的外层命令和完整性快照记录的是历史布局，不可直接套用；原保护脚本可能按旧路径拒绝执行，不应覆盖旧清单以绕过检查。\n\n'
            '迁移后的五种子结果复算入口见仓库 `docs/FIVE_SEED_HANDOFF.md`。它读取冻结预测、校验固定划分并同时计算 CIE 1976 与 CIEDE2000，写入新的输出目录，不重写历史结果。\n',encoding='utf-8')
    write('completion.json',{'moved_packages':len(moves),'verified_files':len(inventory),'path_patched_scripts':len(patched),'data_weights_predictions_changed':False,'historical_snapshots_preserved':True})
    print(json.dumps({'moved':len(moves),'verified':len(inventory),'patched_scripts':len(patched)}))

if __name__=='__main__':main()
