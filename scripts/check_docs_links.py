#!/usr/bin/env python3
"""Check relative Markdown links in public authoring docs (excluding staged manuscript chapters)."""
from __future__ import annotations
import re, subprocess, sys
from pathlib import Path
from urllib.parse import unquote
LINK = re.compile(r'!?\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
SKIP_PARTS = {'.git', '.venv', 'node_modules', 'output', 'archive', '_template_resources'}
def tracked(root: Path) -> list[str]:
    if (root / ".git").exists():
        return subprocess.check_output(['git','-C',str(root),'ls-files'], text=True).splitlines()
    return [p.relative_to(root).as_posix() for pattern in ('*.md', '*.markdown')
            for p in root.rglob(pattern) if p.is_file()]
def main() -> int:
    root = Path(__file__).resolve().parents[1]
    missing=[]
    checked = 0
    files=[f for f in tracked(root) if f.endswith(('.md','.markdown')) and not any(part in SKIP_PARTS for part in Path(f).parts)]
    for f in files:
        if f.startswith(('docs/manuscript/', 'manuscript/')): continue
        p=root/f
        if not p.is_file(): continue
        checked += 1
        text=p.read_text(encoding='utf-8',errors='replace')
        text=re.sub(r'```.*?```','',text,flags=re.S)
        text=re.sub(r'`[^`\n]*`','',text)
        for line_no,line in enumerate(text.splitlines(),1):
            for m in LINK.finditer(line):
                target=m.group(1).split('#')[0].split('?')[0]
                if not target or target.startswith(('http:','https:','mailto:','#','data:','tel:')): continue
                if target.startswith('/') or any(x in target for x in ('{{','${','<','*')): continue
                if any(part in SKIP_PARTS for part in Path(target).parts): continue
                t=unquote(target)
                if (p.parent/t).resolve().exists() or (root/t).resolve().exists(): continue
                missing.append({'page':f,'line':line_no,'target':m.group(1)})
    if missing:
        print(f'{len(missing)} broken relative link(s):', file=sys.stderr)
        for item in missing:
            print(f"  {item['page']}:{item['line']} -> {item['target']}", file=sys.stderr)
        return 1
    print(f'OK: checked relative links in {checked} public Markdown files')
    return 0
if __name__=='__main__':
    raise SystemExit(main())
