"""Verify the frozen handover baseline. Does not change files."""
from pathlib import Path
import hashlib,sys
root=Path(__file__).resolve().parents[1]
errors=[]
lines=(root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
for line in lines:
    h,name=line.split('  ',1)
    f=root/name
    if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(root):
        errors.append(name)
        continue
    with f.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=h:errors.append(name)
print(len(lines),'baseline files checked,',len(errors),'missing or changed')
for name in errors:print(name)
sys.exit(bool(errors))
