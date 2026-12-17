"""Download and verify the corresponding Debian sources. This is not needed to run RFE Studio."""
from pathlib import Path
import csv,hashlib,subprocess,sys
wanted=set(sys.argv[1:])
manifest=Path(__file__).with_name('sources.tsv')
with manifest.open(encoding='utf-8') as fp:
    for source,version,size,url,digest in csv.reader(fp,delimiter='\t'):
        if wanted and source not in wanted:continue
        dest=Path("sources")/source/url.rsplit('/',1)[1]
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            subprocess.run(['curl','-fsSL','--retry','2',url,'-o',dest],check=True)
        with dest.open('rb') as binary:
            if hashlib.file_digest(binary,'sha256').hexdigest()!=digest:
                raise RuntimeError(f"Hash mismatch: {dest}")
        print(source,version,dest)
