"""Item 5 of the paper check: scan every part of each draft .docx for identifying text and the word Chernoff.
Pure Python. Usage: python -I check_anonymity.py [extra patterns ...]
Extra patterns (e.g. author names) are searched but NOT echoed in the output, so the log can be shared.
"""
import sys, zipfile, re, glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
public = ['chernoff', 'universit', 'มหาวิทยาลัย', 'institute', 'faculty', 'college', r'\.ac\.th', r'[\w.]+@[\w.]+',
          'chulalongkorn', 'mahidol', 'kasetsart', 'thammasat', 'kmutt', 'kmitl', 'kmutnb', 'chiang mai',
          'khon kaen', 'songkla', 'silpakorn', 'srinakharinwirot', 'suranaree', 'walailak', 'burapha', 'naresuan']
private = sys.argv[1:]
pats = [(p, p) for p in public] + [(p, f'<private pattern {i+1}>') for i, p in enumerate(private)]

for f in sorted(glob.glob(str(ROOT / 'paper' / 'UNI-TOPK_JCSSE2027_draft_v*.docx'))):
    z = zipfile.ZipFile(f); print('\n==', Path(f).name)
    hits = 0
    for name in z.namelist():
        b = z.read(name)
        if name.endswith('.png'):
            i, chunks = 8, []
            while i < len(b):
                L = int.from_bytes(b[i:i+4], 'big'); t = b[i+4:i+8].decode('latin1')
                if t in ('tEXt', 'iTXt', 'zTXt', 'eXIf'): chunks.append(b[i+8:i+8+L][:80])
                i += 12 + L
            print(f'  {name}: PNG text chunks {chunks}')
            continue
        txt = b.decode('utf8', 'replace')
        if name != 'docProps/core.xml': txt = re.sub('<[^>]+>', ' ', txt)
        for p, label in pats:
            for m in re.finditer(p, txt, re.I):
                hits += 1; print(f'  HIT {label} in {name}: ...{txt[max(0, m.start()-40):m.start()]!r}')
    core = z.read('docProps/core.xml').decode()
    g = lambda t: (re.search(r'<%s[^>]*>(.*?)</%s>' % (t, t), core) or [None, None])[1]
    print(f'  core: title={g("dc:title")!r} creator={g("dc:creator")!r} lastModifiedBy={g("cp:lastModifiedBy")!r} created={g("dcterms:created")}')
    d = z.read('word/document.xml').decode()
    authors = set(re.findall(r'w:author="([^"]*)"', d))
    comments = [n for n in z.namelist() if 'comment' in n.lower()]
    footer = re.sub('<[^>]+>', '', z.read('word/footer1.xml').decode()).strip()
    yellow = d.count('w:highlight w:val="yellow"')
    print(f'  tracked-change authors={authors} comment parts={comments}')
    print(f'  footer text={footer!r}  yellow highlights={yellow}')
    print(f'  identifying/Chernoff hits: {hits}')
print(f'\n(private patterns searched: {len(private)})')
