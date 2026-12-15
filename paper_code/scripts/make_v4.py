"""How draft v4 was made from v3 (10 Dec 2026): one phrase replaced inside word/document.xml.
If v4 already exists it is NOT rewritten (zipfile mode 'x'); the script then only verifies the change.
Pure Python. Usage: python -I make_v4.py
"""
import zipfile
from pathlib import Path

P = Path(__file__).resolve().parents[2]          # <project>/paper
v3 = sorted(P.glob('*_draft_v3.docx')); assert len(v3) == 1, 'expected exactly one *_draft_v3.docx'
src = v3[0]; dst = src.with_name(src.name.replace('_draft_v3.docx', '_draft_v4.docx'))
old = 'the no-change and Hoeffding intervals are never narrower than the deterministic one,'
new = 'the no-change and Hoeffding intervals always contain the deterministic one,'

if not dst.exists():
    zin = zipfile.ZipFile(src)
    with zipfile.ZipFile(dst, 'x') as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == 'word/document.xml':
                s = data.decode('utf8'); assert s.count(old) == 1; data = s.replace(old, new).encode('utf8')
            zout.writestr(info, data)
    print('created', dst.name)
else:
    print(dst.name, 'already exists; verifying only')

z3, z4 = zipfile.ZipFile(src), zipfile.ZipFile(dst)
print('same part list:', z3.namelist() == z4.namelist())
print('parts that differ:', [n for n in z3.namelist() if z3.read(n) != z4.read(n)])
d3, d4 = z3.read('word/document.xml').decode(), z4.read('word/document.xml').decode()
print('v3 has old phrase:', d3.count(old), '| v4 has old phrase:', d4.count(old), '| v4 has new phrase:', d4.count(new))
print('document.xml identical apart from the phrase:', d3.replace(old, new) == d4)
print('zip integrity (None = OK):', z4.testzip())
