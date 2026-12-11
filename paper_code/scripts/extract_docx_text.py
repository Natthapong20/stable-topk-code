import sys,zipfile
import xml.etree.ElementTree as ET
z=zipfile.ZipFile(sys.argv[1])
root=ET.fromstring(z.read('word/document.xml'))
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M='{http://schemas.openxmlformats.org/officeDocument/2006/math}'
def ch(e,name): return e.find(M+name)
def lin(e):
    if e is None: return ''
    t=e.tag
    if t==M+'t': return e.text or ''
    if t==M+'r': return ''.join(lin(c) for c in e if c.tag==M+'t')
    if t==M+'f': return '('+lin(ch(e,'num'))+')/('+lin(ch(e,'den'))+')'
    if t==M+'sSup': return lin(ch(e,'e'))+'^{'+lin(ch(e,'sup'))+'}'
    if t==M+'sSub': return lin(ch(e,'e'))+'_{'+lin(ch(e,'sub'))+'}'
    if t==M+'sSubSup': return lin(ch(e,'e'))+'_{'+lin(ch(e,'sub'))+'}^{'+lin(ch(e,'sup'))+'}'
    if t==M+'rad': return 'sqrt{'+lin(ch(e,'e'))+'}'
    if t==M+'d':
        pr=ch(e,'dPr'); b,en,sep='(',')',','
        if pr is not None:
            for c in pr:
                v=c.get(M+'val')
                if c.tag==M+'begChr': b=v if v is not None else ''
                if c.tag==M+'endChr': en=v if v is not None else ''
                if c.tag==M+'sepChr': sep=v
        return b+sep.join(lin(c) for c in e.findall(M+'e'))+en
    if t==M+'nary':
        pr=ch(e,'naryPr'); op='∫'
        if pr is not None and pr.find(M+'chr') is not None: op=pr.find(M+'chr').get(M+'val')
        return op+'_{'+lin(ch(e,'sub'))+'}^{'+lin(ch(e,'sup'))+'} '+lin(ch(e,'e'))
    if t==M+'func': return lin(ch(e,'fName'))+' '+lin(ch(e,'e'))
    if t==M+'limLow': return lin(ch(e,'e'))+'_{'+lin(ch(e,'lim'))+'}'
    if t==M+'acc': return 'acc{'+lin(ch(e,'e'))+'}'
    if t==M+'bar': return 'bar{'+lin(ch(e,'e'))+'}'
    if t.endswith('Pr'): return ''
    return ''.join(lin(c) for c in e)
out=[]
for p in root.iter(W+'p'):
    s=''
    for el in p:
        if el.tag==M+'oMath': s+=' ⟦'+lin(el)+'⟧ '
        elif el.tag==M+'oMathPara': s+=' ⟦⟦'+' ; '.join(lin(x) for x in el.iter(M+'oMath'))+'⟧⟧ '
        else: s+=''.join(x.text or '' for x in el.iter(W+'t'))
    out.append(s)
open(sys.argv[2],'w',encoding='utf8').write('\n'.join(out)+'\n')
