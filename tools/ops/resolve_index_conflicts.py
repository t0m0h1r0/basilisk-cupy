import re,subprocess
files=subprocess.run(['git','diff','--name-only','--diff-filter=U'],capture_output=True,text=True).stdout.split()
pat=re.compile(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> origin/main\n',re.S)
for p in files:
    s=open(p,encoding='utf-8').read()
    if p=='docs/notes/README.md':
        def f(m):
            rows=(m.group(1)+m.group(2)).splitlines(True)
            assert all(r.startswith('| [1') for r in rows), rows
            seen=[];
            for r in sorted(rows,key=lambda r:int(r[3:6])):
                if r not in seen: seen.append(r)
            return ''.join(seen)
    elif p=='design/README.md':
        f=lambda m: m.group(2)+m.group(1)
    elif p=='README.md':
        f=lambda m: m.group(2).rstrip('\n')+'\n\n'+m.group(1)
    else:
        raise SystemExit('unexpected conflict: '+p)
    s=pat.sub(f,s); assert '<<<<<<<' not in s and '>>>>>>>' not in s
    open(p,'w',encoding='utf-8').write(s); print('resolved',p)
