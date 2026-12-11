import json,re,sys,unicodedata
D=json.load(open('./data/custom/results/uk-top-40-2000-dance.candidates.json'))
def norm(x):
    x=x.replace("&"," and ").replace("+"," and ")
    x=unicodedata.normalize("NFKD",x).encode("ascii","ignore").decode().lower()
    x=re.sub(r"\bthe\b"," ",x)
    return re.sub(r"[^a-z0-9]+","",x)
BADW=r"\b(karaoke|instrumental|acapella|a cappella|acoustic|live|tribute|sped up|slowed|nightcore|reprise|vip|re-?edit|rework|bootleg|megamix|mash-?up|dub|demo|beats?|rerecorded|re-recorded|8-bit|piano|cover)\b"
def parse_line(l):
    a,t=re.split(r"\s+-\s+",l,maxsplit=1); return a,t
def score(line,c):
    a,t=parse_line(line)
    want=norm(t); want_s=norm(re.sub(r"\s*\([^)]*\)\s*$","",t))
    name=c['title']; low=name.lower()
    tn=norm(name)
    # title core match
    core=norm(re.split(r"\s+-\s+|\s*\(",name)[0])
    ok = tn.startswith(want) or tn.startswith(want_s) or core==want_s or core==want or (len(want_s)>3 and want_s in tn[:len(want_s)+3])
    if not ok: return None
    if re.search(BADW,low+" "+(c['album'] or '').lower()) and not re.search(BADW,line.lower()): return None
    sc=0
    d=(c['date'] or '0')[:4]; y=int(d) if d.isdigit() else 0
    if 1999<=y<=2000: sc+=10
    elif y==2001: sc+=6
    elif 1997<=y<=1998: sc+=5
    elif y<=2005: sc+=1
    else: sc-=4
    if c['type']=='single': sc+=3
    elif c['type']=='album': sc+=1
    elif c['type']=='compilation': sc-=3
    if re.search(r"radio|single (version|edit|mix)|7\"|airplay|video edit|hitradio|short",low): sc+=4
    elif re.search(r"remaster",low): sc-=3
    elif re.search(r"extended|club|12\"|original mix|vocal mix|\bmix\b|remix|edit",low): sc-=1
    # remix by someone else unless asked
    if re.search(r"remix|rmx",low) and not re.search(r"remix|rmx",line.lower()): sc-=3
    dur=c['dur']
    if dur>330: sc-=3
    elif dur>280: sc-=1
    elif 150<=dur<=270: sc+=1
    if 'karaoke' in low: sc-=10
    return sc
def best(line):
    out=[]
    for c in D.get(line,[]):
        s=score(line,c)
        if s is not None: out.append((s,c))
    out.sort(key=lambda x:-x[0]); return out
if __name__=="__main__":
    n0,n1=int(sys.argv[1]),int(sys.argv[2])
    for i,l in enumerate(list(D)[n0:n1],n0+1):
        b=best(l)
        if not b: print(f"{i:3d} {l}  ==> NO MATCH ({len(D[l])} cands)"); continue
        s,c=b[0]
        flag='' if (c['date'] or '')[:4] in ('1999','2000') and c['type']!='compilation' else ' ?'
        print(f"{i:3d} {l}  ==> {c['title']} | {c['album']} | {c['type'][:4]} | {c['date']} | {c['dur']}s | sc{s}{flag}")
