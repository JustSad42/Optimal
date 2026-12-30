import tempfile
from vod import fetch, stamp, video_info, canonical_link
import numpy as np,cv2 as cv
from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
from functools import lru_cache
import os
@lru_cache(None)
def catalog():
    with np.load(Path(__file__).with_name('portraits.npz')) as f:return dict(f)
def identify(f):
    roi=f[925:1070,545:825]
    small=cv.resize(roi,(140,73),interpolation=cv.INTER_AREA)
    scores=[]
    for name,ref in catalog().items():
        best=(-1,None,None)
        for size in (17,20,23,26,29):
            icon=cv.resize(ref,(size,size))
            _,score,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(small,icon,cv.TM_CCOEFF_NORMED))
            if score>best[0]:best=(score,545+2*x+size,925+2*y+size,size/23.5)
        scores.append((best[0],name,*best[1:]))
    scores.sort(reverse=True)
    score,name,x,y,scale=scores[0]
    if y<985 or score<.66 or score-scores[1][0]<.055:return 'Unknown',696,1022,1.
    return name,x,y,scale

def normalize(g):
    x,y,w,h=cv.boundingRect(g)
    return (cv.resize(g[y:y+h,x:x+w],(12,18),interpolation=cv.INTER_LINEAR).astype('float32')/255).ravel()
@lru_cache(None)
def digits():
    bank=[]
    for font in ('arialbd','calibrib','segoeuib','tahomabd','segoeui'):
        for size in (13,15,17,19,22):
            face=ImageFont.truetype('C:/Windows/Fonts/'+font+'.ttf',size)
            for cut in (90,150):
                for i in range(10):
                    im=Image.new('L',(36,36));ImageDraw.Draw(im).text((2,0),str(i),255,face)
                    bank.append(normalize(cv.threshold(np.array(im),cut,255,cv.THRESH_BINARY)[1]))
    return np.array(bank)
def game_clock(frame):
    """Read the top-right MM:SS digits on a normalized 1080p frame."""
    gray=cv.cvtColor(frame[5:25,1857:1903],cv.COLOR_BGR2GRAY)
    bw=cv.threshold(gray,132,255,cv.THRESH_BINARY)[1]
    boxes=sorted(cv.boundingRect(c) for c in cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0] if cv.boundingRect(c)[3]>=8)
    if len(boxes)!=4:return None
    result=[]
    for x,y,w,h in boxes:
        if not 8<=h<=13 or not 2<=w<=10:return None
        err=((digits()-normalize(bw[y:y+h,x:x+w]))**2).mean(1)
        if err.min()>.18:return None
        result.append(int(err.argmin()%10))
    a,b,c,d=result
    return 600*a+60*b+c*10+d if c<6 else None

def clock_review(samples):
    runs=[]
    for t,value in samples:
        if value is None:continue
        if runs and value==runs[-1][2] and t-runs[-1][1]<.4:
            runs[-1][1]=t;runs[-1][3]+=1
        else:runs.append([t,t,value,1])
    stable=[r for r in runs if r[3]>=2]
    if len(stable)==1 and stable[0][1]-stable[0][0]>=2.5:return [stable[0][0]],[]
    if len(stable)<2:return [],[]
    spans=[];jumps=[]
    first=prev=stable[0]
    for row in stable[1:]:
        elapsed=row[0]-prev[1]
        change=row[2]-prev[2]
        if change<0 or change>elapsed+1.25 or row[2]-first[2]>row[0]-first[0]+1.45 or row[1]-first[0]>row[2]-first[2]+1.8:
            jumps.append(row[0])
            if prev[1]-first[0]>=1.5:spans.append((first[0],prev[1]))
            first=row
        prev=row
    if prev[1]-first[0]>=1.5:spans.append((first[0],prev[1]))
    return jumps,spans

def clock_warning(samples):
    jumps,spans=clock_review(samples)
    if not jumps:return ''
    options=', '.join(f'{a:.2f}-{b:.2f}s' for a,b in sorted(spans,key=lambda p:p[0]-p[1])[:4])
    return (f'Game clock discontinuity near {jumps[0]:.2f}s. Possible seek, edit or playback speed change. '
            'Missed attacks withheld. Select one continuous fight.'+(' Check '+options if options else ''))

def overhead_level(frame,row):
    if row[8]<1:return None
    x,y=int(row[6]+280),int(row[7]+101)
    level=hud_digits(frame[y-8:y+8,x-8:x+8])
    return level if level is not None and 1<=level<=18 else None


def read_decimal(crop):
    if crop.size==0:return None
    # Only consider baseline-aligned D.DD groups, ignoring the adjacent stat icon.
    gray=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    votes=[]
    for cut in (140,165,115):
        bw=cv.threshold(gray,cut,255,cv.THRESH_BINARY)[1]
        boxes=sorted(cv.boundingRect(c) for c in cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0] if cv.contourArea(c)>=.5)
        for j in range(len(boxes)-3):
            a,point,b,c=boxes[j:j+4]
            glyphs=(a,b,c);height=max(v[3] for v in glyphs)
            if height<7 or point[3]>.45*height or point[1]<a[1]+height*.5:continue
            if min(v[3] for v in glyphs)<.7*height or max(abs(y+h-point[1]-point[3]) for x,y,w,h in glyphs)>3:continue
            if c[0]+c[2]-a[0]>3.65*height:continue
            nums=[]
            for x,y,w,h in glyphs:
                v=normalize(bw[y:y+h,x:x+w])
                errs=((digits()-v)**2).mean(axis=1).reshape(-1,10).min(axis=0)
                if min(errs)>.17:break
                nums.append(int(np.argmin(errs)))
            if len(nums)==3:
                value=nums[0]+nums[1]/10+nums[2]/100
                if .2<=value<=6:votes.append(round(value,2))
    return max(set(votes),key=votes.count) if votes else None
def read_speed(f,profile):
    _,x,y,scale=profile
    # The left stat column is relative to the local portrait, never the target HUD.
    return read_decimal(f[max(0,int(y+6*scale)):int(y+30*scale),int(x-158*scale):int(x-103*scale)])
def stable_rates(samples):
    rates=[];pending=None;count=0
    for t,v in samples:
        if v!=pending:pending=v;count=0;start=t
        count+=1
        if v and count==3 and (not rates or v!=rates[-1][1]):
            rates.append((round(start,3) if rates else 0,v))
    return rates

from tkinterdnd2 import TkinterDnD,DND_FILES,COPY
import threading,queue
import cv2 as cv,numpy as np
cv.setNumThreads(2)
def bar(frame,enemy,strict=False):
    # Find long horizontal HP fills with a dark frame above and below.
    mask=cv.inRange(frame,(12,15,106),(135,113,245)) if enemy else cv.inRange(frame,(10,125,15),(151,255,175))
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((1,5),np.uint8))
    mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((5,6),np.uint8))
    best=0; pos=None
    for c in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(c)
        if not (6<=w<=104 and 5<=h<=15 and y>5 and x>22 and x+95<frame.shape[1]):continue
        if strict:
            if y<9 or h>13:continue
            badge=frame[y-4:y+14,x-21:x-3]
            # Level plaque with dark backing and pale numeral.
            if (badge.max(2)<102).mean()<.52 or (badge.min(2)>135).sum()<3:continue
            b,g,r=badge.astype(float).mean((0,1))
            if (enemy and r<b+8) or (not enemy and b<r+5):continue
        s=frame[y-5:y+15,x:x+95]
        if len(s)!=20:continue
        dark=(s.max(2)<73)
        q=dark[:6].mean(1).max()+dark[14:].mean(1).max()+dark[6:12,w+3:].mean()*.3 if w<91 else dark[:6].mean(1).max()+dark[14:].mean(1).max()
        if q>max(best,1.18):best=q;pos=(x+46,y+5,w)
    return pos

def features(f,old,strict=False):
    hud=f[30:41,148:248].astype(float)
    b,g,r=hud.transpose(2,0,1)
    hp=((r-g>45)&(r>85)).mean(0).sum() if (g>155).sum()>22 else -1
    q=f[987:1021,796:831].astype(float)
    blue=(q[:,:,0]-q[:,:,2]>38).mean()
    f=f[100:910,340:1580]
    e=bar(f,True,strict); p=bar(f,False,strict)
    # Locate long full-health green bars even against pale scenery.
    if not p or p[2]<32:
        mask=cv.inRange(f,(10,155,35),(130,255,185))
        m=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((1,5),np.uint8))
        m=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((5,53),np.uint8))
        for c in cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(c)
            if 55<=w<=100 and 5<=h<=12 and y>6 and (f[y-5:y,x:x+w].max(2)<92).mean()>.23:
                p=(x+46,y+h//2,w);break
    num=yellow=motion=0
    if e:
        x,y,w=e
        yellow=(cv.inRange(f[y-3:y+4,x-46:x+50],(0,143,184),(110,255,255))>0).sum()/7
        roi=f[y+53:y+188,x-102:x+102]
        if roi.size:
            orange=cv.inRange(roi,(20,83,164),(145,201,255))
            black=cv.inRange(roi,(0,0,0),(79,79,86))
            outlined=cv.bitwise_and(orange,cv.dilate(black,np.ones((7,7),np.uint8)))
            groups=cv.dilate(outlined,np.ones((5,8),np.uint8))
            for c in cv.findContours(groups,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
                a,b,w1,h1=cv.boundingRect(c)
                if 21<=w1<=88 and 16<=h1<=48:
                    num=max(num,cv.countNonZero(outlined[b:b+h1,a:a+w1]))
    patch=None
    if p:
        x,y,_=p
        patch=cv.cvtColor(f[y+42:y+160,x-72:x+72],cv.COLOR_BGR2GRAY) if x>72 and y+160<len(f) else None
        if patch is not None and old is not None and patch.shape==old.shape:
            flow=cv.calcOpticalFlowFarneback(old,patch,None,.5,2,13,2,5,1.2,0)
            flow-=np.median(flow.reshape(-1,2),0)
            motion=np.percentile(np.linalg.norm(flow,axis=2),80)
    return (hp,e[2] if e else -1,yellow,num,motion,blue,*(p or (-1,)*3),*(e or (-1,)*3)),patch

@lru_cache(None)
def build_db():
    with np.load(Path(__file__).with_name('buildstats.npz')) as d:
        items=json.loads(str(d['items']))
        icons=d['icons'][:,3:-3,3:-3].astype('float32')
        mask=np.ones((14,14),bool);mask[8:,9:]=False
        icons=icons[:,mask]
        icons-=icons.mean(1,keepdims=True)
        mat=icons.reshape(len(icons),-1)
        mat/=np.maximum(1,np.linalg.norm(mat,axis=1,keepdims=True))
        return json.loads(str(d['stats'])),items,mat,{k:d[k] for k in ('9104','9923','8010')}

def hud_digits(img,decimal=False):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    attempts=[]
    for threshold in (150,125,175):
        bw=cv.threshold(gray,threshold,255,cv.THRESH_BINARY)[1]
        boxes=sorted(cv.boundingRect(c) for c in cv.findContours(bw,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0])
        text=''
        for x,y,w,h in boxes:
            if decimal and h<=4 and w<=4 and y>len(gray)*.54 and text:
                text+='.';continue
            if h<len(gray)*.44 or w<2:continue
            if w/h<=.48:text+='1';continue
            errs=((digits()-normalize(bw[y:y+h,x:x+w]))**2).mean(1).reshape(-1,10).min(0)
            if min(errs)<.2:text+=str(int(errs.argmin()))
        try:attempts.append(float(text))
        except ValueError:pass
    return max(attempts,key=attempts.count) if attempts else None

def hud_build(f,profile):
    name,x,y,scale=profile
    if abs(scale-1)<.05:scale=1.
    def patch(dx,dy,w,h):
        l=round(x+dx*scale);top=round(y+dy*scale)
        roi=f[max(0,top):top+round(h*scale),max(0,l):l+round(w*scale)]
        if not roi.size:return np.zeros((h,w,3),dtype=np.uint8)
        return cv.resize(roi,(w,h))
    level=hud_digits(patch(12,29,18,16))
    if level is not None and not 1<=level<=18:level=None
    db,items,refs,templates=build_db()
    slots=[];names=list(items)
    for i in range(6):
        img=patch(388+(i%3)*36,-40+(i//3)*35,31,31)
        if img[5:25,5:25].mean()<18:continue
        best=0;match='?'
        for padding in (0,1,2):
            a=cv.resize(img[padding:31-padding,padding:31-padding],(20,20))[3:-3,3:-3].astype('float32')
            mask=np.ones((14,14),bool);mask[8:,9:]=False
            a=a[mask];a-=a.mean(0);v=a.ravel();scores=refs@(v/max(1,np.linalg.norm(v)))
            n=int(scores.argmax())
            if scores[n]>best:best=scores[n];match=names[n]
        slots.append(match if best>.55 else '?')
    def similarity(area,key,sizes):
        return max(cv.minMaxLoc(cv.matchTemplate(area,cv.resize(templates[key],(size,size)),cv.TM_CCOEFF_NORMED))[1] for size in sizes)
    rune=similarity(patch(-176,9,25,22),'9104',(13,15,17,19))
    value=hud_digits(patch(-152,11,32,16),True)
    alac=value if rune>.38 and value in [3+1.5*n for n in range(11)] else None
    buffs=patch(24,-91,308,38)
    hob=similarity(buffs,'9923',(20,23,25,27,29))
    return level,tuple(slots),alac,hob,rune,value
def build_rates(hud,shard):

    name=hud['profile'][0]
    db,items,_,_=build_db()
    if name not in db:raise ValueError('Champion unreadable. Enter a manual speed.')
    base,ratio,growth,melee=db[name]
    rows=hud.get('build',[])
    def stable(column,minimum):
        result=[];prev=None;n=0
        for row in rows:
            v=row[column]
            if v!=prev:prev=v;n=0;start=row[0]
            n+=1
            if v is not None and n==minimum and (not result or v!=result[-1][1]):
                result.append((round(start,3),v))
        return result
    levels=stable(1,3);gear=stable(2,3);alacrity=stable(3,3);buff=stable(4,2)
    if not levels or not gear:raise ValueError('Level or inventory unreadable. Enter a manual speed.')
    def value(seq,t,default):
        return next((v for s,v in reversed(seq) if s<=t),default)
    rates=[];notes=[f'{name}   |   Base {base:g}   Ratio {ratio:g}   Growth {growth:g}%   |   Data Dragon 16.24.1',
        f'Attack speed shard: {"10% (selected)" if shard else "0% assumed (not visible)"}. Other hidden modifiers excluded.',
        'Hail of Blades: '+('icon detected' if any(v for _,v in buff) else 'no active icon detected')]
    if not alacrity:notes.append('Alacrity unreadable or absent. No Alacrity bonus assumed.')
    if abs(base-ratio)>.001:notes.append('Uses separate attack speed ratio.')
    last=None
    for t in sorted({0,*[t for t,_ in levels+gear+alacrity+buff]}):
        level=int(value(levels,t,levels[0][1]));inv=value(gear,t,gear[0][1])
        rune=value(alacrity,t,alacrity[0][1] if alacrity else 0)
        active=value(buff,t,False)
        if last==(level,inv,rune,active):continue
        last=level,inv,rune,active
        if '?' in inv:raise ValueError('Unknown item in inventory. Enter a manual speed.')
        bonus=sum(items[k] for k in inv)
        extra=(90 if melee else 60) if active else 0
        growth_pct=growth*(level-1)*(.7025+.0175*(level-1))
        speed=base+ratio*(growth_pct+bonus+rune+extra+10*shard)/100
        speed=round(speed if active else min(3.,speed),6)
        if not rates or speed!=rates[-1][1]:rates.append((t,speed))
        notes.append(f'{t:.2f}s   L{level}   {", ".join(inv) or "Empty"} (+{bonus:g}%)   Alacrity {rune:g}%   HoB +{extra}%   = {speed:.5f}/s')
    return rates,notes

# Bladework. Detection uses only the local player's E slot and buff row.
@lru_cache(None)
def e_icon():
    import base64
    return cv.imdecode(np.frombuffer(base64.b64decode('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'),np.uint8),cv.IMREAD_COLOR)

def fiora_y(frame):
    icon=cv.resize(e_icon(),(38,38))[5:-5,5:-5]
    return 979+cv.minMaxLoc(cv.matchTemplate(frame[965:1040,870:960],icon,cv.TM_CCOEFF_NORMED))[3][1]

def fiora_slot(frame):
    """Fit the default or compact HUD from the center and size of Bladework."""
    matches=[]
    for z in (34,35,38,39,42):
        icon=cv.resize(e_icon(),(z,z))[5:-5,5:-5]
        _,score,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(frame[965:1040,870:960],icon,cv.TM_CCOEFF_NORMED))
        px,py=865+x+z//2,960+y+z//2
        scale=.90 if py>=1010 else 1.
        if abs(px-912)<10 and abs(py-(1014 if scale<1 else 1005))<6:
            matches.append((score,scale))
    return max(matches,default=(0,1.))

def e_sample(frame,profile):
    _,x,y,s=profile
    if abs(s-1)<.05:s=1
    def roi(dx,dy,w,h):
        l=round(x+dx*s);top=round(y+dy*s)
        f=frame[top:top+round(h*s),l:l+round(w*s)]
        return cv.resize(f,(w,h)) if f.size else np.zeros((h,w,3),np.uint8)
    img=roi(193,-39,42,42)
    rank=0
    for j in range(5):
        b,g,r=roi(197+7.35*j,8,6,6).astype(float).transpose(2,0,1)
        if ((r>120)&(g>93)&(r>b+24)).sum()<4:break
        rank+=1
    buff=roi(24,-91,307,38)
    match=max(cv.minMaxLoc(cv.matchTemplate(buff,cv.resize(e_icon(),(z,z)),cv.TM_CCOEFF_NORMED))[1] for z in (22,25,28))
    slot=cv.matchTemplate(img,cv.resize(e_icon(),(42,42))[5:37,5:37],cv.TM_CCOEFF_NORMED).max()
    b,g,r=img.astype(float).transpose(2,0,1)
    cooldown=((b-r>48)&(b>80)&(g>r+22)).mean()>.32 or (img[12:32,9:33].min(2)>205).sum()>26
    return rank,match>.71,slot>.49 and img.mean()>32,bool(cooldown)

def detect_e(samples):
    from collections import Counter
    casts=[];armed=False;prior=False;last=-100
    for i,(t,rank,buff,icon,cd) in enumerate(samples[:-1]):
        if icon and not cd and rank:armed=True
        _,_,b2,_,c2=samples[i+1]
        via_buff=buff and b2 and not prior
        via_slot=armed and cd and c2
        if (via_buff or via_slot) and t-last>4:
            ranks=[s[1] for s in samples[max(i-8,0):i+2] if s[1]]
            if ranks:
                casts.append((round(t,3),Counter(ranks).most_common(1)[0][0]))
                last=t;armed=False
        prior=buff
    return casts

class Speeds(list):
    def __init__(self,base,casts=()):
        super().__init__(sorted(base,key=lambda p:p[0]))
        self.casts=sorted(casts)
    def active(self,t,hits):
        for s,rank in reversed(self.casts):
            if s<=t<s+4:
                return rank if sum(s<=h<t for h in hits)<2 else 0
        return 0
    def at(self,t,hits):
        v=next(v for s,v in reversed(self) if s<=t)
        rank=self.active(t,hits)
        return v+(.69*(.4+.1*rank) if rank else 0)
    def due(self,history,resets):
        t=history[-1];left=1.
        events={s for s,_ in self}|set(resets)|{k for s,_ in self.casts for k in (s,s+4)}
        for end in sorted(s for s in events if s>t):
            v=self.at(t+1e-7,history)
            if (end-t)*v>=left:return t+left/v
            if any(s==end for s,_ in self.casts):return end+.13793/self.at(end,history)
            if end in resets:return end
            left-=(end-t)*v;t=end
        return t+left/self.at(t+1e-7,history)
    def legal(self,t,history):
        return all(not (s<=t<s+.13793/self.at(s,history)-1e-7) for s,_ in self.casts)
    def describe(self,hits):
        if not self.casts:return ['Bladework: no E cast detected.']
        lines=[]
        for s,r in self.casts:
            group=[h for h in hits if s<=h<s+4][:2]
            end=group[-1] if len(group)==2 else s+4
            lines.append(f'E reset {s:.3f}s   Rank {r}   +{40+10*r}% AS   {len(group)}/2 hits   End {end:.3f}s')
        return lines

def strip_e_spikes(rates,casts):
    # HUD speeds can already include the bonus. Remove matched up/down pairs
    # before simulating the two attacks on the observed and ideal timelines.
    rows=list(rates)
    for s,r in casts:
        delta=.69*(.4+.1*r)
        for i in range(1,len(rows)):
            if abs(rows[i][0]-s)>.35 or abs(rows[i][1]-rows[i-1][1]-delta)>.035:continue
            stop=next((j for j in range(i+1,len(rows)) if rows[j][0]<=s+4.4 and abs(rows[j][1]-rows[j-1][1]+delta)<.035),len(rows))
            for k in range(i,stop):rows[k]=(rows[k][0],round(rows[k][1]-delta,4))
            break
    return rows


# Additional combat evidence. All positions use the normalized 1920 x 1080 frame.
CC_NAMES=['','STUNNED','AIRBORNE','ASLEEP','SUPPRESSED','DISARMED','POLYMORPHED','FEARED','CHARMED','TAUNTED','STASIS','BLINDED']
RESET_SLOTS={'Jax':'W','Nasus':'Q','Camille':'Q','Darius':'W'}
@lru_cache(None)
def cc_glyphs():
    out=[]
    for k,text in enumerate(CC_NAMES[1:],1):
        for font in ['arialbd','segoeuib']:
            for size in (12,13,14,15,16,17):
                face=ImageFont.truetype('C:/Windows/Fonts/'+font+'.ttf',size)
                im=Image.new('L',(175,34));ImageDraw.Draw(im).text((1,0),text,255,face)
                out.append((k,np.asarray(im.crop(im.getbbox()))))
    return out

def status_label(patch):
    if not patch.size:return 0
    white=patch.min(axis=2)
    if (white>170).sum()<90 or white.shape[1]<150:return 0
    a=cv.threshold(white,140,255,cv.THRESH_BINARY)[1]
    if max((white>170).sum(1))<22:return 0
    score,k=max((cv.minMaxLoc(cv.matchTemplate(a,ref,cv.TM_CCOEFF_NORMED))[1],k) for k,ref in cc_glyphs() if ref.shape[1]<a.shape[1]) if a.shape[1]>80 and len(a)>15 else (0,0)
    return k if score>.60 else 0

def gold(im):
    b,g,r=cv.split(im.astype('float32'))
    return np.minimum(g-b,r-b).clip(0,130)*((r-g)<85)*(g>105)
@lru_cache(None)
def markers():
    import base64
    m=cv.imdecode(np.frombuffer(base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAACYAAABWCAAAAACGdLuzAAAFbElEQVRIDYXBa2/V9QEA4OdHe057astNaClQw6WsXFwrUGdogUShYZGIQU2WmIiJb3yx+AX8BGYxMSZbjFliTH2hvhA2F9SlCW6BZAiaci8MU04OvYwWoRfaU3t6WU97Tvs/rYnPE34zJuVXhV0jkn5V2DUiaUGFUv2WCA390h7KKT9m8LSlQkO/tIfmlDtm8LSlwmMjshql9HneHqlWS4XHRmQ1SunzvD1SWi0RYhnsdcQn7npTqXEfWCLEMtjriE/c9aZS4z6wRFhdZpcnLfO+cm/oUeWrWxYLq8vs8qRl3h9f7Q09qnx1y2KhPm6jaklf2+QVN1UacNIioT5uo2pJX9vkFTdVGnDSImHDkIyVKm6z3YsuWSmm/bpCYcOQjJUqbrPdiy5ZKab9ukKhZoWNVrnnjAYt2pUp9cjXCoSaFTZa5Z4zGrRoV6bUIxfviwqv9qlTpcOn9mpxUUyJhOR5UeHVPnWqdPjUXi0uiimRkHReRGjpUq3WuI+pOeGajIwKE/rOWxBaulSrNe5jak64JiOjwoS+8xaELZ3YqVEr3tany5CE1SacMi9s6cROjVrxtj5dhiSsNuE//5MXdt7AKgf1XuAF6z3Qa0qVhNQ5eWHnDTNWHdR7AS+s90CvKVUSUs7JCTtvyNpmr8+oqbdZ0oBKZUackhN23jBr216fUVNvs6QBlcqMOCUnrIp7NGLGEb1X2KrFsEFxMcEPt80Jqx7KOdLrCltbDBsUFxP8cNucUDEsb7+upMpaNTIoEnPbRbNCxbB5+7uSNKmRQZGY2y6aFWIZC1Y/MGOrbRJKFLunzaxgQe2P5mzdJqFEsXvOpWUFC/Y7J6ekQa1SA75PyQoW7Hf/ppzfqVVqwPcpWSE+Lu9lK1y4JqfSDrQPyQrxcXkvW+GCa3Iqd6B9SFaw4JBmU9p8Jy+YNiuIONRsSps7fRYLIp5t9rNeY4b/qVAQ8Wyzn/UaM+yu+/rMCyIO7TMuZcq0jIwJE6bPyAoiDu0zLmXKtIyMCROmdbtFEHF4nyEPpcWVYNAjI3p0EkQc3mfIQ2lxJRj0yIieTgQR25oVmVRkVNp/jemUE0Rsa1ZkUpFR6b+JCiKqm62UljJ8SaEgorrZSmmpsxYLItbsNy3Vbt4zurtkBRFr9pv2d3kNSnV3yQoiine4Ku/3lpty66qsIKJ4x1U5v7XBclNuXZUV/KKntiu2zJTr7bKCX/KU7YotM+V6u6zgFzy3Tolxy0y6fllWUGBtP56zTolxy0y6fllWELEh8SMO1EkbE5SYdLlDVrBgg24cUCdtTFBi0uUOWcG8NWt14I/G/CSt1HKDvjQryFtjbQcanzHmJ2mllhv0pVlB3h/c+xcO73bXgGllyvX7xqwgZ8vTPsdhu901YFqZcv3fmBPMOWar9/Cacj3SipRLuHPWnGDOMVu9h9eU65FWpFzCnbPmBLMONpka/TN1R/XrE8RVSDspJ5h1sMnUn1B3VL8+QVyFtJNygqwTag29i/rjOgyKiyt254K8IOuEWkPvov64DoPi4op9bl4wo77Jet0fYvdxV4wqw6A28wLqNVmv+0PsPu6KUWUYbLMgmLFpk8eMfovGY66ZUCbtCxFB3rPfovGYayaUSftCRFCg7rhOwXLJNlHBFuvE/NusuuM6Bcsl20QFGuo9LuMvZlS/rse0Ut9dERXwmsdlpPyD6tf1mFbqrwoEMx7fbI8xrXjLmCKjWhUIZjXuMaYVbxlTZLRVoWDOAWudxEueEHPjtEJBzoG1TuIlT4i5cVqhIG+9eJKnNUl4xyLBgk1JPN0k4R2LBIsdVeUjiwQSlX56ZN5RVT6ySNhYZVK3fgue9KBHof8Dz1vGZk6WBWkAAAAASUVORK5CYII='),np.uint8),0)
    m=cv.resize(m,(18,42)).astype('float32')
    return [m,cv.flip(m,1),cv.resize(cv.rotate(m,0),(54,15)),cv.resize(cv.rotate(m,2),(54,15))]
DIRECTIONS=['','right','left','bottom','top']
def vital(patch):
    if patch.shape[:2]!=(220,240):return 0,0.
    mask=cv.resize(gold(patch),(120,110))
    scores=[]
    for r,(x,y,w,h) in zip(markers(),[(76,17,40,73),(5,17,40,73),(19,66,84,36),(19,4,84,37)]):
        region=mask[y:y+h,x:x+w]
        if (region>55).sum()<55:scores.append(0.);continue
        scores.append(cv.minMaxLoc(cv.matchTemplate(region,r,cv.TM_CCOEFF_NORMED))[1])
    winner=int(np.argmax(scores))
    return (winner+1 if scores[winner]>.38 else 0),scores[winner]

def evidence(f,row,profile):
    x,y,w,X,Y,W=row[6:12];name=profile[0]
    cc=click=direction=strength=0;reset=-1
    if w>0:
        x+=330;y+=100
        cc=status_label(f[y-37:y-6,x-90:x+90])
        area=f[max(0,y-20):y+315,x-340:x+340]
        lime=cv.inRange(area,(0,198,45),(98,255,175))
        points=[cv.boundingRect(c) for c in cv.findContours(lime,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0] if 15<cv.contourArea(c)<145]
        click=int(any(sum(1 for i,j,_,_ in points if abs(a-i)<44 and abs(b-j)<44)>=3 for a,b,_,_ in points))
    if W>0 and name=='Fiora':
        X+=330;Y+=237
        direction,strength=vital(f[Y-110:Y+110,X-120:X+120])
    if name in RESET_SLOTS:
        dx=0 if RESET_SLOTS[name]=='Q' else 49
        box=f[984:1022,794+dx:832+dx].astype(float)
        b,g,r=box.transpose(2,0,1)
        cd=((b-r>48)&(g>r+22)).mean()>.28 or (box[9:30,8:32].min(2)>195).sum()>23
        reset=1 if cd else (0 if box.std(2).mean()>12 else -1)
    return direction,strength,cc,click,reset

def enrich(d):
    if d.shape[1]<18:return d
    for col,minimum in [(13,3),(15,2)]:
        raw=d[:,col].copy()
        for i in range(len(d)):
            a=raw[max(0,i-2):i+3].astype(int)
            counts=np.bincount(a,minlength=2);counts[0]=0
            d[i,col]=counts.argmax() if max(counts)>=minimum else 0
    return d

def intervals(d,col):
    result=[]
    if d.shape[1]<=col:return result
    dt=float(np.median(np.diff(d[:,0])))
    for row in d:
        t,v=row[0],int(row[col])
        if not v:continue
        if result and result[-1][2]==v and t-result[-1][1]<.11:
            result[-1]=(result[-1][0],t+dt,v)
        else:result.append((t,t+dt,v))
    return result

def reset_times(data):
    out=[]
    for i in range(3,len(data)-2):
        if np.all(data[i-3:i,17]==0) and np.all(data[i:i+3,17]==1) and (not out or data[i,0]-out[-1]>1):
            out.append(round(float(data[i,0]),3))
    return out

def camera_step(prev,f):
    # Background features outside the duel, player HUD, minimap and side panels.
    curr=cv.resize(cv.cvtColor(f[128:848,160:1760],cv.COLOR_BGR2GRAY),(640,288),interpolation=cv.INTER_AREA)
    fallback=(curr,(0.,0.,0.))
    if prev is None:return fallback
    mask=np.full_like(curr,255);mask[38:260,200:440]=0;mask[:70,500:]=0;mask[200:,520:]=0
    p=cv.goodFeaturesToTrack(prev,120,.015,11,mask=mask)
    if p is None or len(p)<15:return fallback
    q,ok,err=cv.calcOpticalFlowPyrLK(prev,curr,p,None,winSize=(19,19),maxLevel=2)
    v=(q-p).reshape(-1,2)[(ok.ravel()>0)&(err.ravel()<21)]
    if len(v)<12:return fallback
    mid=np.median(v,0)
    good=v[np.linalg.norm(v-mid,axis=1)<1.8]
    if len(good)<10:return fallback
    dx,dy=np.median(good,0)*2.5
    return curr,(float(dx),float(dy),len(good)/len(p))

def route_sample(frame,row,profile):
    rank=0
    if profile and profile[0]=='Fiora':
        _,x,y,s=profile
        if abs(s-1)<.05:s=1
        for j in range(3):
            a,b=round(x+(248+7.35*j)*s),round(y+8*s)
            patch=frame[b:b+6,a:a+6].astype(float)
            blue,green,red=patch.transpose(2,0,1)
            if ((red>120)&(green>93)&(red>blue+24)).sum()<4:break
            rank+=1
    out=[rank]+[-1]*24
    if row[8]<=0:return out
    x,y=int(row[6]+330),int(row[7]+237)
    left,top=max(0,x-310),max(0,y-300)
    crop=frame[top:y+180,left:x+310]
    if not crop.size:return out
    mask=cv.inRange(crop,(35,28,130),(155,135,235))|cv.inRange(crop,(145,88,15),(255,200,115))
    bars=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((1,24),np.uint8))
    n=1
    for c in cv.findContours(bars,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        a,b,w,h=cv.boundingRect(c)
        if 26<=w<=57 and 2<=h<=5 and b>0 and b+h<len(crop):
            if any(row[j+2]>0 and abs(top+b-row[j+1]-100)<22 and
                   abs(left+a+27-row[j]-340)<75 for j in (6,9)):continue
            rim=crop[[b-1,b+h],a:a+w]
            if rim.mean()>90:continue
            out[n:n+2]=[left+a+27-330,top+b+68-237]
            n+=2
            if n>=len(out):break
    return out

def vital_bonus(age,rank):
    return (.20+.10*rank)*max(0.,1-age/1.85) if age>=0 else 0.

def steer(move,goal,blocks,radius):
    """Choose the closest reachable heading, sweeping against moving unit discs."""
    length=np.linalg.norm(move)
    if length<1e-7:return move,False
    heading=goal/max(np.linalg.norm(goal),1e-9)
    straight=heading*min(length,np.linalg.norm(goal))
    if not blocks:return straight,False
    angles=np.radians([0,15,-15,30,-30,45,-45,60,-60,75,-75,90,-90,110,-110])
    turns=np.array([np.cos(angles),np.sin(angles)]).T
    options=turns@np.array([heading,[-heading[1],heading[0]]])*length
    options=np.vstack((straight,options[1:],options*.5,np.zeros(2)))
    valid=np.ones(len(options),bool)
    for center,end in blocks:
        velocity=options-(end-center)
        t=np.clip((velocity@center)/np.maximum((velocity**2).sum(1),1e-9),0,1)
        closest=center-t[:,None]*velocity
        # Allow escape from already overlapping estimates.
        valid&=(closest**2).sum(1)>=min(radius**2,center@center)-1e-6
    if valid[0]:return straight,False
    if not valid.any():return np.zeros(2),True
    cost=((options-goal)**2).sum(1)
    return options[np.argmin(np.where(valid,cost,np.inf))],True

def route(data,stride,delta,rel,start,hits,candidate,limit,good,clearance):
    ts=data[:,0];offset=np.zeros_like(rel);turns=[0,0];procs=[]
    events={}
    for l,r,v in intervals(data,13):
        k=np.searchsorted(ts,r)-1
        if k<0 or data[k,12]<=0 or data[k,9]<=0:continue
        axis=np.array([(1,0),(-1,0),(0,1),(0,-1)][v-1])
        q=np.any((abs(ts-r)<.16)&(data[:,6]>.68))
        if not (q or any(abs(h-r)<.22 for h in hits)):continue
        if rel[k]@axis<np.linalg.norm(rel[k])*.707107:continue
        events[k]=(axis,q or any(abs(h-r)<.22 for h in candidate),r)
        for h in candidate:
            if l<=h<r-.22 and h not in hits:
                events[int(np.argmin(abs(ts-h)))]=(axis,True,r)
    base=sim=(-100.,0);used=set()
    radius=limit*clearance/280
    def units(i):
        if data.shape[1]<46:return []
        return [(p-data[i,7:9])*[1.,1.35] for p in data[i,22:46].reshape(-1,2) if p[0]>=0]
    for i,t in enumerate(ts[:-1]):
        if i in events:
            axis,available,r=events[i]
            rank=data[i,21] if data.shape[1]>21 else 0
            p=rel[i]+offset[i]
            if t>=r-.22:base=(t,rank)
            if available and r not in used and data[i,12]>0 and p@axis>=np.linalg.norm(p)*.707107 and np.linalg.norm(p)<=limit*1.1:
                sim=(t,rank);used.add(r);procs.append((t,rank))
        if ts[i+1]<=start:continue
        move=stride[i]+delta[i]
        if good[i] and max(data[i:i+2,6])<.68:
            move=move*(1+vital_bonus(t-sim[0],sim[1]))/(1+vital_bonus(t-base[0],base[1]))
            blocks=[]
            if radius and min(data[i:i+2,12])>0:
                blocks.append((-rel[i]-offset[i],stride[i]-rel[i+1]-offset[i]))
            count=len(blocks)
            following=units(i+1)
            for p in units(i):
                if not radius or np.linalg.norm(p-offset[i])>radius+60:continue
                end=min(following,key=lambda a:np.linalg.norm(a+stride[i]-p),default=p-stride[i])+stride[i]
                if np.linalg.norm(end-p)>25:end=p
                blocks.append((p-offset[i],end-offset[i]))
            goal=stride[i]-offset[i]
            if np.linalg.norm(delta[i])>0:goal=move
            requested=move
            move,turn=steer(requested,goal,blocks,radius)
            if turn:
                turns[0]+=1
                if len(blocks)>count and not steer(requested,goal,blocks[:count],radius)[1]:turns[1]+=1
        offset[i+1]=offset[i]+move-stride[i]
    return offset,turns,procs


def path_test(data,hits,candidate,model,limit,recovery=1.,windscale=1.,clearance=70.):
    """Replay changed stops in terrain coordinates, with the recorded enemy path and dash vectors."""
    if data.shape[1]<21 or len(data)<4:return None
    removed=[h for h in hits if not any(abs(h-k)<.002 for k in candidate)]
    added=[h for h in candidate if not any(abs(h-k)<.002 for k in hits)]
    if not added:return None
    ts=data[:,0];dt=np.diff(ts);stretch=np.array([1.,1.35])
    def wind(t,seq):return .13793/model.at(t,seq)*windscale
    start=min(h-wind(h,candidate) for h in added)
    def fraction(t,seq):
        return np.clip((np.minimum(ts[1:],t)-np.maximum(ts[:-1],t-wind(t,seq)))/dt,0,1)
    stride=(np.diff(data[:,7:9],axis=0)-data[1:,18:20])*stretch
    good=(data[1:,20]>.35)&(data[1:,9]>0)&(data[:-1,9]>0)
    good&=np.linalg.norm(stride,axis=1)<limit*.45
    stop=sum((fraction(t,candidate) for t in added),np.zeros_like(dt))
    lost=stride*stop[:,None]
    delta=-lost.copy()
    for h in removed:
        mask=fraction(h,hits)
        nearby=(abs(ts[1:]-h)<.47)&(mask==0)&good&(data[1:,6]<.68)
        if nearby.sum()<3:return None
        walking=np.median(stride[nearby]/dt[nearby,None],axis=0)*dt[:,None]
        # Credit only the unspent portion of a removed stop, never two full strides.
        delta+=recovery*mask[:,None]*(walking-stride)
        good&=np.isfinite(mask)
        if np.any((mask>0)&~good):return None
    if np.any((stop>0)&~good):return None
    rel=(data[:,7:9]-data[:,10:12])*stretch
    offset,turns,procs=route(data,stride,delta,rel,start,hits,candidate,limit,good,clearance)
    def at(t):
        k=int(np.argmin(abs(ts-t)))
        if data[k,9]<1 or data[k,12]<1:return None
        return k,rel[k]+offset[k]
    checks=[];uncertain=[];fail=[]
    for h in candidate:
        if h<start:continue
        t=h-wind(h,candidate)
        pos=at(t)
        if pos is None:
            uncertain.append(f'{h:.2f}s target obscured');continue
        k,p=pos
        distance=float(np.linalg.norm(p));reach=limit*(305/280 if model.active(h,candidate) else 1)
        if h in added:
            checks.append((h,t,distance,reach,float(np.linalg.norm(offset[k]))))
            if np.any((ts>=t)&(ts<=h)&((data[:,6]>.68)|(data[:,15]>0))):fail.append(f'{h:.2f}s blocked')
        if distance>reach:
            if np.linalg.norm(rel[k])>reach and h not in added:uncertain.append(f'{h:.2f}s unreliable bar position')
            else:fail.append(f'{h:.2f}s outside reach')
    vitals=[]
    for l,r,v in intervals(data,13):
        if r<start:continue
        if not (any(abs(h-r)<.22 for h in hits) or np.any((abs(ts-r)<.16)&(data[:,6]>.68))):continue
        # Last visible sample, not a claim that the mark was consumed.
        pos=at(r-np.median(dt))
        if pos is None:uncertain.append(f'{r:.2f}s vital occluded');continue
        k,p=pos
        axis=np.array([(1,0),(-1,0),(0,1),(0,-1)][v-1])
        def angle(vec):return float(np.degrees(np.arccos(np.clip(vec@axis/max(1,np.linalg.norm(vec)),-1,1))))
        old,new=angle(rel[k]),angle(p)
        vitals.append((r,DIRECTIONS[v],old,new))
        early=any(l<=t<r-.22 for t,_ in procs)
        if old<=45 and new>45 and not early:fail.append(f'{r:.2f}s loses {DIRECTIONS[v]} side')
        if old>45:uncertain.append(f'{r:.2f}s original side unclear')
        for h in added:
            if l<=h<r-.21 and at(h) is not None and angle(at(h)[1])<=45:
                uncertain.append(f'{h:.2f}s may trigger vital early')
    return dict(turns=turns,procs=procs,offset=offset,checks=checks,vitals=vitals,failed=fail,unknown=uncertain,
                lost=float(np.linalg.norm(lost,axis=1).sum()),net=float(np.linalg.norm(offset[-1])),
                wind=sum(wind(h,candidate) for h in added)-sum(wind(h,hits) for h in removed))

def walk_review(data,hits,proposal,model,limit):
    if len(proposal)<=len(hits):return None,[]
    full=path_test(data,hits,proposal,model,limit)
    if full is None:return None,['Movement: insufficient terrain tracking. Treat this as a timing ceiling only.']
    trials=[path_test(data,hits,proposal,model,limit,recovery=r) for r in (0,.5,.75,1.)]
    def verdict(z):
        if not z:return 'unknown'
        if z['failed']:return 'fails'
        if z['unknown']:return 'uncertain'
        return 'fits'
    verdicts=[verdict(z) for z in trials]
    status='conditional' if len(set(verdicts))>1 else verdicts[-1]
    full['status']=status
    lines=[f'Movement: {status}. Net extra windup {1000*full["wind"]:.0f} ms. Check freed walking time below.',
           'Walking during the removed windup (fraction of nearby walking speed):']
    for fraction,z in zip((0,.5,.75,1.),trials):
        if not z:continue
        reason=', '.join(z['failed']+z['unknown'])
        lines.append(f'  {fraction:4.0%}   {verdict(z)}   {z["net"]:.0f} px final displacement   {reason}'.rstrip())
    lines.append('Full walking scenario, projected onto the 1080p ground plane:')
    for h,t,dist,reach,lag in full['checks']:
        lines.append(f'  Attack {h:.3f}s   windup {t:.3f}s   separation {dist:.0f}/{reach:.0f} px   position change {lag:.0f} px')
    for t,side,old,new in full['vitals']:
        lines.append(f'  {t:.2f}s   {side} vital   angle from center {old:.0f} to {new:.0f} degrees (45 degree side estimate)')
    if not full['vitals']:lines.append('  No later visible vital endpoints available for comparison.')
    lines.append('The mint dot is the full-walking estimate. Amber shows half speed during the freed windup. Fixed enemy path and dash vectors. Local routing around visible units only. No terrain mesh or opponent reactions.')
    lines.append(f"  Collision changed {full['turns'][0]} steps including {full['turns'][1]} from minion estimates.")
    lines.append("  Estimated vital speed boosts (linear decay over 1.85s): "+(", ".join(f"{t:.2f}s +{20+10*r:.0f}%" for t,r in full['procs']) or "none"))
    for radius in (0,55,85):
        z=path_test(data,hits,proposal,model,limit,clearance=radius)
        lines.append(f"  Full walking, {radius} unit clearance: {verdict(z)}   "+", ".join(z['failed']+z['unknown']))
    full['half']=trials[1]['offset']
    return full,lines

def analyze(path,a,b,offset=0,hud=None,stop=None):
    cap=cv.VideoCapture(path)
    fps=cap.get(cv.CAP_PROP_FPS)
    a=max(a,offset)
    if a>offset:cap.set(cv.CAP_PROP_POS_MSEC,(a-offset)*1000)
    stride=max(1,round(fps/20))
    rows=[];old=None;scene=None
    for i in range(int((b-a)*fps)):
        if stop and stop.is_set():
            cap.release();raise InterruptedError
        if not cap.grab():break
        if i%stride:continue
        ok,f=cap.retrieve()
        if not ok:break
        f=cv.resize(f,(1920,1080))
        row,old=features(f,old,stop is not None)
        if hud is not None:
            if len(rows)%2==0:
                hud.setdefault('clock',[]).append((a+i/fps,game_clock(f)))
            if not hud.get('profile') or (hud['profile'][0]=='Unknown' and len(rows) in (10,40,80)):
                hud['profile']=identify(f)
            if hud['profile'][0]=='Unknown' and len(rows)%2==0:
                # The default E icon remains visible under many player control bars.
                score,scale=fiora_slot(f)
                if hud.get('slot_scale')!=scale:hud['icon_streak']=0
                hud['slot_scale']=scale
                hud['icon_streak']=hud.get('icon_streak',0)+1 if score>.80 else 0
                if hud['icon_streak']>=3:
                    hud['profile']=('Fiora',720,1033 if fiora_y(f)>1014 else 1028,.90) if scale<1 else ('Fiora',696,1022,1.)
                    hud['icon_id']=True
            if hud['profile'][0]=='Fiora' and hud['profile'][3]==.90:
                q=f[996:1027,809:840].astype(float)
                row=(*row[:5],(q[:,:,0]-q[:,:,2]>38).mean(),*row[6:])
            if hud['profile'][0]=='Fiora':hud.setdefault('e',[]).append((a+i/fps,*e_sample(f,hud['profile'])))
            if len(rows)%2==0:
                hud.setdefault('samples',[]).append((a+i/fps,read_speed(f,hud['profile'])))
                if hud['profile'][0]!='Unknown':
                    level,gear,rune,hob,_,_=hud_build(f,hud['profile'])
                    if level is None:
                        level=overhead_level(f,row)
                        if level:hud['bar_level']=True
                    hud.setdefault('build',[]).append((a+i/fps,level,gear,rune,hob>.72))
        scene,step=camera_step(scene,f)
        rows.append((a+i/fps,*row,*evidence(f,row,hud['profile'] if hud else ('Unknown',)),*step,*route_sample(f,row,hud.get("profile") if hud else None)))
    cap.release()
    return enrich(np.array(rows))

def infer(d,rates,resets,fiora=True):
    if len(d)<4: return [],[]
    times,hp,barlen,damage,nums,moves,blue=d[:,:7].T
    candidates=[];trace=[]
    for i,t in enumerate(times):
        pre=(times>=t-.22)&(times<t)
        post=(times>=t)&(times<=t+.26)
        if not pre.any():continue
        drop=0
        if hp[i]>=0 and np.any(hp[pre]>=0) and np.any(hp[post]>=0):
            before=np.median(hp[pre & (hp>=0)])
            after=np.median(hp[post & (hp>=0)])
            if before-hp[i]>=2:drop=before-after
        flash=damage[i]>=2 and max(damage[(times>=t-.12)&(times<t)],default=0)<2
        if not flash and drop<5:continue
        n=max(nums[post]);m=max(moves[post|pre])
        if n<105 and m<4:continue
        # Fiora Q icon turns from the blue dash phase to normal cooldown.
        q=fiora and max(blue[(times>=t-.18)&(times<=t)])>.68 and blue[i]<.60
        weight=3*flash+min(max(drop,0)/6,1.5)+min(n/260,1)+min(m/7,1)
        candidates.append((weight,t,q,flash,drop,n,m))
    if isinstance(rates,Speeds):resets=list(resets)+[t for t,_ in rates.casts]
    hits=[]
    for weight,t,q,flash,drop,n,m in sorted(candidates,reverse=True):
        if any(abs(t-u)<.17 for u,*_ in trace):continue
        rate=[v for s,v in sorted(rates,key=lambda z:z[0]) if s<=t][-1] if rates else None
        if isinstance(rates,Speeds):rate=rates.at(t,hits)
        conflict=any(abs(t-u)<(.79/rate if rate else .36) and not any(min(t,u)<s<=max(t,u) for s in resets) for u in hits)
        status='Q?' if q else 'close' if conflict else 'hit'
        if status=='hit':hits.append(t)
        trace.append((t,status,flash,drop,n,m))
    if isinstance(rates,Speeds) and rates.casts:
        accepted=[]
        for t in sorted(hits):
            if accepted and t<rates.due(accepted,resets)-.16 and not any(accepted[-1]<s<=t for s in resets):
                trace=[(u,'close' if u==t else label,*v) for u,label,*v in trace]
            else:accepted.append(t)
        hits=accepted
    return sorted(hits),sorted(trace)

import tkinter as tk, subprocess as sp, json, math, time
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image,ImageTk
from io import BytesIO
from fractions import Fraction

def recover_gear(rows):
    """Fill occluded slots only within the same short, unchanged inventory layout."""
    from collections import Counter
    result=list(rows)
    for i,(t,level,gear,rune,hob) in enumerate(rows):
        if '?' not in gear:continue
        restored=list(gear)
        for k,item in enumerate(gear):
            if item!='?':continue
            votes=Counter()
            for direction in (1,-1):
                j=i+direction
                while 0<=j<len(rows) and abs(rows[j][0]-t)<=8:
                    other=rows[j][2]
                    if len(other)!=len(gear) or any(a!=b and '?' not in (a,b) for a,b in zip(gear,other)):break
                    if other[k]!='?':votes[other[k]]+=1
                    j+=direction
            if len(votes)==1 and sum(votes.values())>=5:restored[k]=next(iter(votes))
        result[i]=(t,level,tuple(restored),rune,hob)
    return result

def auto_scan(path,a,b,offset,manual=None,resets=(),override=None,shard=False,details=None,stop=None,context=None):
    hud={}
    data=analyze(path,a,b,offset,hud,stop)
    if len(data)<4:raise ValueError('Could not decode enough video frames.')
    warning=clock_warning(hud.get('clock',[]))
    if warning:raise ValueError(warning)
    name=hud['profile'][0]
    if context is not None:context.update(data=data,name=name)
    fiora=(name=='Fiora') if override is None else override
    rates=manual or stable_rates(hud['samples'])
    source='Manual' if manual else 'HUD'
    if not rates:
        try:rates,notes=build_rates(hud,shard)
        except ValueError as original:
            if stop is None or 'Unknown item' not in str(original):raise
            restored=recover_gear(hud['build'])
            if context is not None:context['hud']=dict(hud,build=restored)
            try:rates,notes=build_rates(dict(hud,build=restored),shard)
            except ValueError:raise ValueError(f'{name} detected. {original}') from original
            notes.append('Recovered covered inventory icons using matching nearby frames. Verify items.')
        source='Build estimate'
    else:
        notes=['Speed source: '+source,'Hail of Blades: '+('icon detected' if any(r[4] for r in hud.get('build',[])) else 'no active icon detected')]
    casts=detect_e(hud.get('e',[])) if fiora else []
    rates=Speeds(strip_e_spikes(rates,casts) if source=='HUD' else rates,casts)
    rates.auto_resets=reset_times(data) if name in RESET_SLOTS else []
    if name in RESET_SLOTS:
        resets=sorted(set(list(resets)+rates.auto_resets))
        notes.append(name+' '+RESET_SLOTS[name]+' reset candidates: '+str(rates.auto_resets))
    if hud.get('icon_id'):notes.append('Fiora identified from the E icon. Check champion and HUD scale.')
    if hud.get('bar_level'):notes.append('Used overhead level readings where the HUD level was hidden.')
    if details is not None:details.extend(notes)
    return data,infer(data,rates,resets,fiora),rates,fiora,name,source

def coaching(data,hits,plan,gaps,windows,limit,model,resets,fiora):
    ts=data[:,0];dt=float(np.median(np.diff(ts)))
    vitals=intervals(data,13) if fiora else []
    cc=intervals(data,15)
    events=[];losses=[];cancels=[];replace=[]
    for t in hits:
        near=data[(ts>=t-.10)&(ts<t+.24)]
        before=data[(ts>=t-.22)&(ts<t-.03),2]
        after=data[(ts>=t+.04)&(ts<t+.25),2]
        before=before[before>0];after=after[after>0]
        drop=np.median(before)-np.median(after) if len(before) and len(after) else 0
        if 3<=drop<=24:losses.append(float(drop)/94*100)
        if not len(near):continue
        evidence=[name for name,yes in [('bar flash',near[:,3].max()>=2),('bar drop',drop>=3),('digits',near[:,4].max()>=105),('motion',near[:,5].max()>=4)] if yes]
        events.append((t,'Hit',str(len(evidence))+'/4 cues   '+', '.join(evidence)))
    for l,r,v in cc:events.append((l,'CC',CC_NAMES[v]+' until %.2fs'%r))
    protected=set()
    for l,r,v in vitals:
        z=data[(ts>=l)&(ts<r)&(data[:,9]>0)&(data[:,12]>0)]
        if not len(z):continue
        dx=z[:,7]-z[:,10];dy=1.35*(z[:,8]-z[:,11])
        align=[dx,-dx,dy,-dy][v-1]/np.maximum(1,np.hypot(dx,dy))
        n=min(3,len(z))
        toward=np.median(align[-n:])>np.median(align[:n])+.22 and np.median(align[-n:])>.60
        endhit=next((t for t in hits if abs(r-t)<.21),None)
        if endhit is not None:protected.add(endhit)
        events.append((l,'Vital',DIRECTIONS[v]+f' to {r:.2f}s'+(' / moving toward side' if toward else '')+(' / ends near hit' if endhit is not None else '')))
    # Compare pre-impact flow with uncompleted motion bursts followed by a move command.
    def signature(t):
        return np.interp(t+np.arange(-.2,.001,.05),ts,data[:,5])
    examples=[signature(t) for t in hits]
    if data.shape[1]>16:
        for h,k,due,u,_ in gaps:
            for i in np.where((ts>due-.14)&(ts<k-.4)&(data[:,16]>0))[0]:
                t=ts[i]
                if i<5 or data[i-1,16] or (cancels and t-cancels[-1]<.45):continue
                part=data[i-4:i+6]
                if len(part)<9 or part[:,15].any() or (fiora and np.max(part[:,6])>.68) or max(part[:,3])>2:continue
                dist=np.hypot(part[:,7]-part[:,10],1.35*(part[:,8]-part[:,11]))
                if min(part[:,9])<1 or min(part[:,12])<1 or np.median(dist)>limit:continue
                sig=signature(t)
                if np.ptp(sig)<1.25 or max(sig)<4.7 or np.median(part[5:,5])>max(sig)-.7:continue
                sims=[np.corrcoef(sig,v)[0,1] for v in examples if np.ptp(v)>.5]
                if sims and max(sims)>.82:
                    cancels.append(t);events.append((t,'Cancel?','Windup-like motion, movement cue and no impact'))
    # Find a concrete alternative without retiming every attack in the fight.
    for i in range(1,len(hits)-1):
        hist=list(hits[:i]);extra=[]
        for _ in range(2):
            due=model.due(hist,resets)
            t=next((max(l,due) for l,r in windows if r>due and max(l,due)<hits[i+1]),None)
            if t is None:break
            hist.append(t);extra.append(t)
        if len(extra)==2 and model.due(hist,resets)<=hits[i+1]+.001 and hits[i] not in protected and not model.casts:
            replace.append((hits[i],*extra))
    for t,r in model.casts:events.append((t,'Reset',f'Fiora E{r}'))
    for t in resets:events.append((t,'Reset','Basic attack timer'))
    for h,k,_,u,_ in gaps:
        if k-u>.08:events.append((u,'Delay',f'{k-u:.2f}s until hit at {k:.2f}s'))
    events.sort()
    return events,replace,losses,cancels

def explain(data,hits,plan,gaps,windows,limit,model,resets,fiora):
    events,replace,losses,cancels=coaching(data,hits,plan,gaps,windows,limit,model,resets,fiora)
    extra=max(0,len(plan)-len(hits))
    lines=[f'Possible cancellations: {len(cancels)}   |   Detected CC intervals: {len(intervals(data,15))}   |   Vital markers: {len(intervals(data,13)) if fiora else 0}']
    for old,a,b in replace:
        lines.append(f'Timing test: replace {old:.3f}s with {a:.3f}s and {b:.3f}s. All other hit times stay fixed.')
    if len(losses)>=3:
        lines.append(f'Rough damage proxy: {extra} extra x {np.median(losses):.1f}% median observed enemy health loss = {extra*np.median(losses):.1f}% max HP. Includes overlapping damage and heals.')
    lines+=['Event review   /   Cue counts are evidence, not probabilities.']+[f'{t:6.2f}   {kind:8} {msg}' for t,kind,msg in events]
    lines.append('CC uses English status labels. Cancellations and vital movement are possible visual matches only. Hidden actions and intent cannot be confirmed.')
    return lines

def menu_visible(frame):
    # Broad navy backing behind the item shop, sampled away from chat.
    roi=frame[196:712:8,470:1350:8]
    blue,green,red=roi.mean((0,1))
    return (roi.max(2)<65).mean()>.82 and blue>red+10

def merge_fights(events,duration):
    spans=[]
    for t in events:
        if spans and t-spans[-1][1]<=5 and t-spans[-1][0]<110:
            spans[-1][1]=t;spans[-1][2]+=1
        else:spans.append([t,t,1])
    result=[]
    for a,b,n in spans:
        if n<2:continue
        start=max(0,round(a-2.5,2))
        end=min(duration,round(b+2.5,2))
        if result:start=max(start,result[-1][1])
        if end>start:result.append((start,end))
    return result

def split_events(events,clocks,duration):
    cuts=[0.]
    known=None
    for i,(t,value) in enumerate(clocks[:-1]):
        if value is None or clocks[i+1][1]!=value:continue
        if known and (value<known[1] or value-known[1]>t-known[0]+1.5):
            cuts.append(t)
        known=t,value
    cuts.append(duration)
    spans=[]
    for left,right in zip(cuts,cuts[1:]):
        for a,b in merge_fights([e for e in events if left<=e<right],right):
            if b-max(a,left)>=1.5:spans.append((round(max(a,left),2),round(b,2)))
    return spans

def burst_trade(history,t,player,enemy):
    # An opponent may become visible just after the first damage frame.
    if not player or not enemy or np.hypot(player[0]-enemy[0],player[1]-enemy[1])>400:return False
    return any(0<t-u<=.72 and p[2]-player[2]>=18 and
               np.hypot(p[0]-player[0],p[1]-player[1])<75 for u,p in history)

def find_fights(path,offset,duration,notify=lambda msg:None,stop=None):
    cap=cv.VideoCapture(path);fps=cap.get(cv.CAP_PROP_FPS)
    if not fps:raise ValueError('Cannot decode the selected video.')
    step=max(1,round(fps/3));events=[];clocks=[];prior=None;history=[]
    try:
        i=0
        while cap.grab():
            i+=1
            if (i-1)%step:continue
            if stop and stop.is_set():raise InterruptedError
            ok,frame=cap.retrieve()
            if not ok:continue
            t=offset+(i-1)/fps
            if (i-1)%(step*12)==0:notify(f'Scanning   {stamp(t)} / {stamp(duration)}    {min(100,100*t/duration):.1f}%')
            frame=cv.resize(frame,(1920,1080))
            clocks.append((t,game_clock(frame)))
            if menu_visible(frame):
                history.clear();prior=None
                continue
            roi=frame[100:910,340:1580]
            p=bar(roi,False,True);e=bar(roi,True,True)
            if not prior and burst_trade(history,t,p,e):events.extend([t,t])
            if p:history=(history+[(t,p)])[-2:]
            if not p or not e or np.hypot(p[0]-e[0],p[1]-e[1])>610:
                if prior and t-prior[0]>.7:prior=None
                continue
            if prior and (prior[1]-p[2]>3 or prior[2]-e[2]>3):
                events.append(t)
                # A short trade may have just one large drop on a stable player bar.
                if prior[1]-p[2]>=15 and np.hypot(p[0]-prior[3],p[1]-prior[4])<95:
                    events.append(prior[0])
            prior=(t,p[2],e[2],p[0],p[1])
        if i/fps+offset<duration-max(3,duration*.01):
            raise ValueError('Decoder stopped before the end. Try a fresh recording.')
    finally:cap.release()
    return split_events(sorted(events),clocks,duration)

def fight_result(path,offset,span,stop):
    a,b=span
    context={}
    rec=dict(start=a,end=b,status='Review',champion='',hits=None,extra=None,report='')
    try:
        notes=[]
        data,(hits,trace),rates,fiora,name,source=auto_scan(path,a,b,offset,details=notes,stop=stop,context=context)
        rec.update(champion=name,hits=[round(float(t),3) for t in hits],speed_source=source)
        rec['report']='\n'.join(notes)+'\n'
        if len(hits)>1 and max(np.diff(hits))>4:
            rec['report']+='Extended gap between hits. Check for disengagement or target changes. Split the fight before scoring.'
            return rec
        summary=assessment(data,hits,rates,[],fiora)
        rec['report']+=summary
        plan=opportunities(data,hits,rates,[],fiora)[0]
        if not summary.startswith('Uncertain') and not any('Movement: '+v in summary for v in ('fails','uncertain','conditional','insufficient')):
            rec.update(status='Estimate',extra=max(0,len(plan)-len(hits)))
    except InterruptedError:raise
    except Exception as exc:
        rec['report']+=str(exc) or type(exc).__name__
        if rec['hits'] is None and 'data' in context:
            rec['champion']=context['name']
            data=context['data']
            _,trace=infer(data,[],[],context['name']=='Fiora')
            cues=[round(float(t),3) for t,label,flash,drop,n,m in trace if label=='hit' and flash and n>=100]
            rec['damage_cues']=cues
            rec['report']+='\nUnclassified damage flashes (seconds): '+(', '.join(map(str,cues)) or 'none')
            if 'hud' in context:
                rec['report']+=speed_scenarios(data,context['hud'])
    return rec

def speed_scenarios(data,hud):
    # Preserve uncertainty. Neither scenario contributes to scored totals.
    if hud['profile'][0]!='Fiora':return ''
    rows=[(t,l,tuple(k for k in g if k!='?'),r,h) for t,l,g,r,h in hud['build']]
    try:base,_=build_rates(dict(hud,build=rows),False)
    except ValueError:return ''
    casts=detect_e(hud.get('e',[]))
    lines=['Unverified scenarios for hidden item attack speed. These are examples, not bounds.']
    for bonus in (0,30):
        rates=Speeds([(t,v+build_db()[0]['Fiora'][1]*bonus/100) for t,v in base],casts)
        hits,_=infer(data,rates,[])
        reason='too few hits or interrupted engagement'
        if len(hits)>=3 and max(np.diff(hits))<=4:
            try:
                plan=opportunities(data,hits,rates,[])[0]
                reason=f'{len(plan)} timing ceiling'
            except ValueError as exc:reason=str(exc)
        lines.append(f'+{bonus}% assumed from unread items, {len(hits)} hit candidates, {reason}')
    return chr(10)+chr(10).join(lines)

def batch(path,notify,emit,stop):
    offset,duration=video_info(path)
    spans=find_fights(path,offset,duration,notify,stop)
    notify(f'Found {len(spans)} candidate fights. Analyzing each interval...')
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        def check(span):
            if stop.is_set():raise InterruptedError
            return fight_result(path,offset,span,stop)
        for i,rec in enumerate(pool.map(check,spans)):
            if stop.is_set():raise InterruptedError
            emit(rec)
            notify(f'Analyzed {i+1} / {len(spans)} fights')
    return len(spans)


def opportunities(data,hits,rates,resets,fiora=True,scale=1.,lock=True,details=False):
    # Compare the same first-to-last hit interval as simple mode.
    if len(hits)<2:raise ValueError('At least two reviewed hits are needed for automatic range scoring.')
    if any(not .01<=v<=20 for s,v in rates):raise ValueError("Check attack speeds.")
    resets=sorted(set(list(resets)+getattr(rates,'auto_resets',[])))
    ts=data[:,0];dt=float(np.median(np.diff(ts)))
    x,y,w,X,Y,W=data[:,7:13].T
    visible=(w>0)&(W>0)
    dist=np.where(visible,np.hypot(x-X,1.35*(y-Y)),np.nan)
    model=rates if isinstance(rates,Speeds) else Speeds(rates)
    def wind(t):return (.13793 if fiora else .18)/model.at(t,hits)
    def ready(t):return model.due([h for h in hits if h<t]+[t],resets)
    # Smooth single-frame errors without bridging missing targets.
    smooth=dist.copy()
    for i in range(1,len(dist)-1):
        if visible[i]:smooth[i]=np.median(dist[i-1:i+2][visible[i-1:i+2]])
    sample=[]
    for h in hits:
        near=smooth[np.abs(ts-(h-wind(h)))<=.08]
        near=near[np.isfinite(near)]
        if len(near):sample.append(float(np.median(near))/(305/280 if model.active(h,hits) else 1))
    if len(sample)<3:raise ValueError('Too few tracked attack starts. Enter eligible windows manually.')
    limit=np.clip(max(sample)*1.06,150,230)*scale
    close=visible&(smooth<=limit*np.array([305/280 if model.active(t,hits) else 1 for t in ts]))
    casting=(data[:,6]>.68)&fiora&lock
    if data.shape[1]>15:casting|=data[:,15]>0
    # Half-open intervals of potential impact times after a visible windup.
    eligible=[]
    for i,t in enumerate(ts):
        j=i-max(1,round(wind(t)/dt))
        if j>=0 and model.legal(t,hits) and close[j] and visible[j:i+1].all() and not casting[j:i+1].any():
            eligible.append((t-dt/2,t+dt/2))
    windows=[]
    for l,r in eligible:
        if windows and l<=windows[-1][1]+1e-6:windows[-1]=(windows[-1][0],r)
        else:windows.append((l,r))
    # An observed hit is evidence for this instant even if a bar was obscured.
    choices=sorted(windows+[(h,h+.00001) for h in hits])
    def next_hit(hist):
        due=model.due(hist,resets)
        if not model.casts:
            return next((max(l,due) for l,r in choices if r>due and max(l,due)<=hits[-1]+1e-6),None)
        for i in range(max(0,np.searchsorted(ts,due-dt/2)),len(ts)):
            t=max(due,ts[i]-dt/2)
            if t>hits[-1]+1e-6:break
            if not model.legal(t,hist):continue
            j=i-max(1,round(.13793/model.at(t,hist)/dt))
            radius=limit*(305/280 if model.active(t,hist) else 1)
            if j>=0 and smooth[j]<=radius and visible[j:i+1].all() and not casting[j:i+1].any():return t
            if any(due<=h<=ts[i]+dt/2 and model.legal(h,hist) for h in hits):return next(h for h in hits if due<=h<=ts[i]+dt/2 and model.legal(h,hist))
        return None
    plan=[hits[0]]
    while True:
        u=next_hit(plan)
        if u is None:break
        plan.append(u)
    gaps=[]
    for i,(h,k) in enumerate(zip(hits,hits[1:])):
        hist=hits[:i+1];u=next_hit(hist)
        gaps.append((h,k,ready(h),u if u is not None and u<k else k,bool(u is not None and model.due(hist+[u],resets)<=k+.001)))
    if len(plan)<len(hits):
        raise ValueError(f'{len(hits)} hits exceed the modeled ceiling of {len(plan)}. Check speed, resets and hit labels. Efficiency withheld.')
    margin=model.due(plan,resets)-hits[-1]
    result=plan,gaps,windows,limit,margin,dt
    return result+((visible,close,casting,wind,ready),) if details else result

def disputed_hits(hits,trace):
    """Find independent damage cues rejected by the assumed attack cadence."""
    if len(hits)<2:return []
    return [t for t,label,flash,drop,n,m in trace
            if label=='close' and hits[0]<t<hits[-1] and flash and (drop>=4 or n>=150)
            and min(abs(t-h) for h in hits)>.35]

def assessment(data,hits,rates,resets,fiora):
    plan,gaps,windows,limit,margin,dt=opportunities(data,hits,rates,resets,fiora)
    n=len(plan);m=len(hits)
    lines=[f'Timing ceiling  |  {m} observed / {n} estimated  |  {max(0,n-m)} potential extra  |  {100*m/n:.0f}%',
           f'{sum(g[-1] for g in gaps)} gaps fit another attack without moving adjacent hits.']
    if n>m:
        conflicts=disputed_hits(hits,infer(data,rates,resets,fiora)[1])
        if conflicts:
            lines.insert(0,'Uncertain count. Review conflicting damage at '+', '.join(f'{t:.2f}s' for t in conflicts)+'. Check attack speed, resets and ability damage before counting a miss.')
    if fiora and isinstance(rates,Speeds):lines[1:1]=rates.describe(hits)
    if 0<margin<=dt:lines.append(f'Borderline: another cooldown ends {margin*1000:.0f} ms late (sample interval {dt*1000:.0f} ms).')
    lines+=explain(data,hits,plan,gaps,windows,limit,rates if isinstance(rates,Speeds) else Speeds(rates),sorted(set(list(resets)+getattr(rates,'auto_resets',[]))),fiora)
    _,alternatives,_,_=coaching(data,hits,plan,gaps,windows,limit,rates if isinstance(rates,Speeds) else Speeds(rates),resets,fiora)
    if alternatives and len(plan)==len(hits)+1:
        old,left,right=alternatives[0]
        replay=sorted([t for t in hits if t!=old]+[left,right])
        lines.append('Replay model (keeps other hits fixed): '+', '.join(f'{t:.3f}' for t in replay))
    else:replay=plan
    if fiora:
        _,movement=walk_review(data,hits,replay,rates if isinstance(rates,Speeds) else Speeds(rates),limit)
        lines+=movement
    lines+=['Earliest estimated schedule: '+', '.join(f'{t:.3f}' for t in plan),
            'Prior hit   Next hit   Ready for hit   Earliest hit   Delay']
    for h,k,due,u,extra in gaps:
        lines.append(f'{h:8.3f}   {k:8.3f}     {due:8.3f}       {u:8.3f}    {max(0,k-u):.3f}s')
    lines+=['Eligible impacts (seconds): '+', '.join(f'{l:.2f}-{r:.2f}' for l,r in windows if l<hits[-1] and r>hits[0]),
            f'Range inferred from bar positions ({limit:.0f} adjusted pixels). Cooldown and windup estimated.',
            'Timing alone cannot prove a mistake. Hidden control effects, targeting and input timing are unknown.']
    return chr(10).join(lines)


def run(*args):
    p=sp.run(args,stdout=sp.PIPE,stderr=sp.PIPE,creationflags=0x08000000)
    if p.returncode: raise ValueError(p.stderr.decode(errors='replace')[-350:])
    return p.stdout

def detect(x,seeds,threshold,gap=.18):
    # Spectral changes in 10 ms steps, normalized against the clip background
    y=np.lib.stride_tricks.sliding_window_view(x,320)[::160]
    a=np.log1p(abs(np.fft.rfft(y*np.hanning(320)))[:,2:146].reshape(len(y),36,4).mean(2)*500)
    a-=a.mean(0)
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),.01)
    windows=np.lib.stride_tricks.sliding_window_view(a,20,axis=0)
    scores=np.zeros(len(windows))
    for t in seeds:
        i=round(t*100)-5
        if 0<=i<len(windows):
            scores=np.maximum(scores,np.einsum('ijk,jk->i',windows,windows[i])/20)
    found=list(seeds)
    for i in np.argsort(-scores):
        if scores[i]<threshold: break
        t=(i+5)/100
        if all(abs(t-s)>gap for s in found): found.append(t)
    return sorted(found)

def score(start,end,rates,allowed,hits,resets):
    # Half-open windows. Cooldown progresses even when targets leave range.
    resets=sorted(set(list(resets)+getattr(rates,'auto_resets',[])))
    if not (0<=start<end) or not allowed: raise ValueError('Check the interval and eligible windows.')
    if any(not math.isfinite(v) or not .01<=v<=20 for t,v in rates): raise ValueError('Check attack speeds.')
    if isinstance(rates,Speeds) and rates.casts:
        ideal=[];due=start
        for l,r in sorted(allowed):
            t=max(start,l,due)
            while t<min(r,end):
                if not rates.legal(t,ideal):
                    t=max(s+.13793/rates.at(s,ideal) for s,_ in rates.casts if s<=t)
                    continue
                ideal.append(t);due=t=rates.due(ideal,resets)
        return ideal,[t for t in hits if start<=t<end and any(l<=t<r for l,r in allowed)]
    cuts=sorted({start,end,*[t for t,v in rates if start<t<end],*[t for t in resets if start<t<end],*[t for pair in allowed for t in pair if start<t<end]})
    ideal=[]; remaining=0
    for l,r in zip(cuts,cuts[1:]):
        speed=[v for t,v in sorted(rates,key=lambda p:p[0]) if t<=l][-1]
        if l in resets: remaining=0
        if any(a<=l<b for a,b in allowed):
            while remaining<(r-l)*speed-1e-8:
                ideal.append(l+remaining/speed)
                remaining+=1
        remaining=max(0,remaining-(r-l)*speed)
    actual=[t for t in hits if start<=t<end and any(a<=t<b for a,b in allowed)]
    return ideal,actual

from PIL import ImageDraw,ImageFont
import os,bisect

class Review:
    def __init__(self,data,hits,rates,resets,fiora,a,b):
        self.data,self.hits,self.a,self.b=data,hits,a,b
        self.rates=rates if isinstance(rates,Speeds) else Speeds(rates);self.speed_source='Manual';self.champ=''
        plan,self.gaps,windows,limit,margin,self.dt,states=opportunities(data,hits,rates,resets,fiora,details=True)
        self.visible,self.close,self.casting,self.wind,self.ready=states
        self.events,self.alternatives,self.losses,self.cancels=coaching(data,hits,plan,self.gaps,windows,limit,self.rates,resets,fiora)
        self.plan=plan
        if self.alternatives and len(plan)==len(hits)+1:
            old,l,r=self.alternatives[0]
            self.plan=sorted([h for h in hits if h!=old]+[l,r])
        self.walk,self.walk_notes=walk_review(data,hits,self.plan,self.rates,limit) if fiora else (None,[])
        if self.walk:
            for t,side,old,new in self.walk['vitals']:
                self.events.append((t,'Path',f'{side} vital angle {old:.0f} to {new:.0f} deg with full walking'))
            self.events.sort()
        self.vitals=intervals(data,13) if fiora else []
        self.cc=intervals(data,15)
        # Bar centre to champion footpoint in the normalized 1080p view.
        self.ring_radius=limit*(150+65)/(150+65+65) if fiora else limit
        self.centers=data[:,7:9].copy()
        for j,point in enumerate(data[:,7:9]):
            group=data[max(0,j-2):j+3,7:9]
            valid=group[group[:,0]>0]
            if len(valid)>=3:self.centers[j]=np.median(valid,axis=0)
            elif point[0]<0:self.centers[j]=(-1,-1)
        self.font={}
        for size in (21,25,36,39):
            self.font[size]=ImageFont.truetype(os.path.join(os.environ.get('WINDIR','C:/Windows'),'Fonts','segoeuib.ttf'),size)
        self.amber='#ffbf56';self.mint='#60ebbf';self.blue='#73c7ff';self.dim='#a5b9cf'
        self.base=Image.new('RGB',(1920,200),'#0b1524')
        d=ImageDraw.Draw(self.base)
        for x,label in [(42,'OPTIMAL    /    ESTIMATES'),(396,'TARGET'),(776,'AUTO ATTACK'),(1180,'DETECTED HITS'),(1510,'TIMING')]:
            d.text((x,14),label,self.dim,self.font[21])
        for x in (353,732,1135,1465):d.line((x,22,x,96),'#304056',2)
        d.rounded_rectangle((44,123,1876,140),8,'#2a3d53')
        for h,k,due,u,_ in self.gaps:
            if k-u>.04:
                d.rectangle((self.x(u-self.wind(k)),123,self.x(k-self.wind(k)),140),self.amber)
        for s,r in self.rates.casts:
            x=self.x(s);d.polygon([(x-8,109),(x+8,109),(x,124)],'#df9aff')
        for h in hits:
            x=self.x(h);d.rectangle((x-3,115,x+3,148),self.blue)
        d.text((44,151),'HIT',self.blue,self.font[21])
        d.text((123,151),'POTENTIAL DELAY BEFORE WINDUP',self.amber,self.font[21])
        d.text((1876,151),'MINT = MODELED HIT',self.mint,self.font[21],anchor='ra')
        for h in self.plan:
            x=self.x(h);d.polygon([(x-7,108),(x+7,108),(x,121)],self.mint)
    def x(self,t):return int(44+1832*np.clip((t-self.a)/(self.b-self.a),0,1))
    def draw(self,im,t):
        if t<self.a or t>self.b:return im
        band=self.base.copy();d=ImageDraw.Draw(band)
        i=int(np.clip(round((t-self.data[0,0])/self.dt),0,len(self.data)-1))
        n=bisect.bisect_right(self.hits,t+.0006)
        live=self.hits[0]-.35<=t<=self.hits[-1]+.38
        known=live and self.visible[i]
        near=known and self.close[i]
        cast=self.casting[i]
        last=self.hits[n-1] if n else None
        flash=n and t-last<.34
        hit=self.hits[n] if n<len(self.hits) else None
        winding=hit is not None and hit-self.wind(hit)<=t
        state,color='Unknown',self.dim
        note,ink='Tracking',self.dim
        if n and hit is not None:
            h,k,due,u,_=self.gaps[n-1]
            wait=due-self.wind(k)-t
            if wait>0:state,color=f'{wait:.2f} s',self.dim
            else:state,color='Ready',self.mint
            if near and not cast and u-self.wind(k)<=t<k-self.wind(k):
                note,ink=f'+{max(0,t-u+self.wind(k)):.2f} s waiting',self.amber
        if last and not hit and live:
            wait=self.ready(last)-self.wind(last)-t
            state,color=(f'{wait:.2f} s',self.dim) if wait>0 else ('Ready',self.mint)
        if winding:state,color='Windup',self.blue
        if cast:state,color='Q active',self.amber
        label=next((CC_NAMES[v] for l,r,v in self.cc if l<=t<r),None)
        if label:ink=self.dim;state,color='CC lock','#ff7e89'
        if flash:
            lag=self.gaps[n-2][1]-self.gaps[n-2][3] if n>1 else 0
            note,ink=(f'+{lag:.2f} s delay',self.amber) if lag>.04 else ('Impact',self.blue)
        if not live:note='Before fight' if not n else 'After last hit'
        def value(x,s,c):d.text((x,47),s,c,self.font[39])
        erank=self.rates.active(t,self.hits)
        speed=self.rates.at(t,self.hits)
        if erank:
            start=max(s for s,r in self.rates.casts if s<=t)
            left=2-sum(start<=h<t for h in self.hits)
            d.text((935,14),f'E{erank}  /  {left} left','#df9aff',self.font[21])
            if t-start<.14 and not flash:note,ink='E reset','#df9aff'
        prefix='Build' if self.speed_source.startswith('Build') else self.speed_source
        d.text((700,151),f'{self.champ}   {prefix}   {speed:.2f} attacks/s',self.mint,self.font[21])
        value(42,f'{t:05.2f} s','#ffffff')
        value(396,'In range' if near else 'Out of range' if known else 'Unknown',self.mint if near else '#ff9893' if known else self.dim)
        value(776,state,color)
        value(1180,('HIT  ' if flash else '')+f'{n:02d} / {len(self.hits):02d}',self.blue if flash else '#ffffff')
        value(1510,note,ink)
        x=self.x(t);d.line((x,111,x,149),'white',4);d.polygon([(x-8,106),(x+8,106),(x,116)],'white')
        w,h=im.size;bh=round(w*200/1920)
        out=Image.new('RGB',(w,h+bh));out.paste(im)
        out.paste(band if w==1920 else band.resize((w,bh),Image.Resampling.LANCZOS),(0,h))
        # Screen projection of a circular ground footprint.
        center=self.centers[i]
        if center[0]>=0:
            sx=w/1920;sy=h/1080
            cx=(center[0]+330)*sx;cy=(center[1]+237)*sy
            radius=self.ring_radius*(240/215 if erank else 1)
            rx=radius*sx;ry=radius/1.35*sy
            green=near and state=='Ready'
            edge='#36ff78' if green else '#b2d4f8'
            pen=ImageDraw.Draw(out,'RGBA')
            def ring(delta,c,thick):
                pen.ellipse((cx-rx-delta,cy-ry-delta,cx+rx+delta,cy+ry+delta),outline=c,width=max(1,round(thick*sx)))
            ring(3*sx,(3,13,29,165),7)
            if green:
                ring(10*sx,(38,255,103,50),18)
                ring(6*sx,(38,255,103,80),11)
            ring(1*sx,edge,5 if green else 3)
            if self.walk and live:
                for key,c in [('half','#ffc066'),('offset','#48ffcd')]:
                    dx,dy=self.walk[key][i]
                    if np.hypot(dx,dy)<3:continue
                    x1=cx+dx*sx;y1=cy+dy*sy/1.35
                    size=max(3,round(sx*8))
                    pen.line((cx,cy,x1,y1),c,max(1,round(sx*2)))
                    pen.ellipse((x1-size,y1-size,x1+size,y1+size),fill=c,outline='#071323',width=max(1,round(sx*2)))
        if flash or ink==self.amber:
            badge=Image.new('RGB',(360,62),'#0b1524')
            pen=ImageDraw.Draw(badge);c=self.blue if flash else self.amber
            pen.rectangle((0,0,8,62),c)
            pen.text((25,6),f'AUTO HIT   {n:02d}' if flash else 'READY  +  IN RANGE',c,self.font[36] if flash else self.font[25])
            out.paste(badge.resize((round(w*.1875),round(w*.0323))),(round(w*.022),round(h*.43)))
        vname=next((DIRECTIONS[v] for l,r,v in self.vitals if l<=t<r),None)
        if label:context=label
        elif any(0<=t-u<.45 for u in self.cancels):context='Possible cancel'
        elif vname:context='Vital  /  '+vname
        else:context=''
        m=bisect.bisect_right(self.plan,t+.0006)
        extra=Image.new('RGB',(425,138),'#0b1524');pen=ImageDraw.Draw(extra)
        pen.text((18,8),f'Actual   {n}    /    Model   {m}',self.blue,self.font[25])
        if m and t-self.plan[m-1]<.32:caption='MODEL HIT'
        elif m<len(self.plan):caption=f'Next model hit   {self.plan[m]-t:.2f}s'
        else:caption='Model complete'
        pen.text((18,50),caption,self.mint,self.font[25])
        pen.text((18,92),context or 'Timing comparison',self.amber if context else self.dim,self.font[25])
        if self.walk and live:
            key=Image.new('RGB',(425,80),'#0b1524');legend=ImageDraw.Draw(key)
            legend.text((18,5),'Position  /  freed windup',self.dim,self.font[21])
            legend.text((18,37),'Full walk',self.mint,self.font[25])
            legend.text((208,37),'Half walk',self.amber,self.font[25])
            out.paste(key.resize((round(w*.221),round(h*.074))),(round(w*.022),round(h*.188)))
        out.paste(extra.resize((round(w*.221),round(h*.128))),(round(w*.022),round(h*.267)))
        return out

def render(path,out,review,offset):
    cap=cv.VideoCapture(path)
    fps=cap.get(cv.CAP_PROP_FPS);a,b=review.a,review.b
    start=max(0,round((a-offset)*fps))
    if start:cap.set(cv.CAP_PROP_POS_FRAMES,start)
    args=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1280','-r',str(fps),'-i','pipe:0',*(['-ss',str(a)] if a>0 else []),'-t',str(b-a),'-i',path,'-map','0:v','-map','1:a?','-map_chapters','-1','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',out]
    proc=sp.Popen(args,stdin=sp.PIPE,stderr=sp.PIPE,creationflags=0x08000000)
    try:
        for i in range(round((b-a)*fps)):
            t=a+i/fps
            if i==0 or t>=offset+.5/fps:
                ok,f=cap.read()
                if not ok:break
                im=Image.fromarray(cv.cvtColor(cv.resize(f,(1920,1080)),cv.COLOR_BGR2RGB))
            proc.stdin.write(review.draw(im,t).tobytes())
    except BrokenPipeError:pass
    finally:
        cap.release();proc.stdin.close()
        err=proc.stderr.read();proc.wait()
    if proc.returncode:raise ValueError(err.decode(errors='replace')[-400:])


class Glass(tk.Button):
    def __init__(self,parent,text,cmd,width=116,accent=False):
        self.images=[]
        for hover in [0,1]:
            im=Image.new('RGB',(width,36),parent.cget('bg'))
            pen=ImageDraw.Draw(im)
            top,bottom=((136,255,224),(53,203,178)) if accent else ((53,75,101),(31,47,69))
            for y in range(36):
                c=tuple(min(255,int(a+(b-a)*y/35)+hover*14) for a,b in zip(top,bottom))
                cut=int(9-(81-min(0,y-9,26-y)**2)**.5)
                pen.line((cut,y,width-cut-1,y),c)
            pen.rounded_rectangle((0,0,width-1,35),9,outline='#94ffe9' if accent else '#45617c')
            self.images.append(ImageTk.PhotoImage(im))
        super().__init__(parent,text=text,command=cmd,image=self.images[0],compound='center',font=('Segoe UI',10,'bold'),cursor='hand2',bd=0,highlightthickness=0,relief='flat',bg=parent.cget('bg'),activebackground=parent.cget('bg'),fg='#062728' if accent else '#f1f7ff',activeforeground='white',disabledforeground='#668798',padx=0,pady=0)
        self.bind('<Enter>',lambda e:self.config(image=self.images[1]))
        self.bind('<Leave>',lambda e:self.config(image=self.images[0]))

class App:
    def __init__(self,w):
        self.w=w;w.title('Optimal   /   Attack review   /   1.3.0');w.geometry('1240x790');w.minsize(920,630)
        bg='#0a111d';panel='#131f31';ink='#edf6ff';muted='#94abc3';mint='#68f2cc'
        w.configure(bg=bg)
        self.path=self.review=self.job=self.cap=self.timer=None
        self.play=False; self.rate=1.; self.overlay=tk.BooleanVar(value=True)
        style=ttk.Style();style.theme_use('clam')
        style.configure('TScale',background=panel,troughcolor='#293950',bordercolor=panel,lightcolor=mint,darkcolor=mint,sliderlength=16)
        style.configure('TNotebook',background=panel,borderwidth=0)
        style.configure('TNotebook.Tab',background=panel,foreground=muted,padding=(12,8),font=('Segoe UI',10,'bold'))
        style.map('TNotebook.Tab',background=[('selected','#243951')],foreground=[('selected',mint)])
        style.configure('TProgressbar',background=mint,troughcolor=panel,borderwidth=0)
        def frame(p,color=panel,**kw):return tk.Frame(p,bg=color,**kw)
        def label(p,t,size=10,c=muted,bold=False):
            return tk.Label(p,text=t,bg=p.cget('bg'),fg=c,font=('Segoe UI',size,'bold' if bold else 'normal'),anchor='w')
        def check(p,t,v,fn=None):
            tk.Checkbutton(p,text=t,variable=v,command=fn,font=('Segoe UI',10),bg=panel,fg=ink,activeforeground=mint,activebackground=panel,selectcolor='#203b48',cursor='hand2',anchor='w',bd=0).pack(fill='x',pady=3)
        top=frame(w,bg);top.pack(fill='x',padx=18,pady=12)
        logo=Image.new('RGBA',(144,144));p=ImageDraw.Draw(logo)
        p.arc((12,12,132,132),-60,247,mint,20);p.arc((43,43,101,101),118,440,'#6cafff',15)
        self.icon=ImageTk.PhotoImage(logo.resize((38,38),Image.Resampling.LANCZOS));w.iconphoto(True,self.icon)
        tk.Label(top,image=self.icon,bg=bg).pack(side='left')
        label(top,'Optimal',19,ink,True).pack(side='left',padx=(6,20))
        self.exportbutton=Glass(top,'Export MP4',self.export,128);self.exportbutton.pack(side='right');self.exportbutton.config(state='disabled')
        Glass(top,'Open video',self.open,130,True).pack(side='right',padx=10)
        self.filename=label(top,'Attack review');self.filename.pack(side='left',fill='x',expand=True)
        side=frame(w,width=320);side.pack(side='right',fill='y',padx=(0,16),pady=(0,16));side.pack_propagate(False)
        main=frame(w);main.pack(fill='both',expand=True,padx=16,pady=(0,16))
        self.screen=tk.Label(main,bg='#060d17',fg=mint,text='Drop a video here or click to open',font=('Segoe UI',16,'bold'),width=1,height=1,cursor='hand2')
        self.screen.pack(fill='both',expand=True);self.screen.bind('<Button-1>',lambda e:self.toggle() if self.path else self.open())
        self.history={}
        self.track=tk.Canvas(main,height=51,highlightthickness=0,bg='#0e1928')
        self.track.pack(fill='x');self.track.bind('<Configure>',self.timeline);self.track.bind('<Button-1>',self.track_click)
        self.pos=tk.DoubleVar()
        self.seek=ttk.Scale(main,variable=self.pos,command=self.queue);self.seek.pack(fill='x',padx=12,pady=5)
        row=frame(main);row.pack(fill='x',padx=10,pady=(0,8))
        self.playbtn=Glass(row,'Play',self.toggle,74,True);self.playbtn.pack(side='left')
        for t,fn in [('−1f',lambda:self.step(-1)),('+1f',lambda:self.step(1)),('1×',self.cycle)]:
            self.ratebtn=Glass(row,t,fn,54);self.ratebtn.pack(side='left',padx=(5,0))
        self.clock=label(row,'0.00 s',10,ink,True);self.clock.pack(side='left',padx=10)
        self.overlaybtn=tk.Checkbutton(row,text='Overlay',variable=self.overlay,command=self.show,bg=panel,fg=ink,selectcolor='#203b48',activebackground=panel,activeforeground=mint,font=('Segoe UI',10));self.overlaybtn.pack(side='right')
        self.report=tk.Text(main,height=5,width=36,font=('Consolas',10),wrap='word',padx=14,pady=9,bg='#101a2a',fg='#c1d9ed',insertbackground=mint,bd=0)
        self.report.pack(fill='x')
        actions=frame(main);actions.pack(fill='x',padx=8,pady=4)
        for title,fn in [('Events & damage',self.inspector),('VOD / Link',self.fights),('Progress',self.dashboard)]:
            Glass(actions,title,fn,145).pack(side='left',padx=4)
        self.say('Drop a clip to analyze it automatically. Edit the speed to override detection.\nSpace plays or pauses. Arrow keys step one frame. Preview is silent.')
        self.busy=ttk.Progressbar(side,mode='indeterminate',length=300);self.busy.pack(fill='x')
        tab=ttk.Notebook(side);tab.pack(fill='both',expand=True,padx=10,pady=10)
        setup=frame(tab);more=frame(tab)
        tab.add(setup,text='Review');tab.add(more,text='Fine-tune')
        def field(parent,title,value=''):
            label(parent,title).pack(anchor='w',pady=(7,2))
            e=tk.Entry(parent,font=('Segoe UI',11),fg=ink,bg='#091322',insertbackground=mint,relief='flat',highlightthickness=1,highlightbackground='#31445e',highlightcolor=mint)
            e.pack(fill='x',ipady=4);e.insert(0,value);return e
        self.span=field(setup,'Clip start, end  (seconds)','0, 10')
        self.speed=field(setup,'Attacks per second  ·  blank for auto')
        self.hudlabel=label(setup,'Champion and speed detected on scan',9,mint,True)
        self.hudlabel.pack(fill='x')
        self.source='';self.champ='';self.detected='';self.autofiora=None;self.lastchanges=''
        self.advanced=tk.BooleanVar(value=True);self.fiora=tk.BooleanVar(value=False)
        check(setup,'Advanced range and readiness',self.advanced)
        check(setup,'Fiora Q, E and range ring',self.fiora)
        self.visualbutton=Glass(setup,'Analyze video',self.visual,286,True);self.visualbutton.pack(pady=7)
        self.visualbutton.config(state='disabled')
        label(setup,'Hits   /   double-click a time to seek',10,ink,True).pack(anchor='w',pady=(6,4))
        self.hits=tk.Text(setup,height=3,width=24,wrap='word',font=('Consolas',11),bg='#091322',fg=mint,insertbackground=mint,bd=0,padx=8,pady=6)
        self.hits.pack(fill='both',expand=True);self.hits.bind('<Double-Button-1>',self.jump)
        edit=frame(setup);edit.pack(fill='x',pady=6)
        Glass(edit,'+ Add hit',lambda:self.mark(False),130).pack(side='left')
        Glass(edit,'Remove nearest',lambda:self.mark(True),149).pack(side='right')
        Glass(setup,'Recalculate',self.calculate,286).pack()
        tools=frame(tab);tab.add(tools,text='Tools')
        self.ecasts=field(tools,'Fiora E casts   ·   seconds=rank')
        label(tools,'Example   2.5=1, 15.2=2').pack(anchor='w')
        Glass(tools,'Mark E at playhead',self.add_e,282).pack(pady=5)
        Glass(tools,'Apply edits',self.calculate,282).pack(pady=3)
        label(tools,'Replay',11,ink,True).pack(anchor='w',pady=(10,2))
        nav=frame(tools);nav.pack(fill='x')
        Glass(nav,'Previous hit',lambda:self.navigate(-1),135).pack(side='left')
        Glass(nav,'Next hit',lambda:self.navigate(1),135).pack(side='right')
        Glass(tools,'Jump to longest delay',self.longest,282).pack(pady=5)
        self.loop=tk.BooleanVar()
        check(tools,'Loop selected combat interval',self.loop)
        Glass(tools,'Save report as text',self.save_report,282).pack(pady=6)
        label(tools,'Purple ticks mark E casts. Edit or clear E\nentries before applying corrections.').pack(anchor='w')
        self.shard=tk.BooleanVar(value=False);self.notes=[]
        check(more,'Attack speed shard (+10%) • rescan',self.shard)
        self.changes=field(more,'Speed changes   ·   3=1.2, 5=0.85')
        self.reset=field(more,'Resets   ·   seconds separated by commas')
        self.windows=field(more,'Eligible windows   ·   blank for auto')
        self.threshold=field(more,'Audio similarity   ·   lower finds more','0.55')
        Glass(more,'Match sounds from marked hits',self.scan,286).pack(pady=12)
        label(more,'Green ring = ready and in range.\nPale ring = waiting or uncertain.\n\nVisual estimates use standard HUD\npositions. Review hits before exporting.').pack(anchor='w')
        for key,fn in [('<space>',self.toggle),('<Left>',lambda:self.step(-1)),('<Right>',lambda:self.step(1))]:
            w.bind(key,lambda e,f=fn:None if isinstance(e.widget,(tk.Entry,tk.Text,tk.Button)) else f())
        w.bind('<Control-o>',lambda e:self.open())
        for widget in (w,self.screen,main,side):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind('<<Drop>>',self.drop)
        self.resizejob=None
        self.screen.bind('<Configure>',self.resize)
        self.screen.bind('<ButtonRelease-1>',lambda e:w.focus_set())
        w.bind('<Escape>',lambda e:w.focus_set())
    def timeline(self,event=None):
        c=self.track;c.delete('all');w=max(2,c.winfo_width())
        if not self.review:
            c.create_text(12,23,text='Analyze a fight to compare attack timings',fill='#9cb1c9',anchor='w');return
        r=self.review
        def X(t):return 84+(w-96)*(t-r.a)/(r.b-r.a)
        for y,title,times,col in [(12,'Actual',r.hits,'#72caff'),(32,'Model',r.plan,'#68f2cc')]:
            c.create_text(10,y,text=title,fill=col,anchor='w')
            c.create_line(84,y,w-12,y,fill='#34455a')
            for t in times:c.create_rectangle(X(t)-2,y-6,X(t)+2,y+6,fill=col,outline='')
        for t,kind,msg in r.events:
            if kind in ('Reset','Vital','CC','Cancel?','Delay'):
                c.create_oval(X(t)-3,42,X(t)+3,48,fill={'Reset':'#d193ff','Vital':'#ebdf68','CC':'#ff6280','Cancel?':'#ff6280','Delay':'#ffae46'}[kind],outline='')
        c.create_line(X(self.pos.get()),1,X(self.pos.get()),50,fill='white',tags='cursor')
    def track_click(self,e):
        if not self.review:return
        r=self.review
        t=r.a+np.clip((e.x-84)/max(1,self.track.winfo_width()-96),0,1)*(r.b-r.a)
        times=r.hits if e.y<21 else r.plan if e.y<41 else [v[0] for v in r.events]
        self.go(min(times,key=lambda h:abs(t-h)) if len(times) else t)
    def go(self,t):
        self.pause();self.pos.set(float(t));self.show()
    def inspector(self):
        if not self.review:raise ValueError('Analyze a fight first.')
        r=self.review
        top=tk.Toplevel(self.w);top.title('Optimal   /   Event review');top.geometry('750x540');top.config(bg='#131f31')
        tk.Label(top,text='Double-click an event to seek  •  Cue counts are not probabilities',fg='#9cefd4',bg='#131f31',font=('Segoe UI',11)).pack(pady=8)
        table=ttk.Treeview(top,columns=('Time','Event','Evidence'),show='headings')
        for col,width in [('Time',78),('Event',85),('Evidence',540)]:
            table.heading(col,text=col);table.column(col,width=width)
        for i,(t,k,v) in enumerate(r.events):table.insert('', 'end',iid=str(i),values=(f'{t:.2f}s',k,v))
        table.bind('<Double-1>',lambda e:self.go(r.events[int(table.focus())][0]) if table.focus() else None)
        table.pack(fill='both',expand=True,padx=10)
        bottom=tk.Frame(top,bg='#131f31');bottom.pack(fill='x',padx=12,pady=10)
        extra=max(0,len(r.plan)-len(r.hits))
        tk.Label(bottom,text=f'{extra} possible extra × damage per hit',bg='#131f31',fg='white').pack(side='left')
        val=tk.Entry(bottom,width=8);val.pack(side='left',padx=6)
        result=tk.Label(bottom,text='Enter post-mitigation damage',bg='#131f31',fg='#68f2cc');result.pack(side='left')
        def damage(e):
            try:result.config(text=f'{extra*max(0,float(val.get())):.1f} potential damage')
            except ValueError:result.config(text='Enter a number')
        val.bind('<KeyRelease>',damage)
    def fights(self,link=''):
        self.pause()
        box=tk.Toplevel(self.w);box.title('Optimal   /   VOD review');box.geometry('900x640')
        bg='#101a2a';mint='#68f2cc';box.configure(bg=bg)
        def label(text):
            w=tk.Label(box,text=text,font=('Segoe UI',10),fg=mint,bg=bg,anchor='w')
            w.pack(fill='x',padx=16,pady=6)
            return w
        label('Paste a public YouTube video, Twitch VOD or clip. Leave blank to scan the open recording.')
        entry=tk.Entry(box,font=('Segoe UI',12),bg='#25364e',fg='white',insertbackground='white')
        entry.pack(fill='x',padx=16,ipady=6);entry.insert(0,link);entry.focus_set()
        controls=tk.Frame(box,bg=bg);controls.pack(fill='x',padx=12,pady=6)
        folder=Path(os.environ.get('LOCALAPPDATA',tempfile.gettempdir()))/'Optimal'/'Videos'
        msg=label('Silent imports are saved in '+str(folder))
        items=ttk.Treeview(box,columns=('start','end','champ','hits','extra','status'),show='headings',height=10)
        for k,title in zip(items['columns'],('Start','End','Champion','Hits','Potential extra','Result')):
            items.heading(k,text=title);items.column(k,width=110,anchor='center')
        items.pack(fill='both',expand=True,padx=16)
        label('Select for evidence. Double-click to open this fight for manual review. A dash means insufficient evidence.')
        detail=tk.Text(box,bg='#091322',fg='#cce4f4',height=10,font=('Consolas',10),wrap='word')
        detail.pack(fill='both',expand=True,padx=16,pady=(0,12))
        q=queue.Queue();stop=threading.Event();rows=[];source=['']
        def selected():
            return rows[int(items.selection()[0])] if items.selection() else None
        def show_report(event):
            row=selected()
            if row:
                detail.delete('1.0','end');detail.insert('end',row['report'])
        def jump(event):
            row=selected()
            if not row:return
            if self.path!=source[0]:self.open(source[0],scan=False)
            self.pause()
            self.span.delete(0,'end');self.span.insert(0,f"{row['start']},{row['end']}")
            for field in (self.reset,self.ecasts,self.speed,self.changes,self.windows):field.delete(0,'end')
            self.go(row['start']);self.visual(True);self.w.lift()
        items.bind('<<TreeviewSelect>>',show_report);items.bind('<Double-1>',jump)
        def save():
            dest=filedialog.asksaveasfilename(parent=box,defaultextension='.json',initialfile='Optimal-fights.json')
            if dest:Path(dest).write_text(json.dumps(rows,indent=2),encoding='utf8')
        def start(event=None):
            if str(scan['state'])=='disabled':return
            raw=entry.get().strip();path=self.path
            if not raw and not path:
                msg.config(text='Open a recording or enter a link first.');return
            rows.clear();items.delete(*items.get_children());detail.delete('1.0','end');stop.clear()
            scan.config(state='disabled');cancel.config(state='normal');entry.config(state='disabled')
            msg.config(text='Preparing recording...')
            def worker():
                def send(s):q.put(('msg',s))
                try:
                    source[0]=fetch(raw,folder,send,stop) if raw else path
                    n=batch(source[0],send,lambda r:q.put(('row',r)),stop)
                    result=f'Finished   {n} candidate fights'
                except InterruptedError:result='Stopped. Completed results remain available.'
                except Exception as exc:result=str(exc)[:130]
                q.put(('done',result))
            threading.Thread(target=worker,daemon=True).start()
        def poll():
            if not box.winfo_exists():return
            while not q.empty():
                k,v=q.get()
                if k=='row':
                    hits=v['hits'];extra=v['extra']
                    items.insert('','end',iid=str(len(rows)),values=(stamp(v['start']),stamp(v['end']),v['champion'] or '-',
                        len(hits) if hits is not None else '-',extra if extra is not None else '-',v['status']))
                    rows.append(v)
                elif k=='done':
                    scan.config(state='normal');cancel.config(state='disabled');entry.config(state='normal')
                    msg.config(text=v+f"   /   {sum(r['extra'] is not None for r in rows)} scored")
                else:msg.config(text=v)
            box.after(180,poll)
        def button(text,fn):
            w=tk.Button(controls,text=text,command=fn,bg='#24465a',fg='white',relief='flat',padx=12,pady=5)
            w.pack(side='left',padx=4);return w
        scan=button('Analyze all fights',start)
        cancel=button('Stop',stop.set);cancel.config(state='disabled')
        button('Save JSON',save)
        def browse():
            folder.mkdir(exist_ok=True,parents=True);os.startfile(str(folder))
        button('Open video folder',browse)
        entry.bind('<Return>',start)
        box.protocol('WM_DELETE_WINDOW',lambda:(stop.set(),box.destroy()))
        poll()
        if link:start()

    def dashboard(self):
        top=tk.Toplevel(self.w);top.title('Optimal   /   Progress');top.geometry('800x510');top.configure(bg='#131f31')
        label=tk.Label(top,text='Session history   /   Select a JSON file to save progress between sessions',bg='#131f31',fg='#68f2cc',font=('Segoe UI',11));label.pack(pady=10)
        chart=tk.Canvas(top,bg='#091322',height=130,highlightthickness=0);chart.pack(fill='x',padx=10)
        table=ttk.Treeview(top,columns=('Clip','Hits','Ideal','Efficiency','Delay','Cancels?'),show='headings')
        for col,size in zip(table['columns'],[300,60,60,100,90,90]):
            table.heading(col,text=col);table.column(col,width=size)
        table.pack(fill='both',expand=True,padx=10)
        def redraw():
            table.delete(*table.get_children());chart.delete('all')
            rows=list(self.history.values())
            points=[]
            for i,(name,n,m,delay,cancels) in enumerate(rows):
                table.insert('','end',values=(name,n,m,f'{100*n/m:.1f}%',f'{delay:.0f} ms',cancels))
                x=42+680*i/max(1,len(rows)-1);y=112-88*min(1,n/m)
                points.extend((x,y));chart.create_oval(x-4,y-4,x+4,y+4,fill='#68f2cc')
            if len(points)>=4:chart.create_line(*points,fill='#68f2cc',width=2)
            if rows:label.config(text=f'{len(rows)} fights   /   {100*sum(r[1] for r in rows)/sum(r[2] for r in rows):.1f}% overall   /   Mean delay per gap shown below')
        def save():
            path=filedialog.asksaveasfilename(defaultextension='.json',initialfile='Optimal-history.json',parent=top)
            if path:Path(path).write_text(json.dumps(self.history),encoding='utf8')
        def load():
            path=filedialog.askopenfilename(filetypes=[('Optimal history','*.json')],parent=top)
            if not path:return
            rows=json.loads(Path(path).read_text(encoding='utf8'))
            if not isinstance(rows,dict) or not all(isinstance(r,list) and len(r)==5 and isinstance(r[0],str) and all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in r[1:]) and r[2]>0 for r in rows.values()):raise ValueError('Invalid history file.')
            self.history.update(rows);redraw()
        for caption,fn in [('Save history',save),('Load history',load)]:Glass(top,caption,fn,155).pack(side='left',padx=9,pady=10)
        redraw()

    def resize(self,event):
        if self.resizejob:self.w.after_cancel(self.resizejob)
        self.resizejob=self.w.after(110,self.show)
    def cycle(self):
        self.rate={1.:.5,.5:.25,.25:1.}[self.rate];self.ratebtn.config(text=f'{self.rate:g}×')
        self.origin=time.monotonic()-self.pos.get()/self.rate
    def pause(self):
        self.play=False;self.playbtn.config(text='Play')
        if self.timer:self.w.after_cancel(self.timer);self.timer=None
    def say(self,s):
        self.report.delete('1.0','end'); self.report.insert('end',s);self.report.yview_moveto(0)
    def drop(self,event):
        paths=self.w.tk.splitlist(event.data)
        if paths:self.w.after_idle(lambda:self.open(paths[0]))
        return COPY
    def open(self,path=None,scan=True):
        path=path or filedialog.askopenfilename()
        if not path:return
        if str(path).startswith(('https://','http://')):return self.fights(path)
        self.pause()
        meta=json.loads(run('ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=avg_frame_rate,start_time:format=duration','-of','json',path))
        self.duration=float(meta['format']['duration']); self.fps=float(Fraction(meta['streams'][0]['avg_frame_rate']))
        self.review=None;self.tracking=None; self.path=path; self.seek.configure(to=max(0,self.duration-1/self.fps)); self.pos.set(0)
        self.champ='';self.source='';self.detected='';self.lastchanges='';self.autofiora=None
        self.timeline();self.shard.set(False);self.notes=[];self.fiora.set(False);self.hudlabel.config(text='Reading HUD…')
        self.loop.set(False)
        for e in [self.span,self.reset,self.windows,self.changes,self.speed,self.ecasts]:e.delete(0,'end')
        self.span.insert(0,'0, '+str(min(120,self.duration))); self.put([])
        if self.cap is not None:self.cap.release()
        self.cap=cv.VideoCapture(path);self.index=-1;self.frame=None
        self.filename.config(text=os.path.basename(path))
        self.visualbutton.config(state='normal');self.exportbutton.config(state='disabled')
        self.offset=float(meta['streams'][0].get('start_time',0))
        self.show()
        if scan:self.visual()
    def queue(self,*args):
        self.pause()
        if self.job:self.w.after_cancel(self.job)
        self.job=self.w.after(32,self.show)
    def show(self):
        self.job=None
        if not self.path:return
        t=self.pos.get(); self.clock.config(text=f'{t:.3f} s')
        index=max(0,round((t-self.offset)*self.fps))
        if self.index!=index:
            if self.index>=index or index-self.index>10:
                self.cap.set(cv.CAP_PROP_POS_FRAMES,index)
            else:
                for _ in range(index-self.index-1):self.cap.grab()
            ok,f=self.cap.read()
            if not ok:return
            self.index=index;self.frame=f
        if self.frame is None:return
        h,w=self.frame.shape[:2];extra=bool(self.review and self.overlay.get() and self.review.a<=t<=self.review.b)
        ratio=min(self.screen.winfo_width()/w,self.screen.winfo_height()/(h+extra*w*200/1920))
        if ratio<=.01:return
        im=Image.fromarray(cv.cvtColor(cv.resize(self.frame,(int(w*ratio),int(h*ratio))),cv.COLOR_BGR2RGB))
        if extra:im=self.review.draw(im,t)
        self.photo=ImageTk.PhotoImage(im);self.screen.config(image=self.photo)
        if self.review:
            x=84+(self.track.winfo_width()-96)*(t-self.review.a)/(self.review.b-self.review.a)
            self.track.coords('cursor',x,1,x,50)
    def toggle(self):
        if not self.path:return
        if self.play:self.pause();return
        if self.review and self.overlay.get():self.make_review()
        if self.pos.get()>=self.duration-1/self.fps:self.pos.set(0)
        self.play=True;self.playbtn.config(text='Pause')
        self.origin=time.monotonic()-self.pos.get()/self.rate;self.tick()
    def tick(self):
        if not self.play:return
        t=(time.monotonic()-self.origin)*self.rate
        if self.loop.get():
            a,b=self.interval()
            if t<a or t>=b:
                t=a;self.origin=time.monotonic()-a/self.rate
        if t>=self.duration:self.pos.set(self.duration-1/self.fps);self.pause();self.show();return
        self.pos.set(t); self.show();self.timer=self.w.after(10,self.tick)
    def step(self,n):
        if self.path:
            self.pause(); self.pos.set(max(0,min(self.duration-1/self.fps,self.pos.get()+n/self.fps))); self.show()
    def jump(self,event):
        i=self.hits.index('@%d,%d'%(event.x,event.y))
        line,col=map(int,i.split('.')); s=self.hits.get(str(line)+'.0',str(line)+'.end')
        t=float(s[s.rfind(',',0,col)+1:].split(',')[0])
        self.pause(); self.pos.set(t); self.show(); return 'break'
    def numbers(self,s):
        return sorted(set(float(v) for v in s.replace('\n',',').split(',') if v.strip()))
    def get(self):return self.numbers(self.hits.get('1.0','end'))
    def put(self,h):
        self.hits.delete('1.0','end'); self.hits.insert('end',', '.join(f'{v:.3f}' for v in sorted(set(h))))
    def mark(self,remove):
        if not self.path:return
        self.pause(); h=self.get(); t=round(self.pos.get(),3)
        if remove and h:h.remove(min(h,key=lambda x:abs(x-t)))
        elif not remove:h.append(t)
        self.put(h)
        if self.tracking:
            try:self.make_review()
            except ValueError:self.review=None
            self.exportbutton.config(state='normal' if self.review else 'disabled')
            self.show()
    def interval(self):
        if not self.path:raise ValueError('Open a video first.')
        a,b=map(float,self.span.get().split(','))
        if not 0<=a<b<=self.duration:raise ValueError('Enter start and end seconds within the video.')
        return a,b
    def casts(self):
        if not self.fiora.get():return []
        out=[]
        for entry in self.ecasts.get().split(','):
            if not entry.strip():continue
            t,rank=entry.split('=');t=float(t);rank=int(rank)
            if not (0<=t<self.duration and 1<=rank<=5):raise ValueError('Use seconds=rank, with rank from 1 to 5.')
            out.append((t,rank))
        return sorted(set(out))
    def add_e(self):
        if not self.path:return
        self.fiora.set(True)
        values=self.casts();t=self.pos.get()
        self.ecasts.insert('end',(', ' if values else '')+f'{t:.3f}={values[-1][1] if values else 1}')
    def navigate(self,direction):
        times=self.get()
        if not times:return
        t=self.pos.get()
        self.pause()
        self.pos.set(next((v for v in times if v>t+.001),times[0]) if direction>0 else next((v for v in reversed(times) if v<t-.001),times[-1]))
        self.show()
    def longest(self):
        self.pause();self.make_review()
        h,k,due,u,_=max(self.review.gaps,key=lambda g:g[1]-g[3])
        self.pos.set(max(self.review.a,u-self.review.wind(k)-.25));self.show()
    def save_report(self):
        if not self.path:return
        self.calculate()
        if str(self.visualbutton['state'])=='disabled':return
        path=filedialog.asksaveasfilename(defaultextension='.txt',initialfile=Path(self.path).stem[:60]+' - Optimal.txt',filetypes=[('Text','*.txt')])
        if path:Path(path).write_text('Optimal  /  '+Path(self.path).name+chr(10)+self.report.get('1.0','end')+chr(10)+'Hit times (s) '+self.hits.get('1.0','end'),encoding='utf8')
    def settings(self):
        if not self.speed.get().strip():return []
        if self.speed.get()!=self.detected or self.changes.get()!=self.lastchanges:self.source='Manual'
        base=[(0,float(self.speed.get()))]+[tuple(map(float,p.split('='))) for p in self.changes.get().split(',') if p.strip()]
        if any(not math.isfinite(t) or t<0 or not .01<=v<=20 for t,v in base):raise ValueError('Invalid speed or time.')
        return Speeds(base,self.casts())
    def visual(self,vod_review=False):
        self.pause()
        a,b=self.interval()
        if b-a>120:raise ValueError('Select up to 120 seconds.')
        path=self.path;offset=self.offset
        self.scanid=object();token=self.scanid
        manual=self.settings() if self.speed.get().strip() else []
        if self.source!='Manual':manual=[]
        resets=self.numbers(self.reset.get());fiora=self.fiora.get()
        if self.autofiora is None or self.autofiora==fiora:fiora=None
        if any(not .01<=v<=20 for t,v in manual):raise ValueError('Check attack speeds.')
        result=queue.Queue();shard=self.shard.get();notes=[]
        def worker():
            try:
                result.put(auto_scan(path,a,b,offset,manual,resets,fiora,shard,notes,stop=threading.Event() if vod_review else None))
            except Exception as err:result.put(err)
        def finish():
            if token is not self.scanid:return
            if result.empty():
                self.w.after(100,finish);return
            self.busy.stop();self.visualbutton.config(state='normal')
            if self.path!=path or (a,b)!=self.interval():return
            res=result.get()
            if isinstance(res,Exception):
                self.review=None;self.tracking=None;self.exportbutton.config(state='disabled')
                self.hudlabel.config(text='Check video and speed');self.say(str(res));return
            data,(hits,trace),rates,fiora,name,source=res
            self.champ=name;self.source=source;self.notes=notes
            self.autofiora=name=='Fiora';self.fiora.set(fiora)
            self.ecasts.delete(0,'end')
            self.ecasts.insert(0,', '.join(f'{t:.3f}={r}' for t,r in rates.casts))
            self.detected=str(rates[0][1])
            self.lastchanges=', '.join(f'{t:.3f}={v}' for t,v in rates[1:])
            for field,value in ((self.speed,self.detected),(self.changes,self.lastchanges)):
                field.delete(0,'end');field.insert(0,value)
            self.hudlabel.config(text=f'{name}   /   {source}' + (f'   /   {len(rates)-1} changes' if len(rates)>1 else ''))
            if rates.auto_resets:
                combined=sorted(set(resets+rates.auto_resets))
                self.reset.delete(0,'end');self.reset.insert(0,', '.join(map(str,combined)))
            self.tracking=(a,b,data)
            self.put(hits)
            self.review=None
            review_error=''
            try:self.make_review()
            except ValueError as exc:review_error=str(exc)
            self.exportbutton.config(state='normal' if self.review else 'disabled')
            self.pause();self.pos.set(hits[0] if hits else a);self.show()
            lines=['Visual estimates • double-click a hit to review']
            if len(hits)>1:
                ideal,actual=score(hits[0],hits[-1]+.001,rates,[(a,b)],hits,resets)
                lines.append(f'First to last hit: {len(hits)} detected / {len(ideal)} ideal. Calculate uses the entered combat interval.')
            lines.append('Seconds  Decision   Bar flash   HUD loss   Digit pixels   Motion')
            for t,status,flash,drop,n,m in trace:
                lines.append(f'{t:7.3f}  {status:8}   {int(flash):5}      {max(0,drop):5.1f}     {n:6}         {m:.1f}')
            if review_error:lines.insert(0,review_error)
            if not hits:lines.append('No confident matches. Check HUD layout or mark hits manually.')
            self.say(chr(10).join(lines+notes+(rates.describe(hits) if fiora else [])))
            if self.advanced.get() and self.review:
                self.calculate()
                self.report.insert('end',chr(10)*2+chr(10).join(lines[2:]))
                self.report.yview_moveto(0)
        self.review=None;self.timeline();self.tracking=None;self.exportbutton.config(state='disabled')
        self.busy.start(12);self.visualbutton.config(state='disabled');self.say('Scanning video for damage, health loss and player motion…')
        threading.Thread(target=worker,daemon=True).start();finish()
    def scan(self):
        self.pause(); a,b=self.interval(); h=self.get(); seeds=[t-a for t in h if a<=t<b]
        if not seeds or b-a>120 or b-a<.3: raise ValueError('Mark an example within a 0.3–120 second interval.')
        threshold=float(self.threshold.get())
        if not .05<=threshold<=1:raise ValueError('Choose similarity from 0.05 to 1.')
        raw=run('ffmpeg','-v','error','-ss',str(a),'-i',self.path,'-t',str(b-a),'-vn','-ac','1','-ar','16000','-f','f32le','-')
        x=np.frombuffer(raw,dtype='<f4')
        if not any(.05<=t<=len(x)/16000-.18 for t in seeds):raise ValueError('Choose a hit farther from the clip edges.')
        if not self.speed.get().strip():raise ValueError('Enter a speed or run visual analysis first.')
        gap=.18 if self.changes.get().strip() or self.reset.get().strip() else .82/max(.01,float(self.speed.get()))
        found=detect(x,seeds,threshold,gap)
        self.put([t for t in h if not a<=t<b]+[a+t for t in found])
        self.say(f'{len(found)} candidates including examples. Check them against the video. Remove false matches and add missing hits.')
    def make_review(self):
        a,b=self.interval()
        if self.tracking is None or self.tracking[:2]!=(a,b):raise ValueError('Run a visual scan for this interval first.')
        rates=self.settings()
        if not rates:raise ValueError('Run Analyze video to detect speed.')
        self.review=Review(self.tracking[2],[h for h in self.get() if a<=h<b],rates,self.numbers(self.reset.get()),self.fiora.get(),a,b)
        self.review.champ=self.champ;self.review.speed_source=self.source
        self.timeline()
        r=self.review
        key=Path(self.path).name+f' [{a:g}-{b:g}]'
        self.history[key]=[key,len(r.hits),len(r.plan),float(np.mean([max(0,k-u)*1000 for h,k,d,u,_ in r.gaps])),len(r.cancels)]
        if self.source=='Manual':self.hudlabel.config(text=self.champ+'   /   Manual override')
    def export(self):
        self.pause();self.make_review()
        dest=filedialog.asksaveasfilename(defaultextension='.mp4',filetypes=[('MP4 video','*.mp4')],initialfile='Optimal review.mp4')
        if not dest:return
        if os.path.exists(dest):raise ValueError('Choose a new filename to preserve the existing file.')
        args=(self.path,dest,self.review,self.offset);q=queue.Queue()
        def worker():
            try:render(*args);q.put('Saved '+dest)
            except Exception as e:q.put('Export failed: '+str(e))
        def check():
            if q.empty():self.w.after(200,check);return
            self.busy.stop();self.exportbutton.config(state='normal');self.say(q.get())
        self.busy.start(12);self.exportbutton.config(state='disabled');self.say('Rendering overlay video...')
        threading.Thread(target=worker,daemon=True).start();check()
    def calculate(self):
        a,b=self.interval()
        rates=self.settings()
        if not rates:self.visual();return
        allowed=[(a,b)]
        if self.advanced.get():
            if not self.windows.get().strip():
                if self.tracking is None or self.tracking[:2]!=(a,b):
                    self.visual();return
                hits=[v for v in self.get() if a<=v<b]
                self.make_review();self.show()
                report=assessment(self.tracking[2],hits,rates,self.numbers(self.reset.get()),self.fiora.get()).splitlines()
                info=self.notes if self.source!='Manual' else ['Manual speed override']
                self.say(chr(10).join(report[:1]+[v for v in report if v.startswith(('Movement:','Timing test','Possible cancellations'))]+info+[v for v in report[1:] if not v.startswith(('Movement:','Timing test','Possible cancellations'))]))
                return
            allowed=[tuple(map(float,p.split('-'))) for p in self.windows.get().split(',') if p.strip()]
            if any(not 0<=l<r<=self.duration for l,r in allowed): raise ValueError('Check eligible windows.')
        h=self.get(); ideal,actual=score(a,b,rates,allowed,h,self.numbers(self.reset.get()))
        n,m=len(ideal),len(actual)
        if not n:raise ValueError('No eligible time.')
        summary=f'{m} marked  /  {n} possible     {n-m} missed     {100*m/n:.1f}% efficiency' if m<=n else f'{m} marked exceeds {n} possible. Check speed, resets and matches.'
        if self.fiora.get():summary+=chr(10)+chr(10).join(rates.describe(h))
        self.say(summary+f'\n{sum(a<=t<b for t in h)-m} excluded by windows. Assumes ready at first opportunity.\nIdeal hit times (s)\n'+', '.join(f'{v:.3f}' for v in ideal))
if __name__=='__main__':
    import sys,csv
    if len(sys.argv)==4 and sys.argv[1]=='--vod':
        raw,out=sys.argv[2:]
        stop=threading.Event()
        folder=Path(os.environ.get('LOCALAPPDATA',tempfile.gettempdir()))/'Optimal'/'Videos'
        records=[]
        with open(out,'x',encoding='utf8') as dest:
            try:
                path=fetch(raw,folder,lambda s:None,stop) if raw.startswith('https://') else raw
                batch(path,lambda s:None,records.append,stop)
                json.dump(records,dest,indent=2)
            except Exception as exc:
                json.dump(dict(error=str(exc),partial=records),dest,indent=2)
                sys.exit(2)
        sys.exit()
    if len(sys.argv)==5 and sys.argv[1]=='--overlay':
        path,out,speed=sys.argv[2:]
        meta=json.loads(run('ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=start_time:format=duration','-of','json',path))
        end=min(120,float(meta['format']['duration']));offset=float(meta['streams'][0].get('start_time',0))
        data,(hits,_),rates,fiora,name,source=auto_scan(path,0,end,offset,None if speed=='auto' else [(0,float(speed))])
        review=Review(data,hits,rates,[],fiora,0,end)
        review.champ=name;review.speed_source=source
        render(path,out,review,offset)
        sys.exit()
    if len(sys.argv)==5 and sys.argv[1] in ('--scan','--advanced'):
        path,out,speed=sys.argv[2:]
        with open(out,'x',newline='',encoding='utf-8') as dest:
            writer=csv.writer(dest)
            if sys.argv[1]=='--scan':writer.writerow(['time_seconds','decision','health_bar_flash','HUD_red_pixel_loss','orange_outline_pixels','motion_pixels'])
            info=json.loads(run('ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=start_time:format=duration','-of','json',path))
            frames,(hits,trace),rates,fiora,_,_=auto_scan(path,0,min(120,float(info['format']['duration'])),float(info['streams'][0].get('start_time',0)),None if speed=='auto' else [(0,float(speed))])
            if sys.argv[1]=='--advanced':
                dest.write(assessment(frames,hits,rates,[],fiora))
                sys.exit()
            for t,status,flash,drop,n,m in trace:
                writer.writerow([round(float(t),3),status,int(flash),round(max(0,float(drop)),2),n,round(float(m),2)])
        sys.exit()
    if len(sys.argv)==4 and sys.argv[1]=='--auto':
        testroot=TkinterDnD.Tk();testroot.withdraw();testapp=App(testroot);testroot.update();testroot.destroy()
        path,out=sys.argv[2:]
        info=json.loads(run('ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=start_time:format=duration','-of','json',path))
        end=min(120,float(info['format']['duration']));offset=float(info['streams'][0].get('start_time',0))
        notes=[]
        with open(out,'x',encoding='utf-8') as dest:
            try:
                data,(hits,trace),rates,fiora,name,source=auto_scan(path,0,end,offset,details=notes)
                print(name,source,rates,file=dest);print(*notes,sep=chr(10),file=dest)
                print('Candidate hits:',', '.join(f'{t:.3f}' for t in hits),file=dest)
                for t,label,flash,drop,n,motion in trace:
                    if label!='hit':
                        reason='possible Q' if label=='Q?' else 'timing conflict'
                        print(f'Check {t:.3f}s ({reason})   flash {int(flash)}   HUD loss {max(0,drop):.1f}',file=dest)
                print(assessment(data,hits,rates,[],fiora),file=dest)
            except ValueError as exc:
                print('Review required.',exc,file=dest)
                sys.exit(2)
        sys.exit()
    root=TkinterDnD.Tk()
    root.report_callback_exception=lambda typ,e,tb:messagebox.showerror('Optimal',str(e))
    app=App(root)
    if len(sys.argv)==2:root.after(100,lambda:app.open(sys.argv[1]))
    root.mainloop()


