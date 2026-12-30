"""R79: explicit CFBD producer-to-live input handoff. No historical promotion."""
import math,os
from collections import Counter
def enabled():return os.getenv('NCAAF_V55_R79_ENABLED')=='1'
FIELDS=frozenset(('CFBD_QB_Returning_Flag','CFBD_Roster_QB_Count','CFBD_Roster_QB_Returning_Count',
 'CFBD_Roster_ALL_Count','CFBD_Roster_ALL_Returning_Count','CFBD_Prior_Player_Count','CFBD_Prior_Player_Returned_Count',
 'CFBD_Prior_TopPPA_Returned','CFBD_Prior_TopUsage_Returned','CFBD_Same_Conference','CFBD_Conference_Streak_Recipe_V2'))
def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError,OverflowError):return None
def whole(x):
    v=number(x)
    return v if v is not None and v>=0 and v==int(v) else None
def valid_flag(v):return number(v) in (0,1)
def sanitize(row):
    """Accept existing source flags only with their own support, no invented zero."""
    row=dict(row)
    def drop(k):row.pop(k,None)
    qc,qr,allc,allr=map(lambda k:whole(row.get(k)),('CFBD_Roster_QB_Count','CFBD_Roster_QB_Returning_Count','CFBD_Roster_ALL_Count','CFBD_Roster_ALL_Returning_Count'))
    flag=number(row.get('CFBD_QB_Returning_Flag'))
    if (None in (qc,qr,allc,allr) or not (0<qc<=allc and 0<=qr<=qc and 0<allr<=allc and qr<=allr)
        or flag not in (0,1) or flag!=int(qr>=1)):drop('CFBD_QB_Returning_Flag')
    pc,pr=map(lambda k:whole(row.get(k)),('CFBD_Prior_Player_Count','CFBD_Prior_Player_Returned_Count'))
    for tag,ratio in (('CFBD_Prior_TopPPA_Returned','CFBD_Prior_PPA_Return_Pct'),('CFBD_Prior_TopUsage_Returned','CFBD_Prior_Usage_Return_Pct')):
        ret=number(row.get(ratio))
        if (pc is None or pr is None or not 0<pr<=pc or ret is None or not 0<=ret<=1 or not valid_flag(row.get(tag))):drop(tag)
    # The loader's corrected schedule context declares its own recipe.
    if number(row.get('CFBD_Conference_Streak_Recipe_V2'))!=1 or whole(row.get('CFBD_Conference_Games_Prior')) is None:
        drop('CFBD_Conference_Games_Prior');drop('CFBD_Conference_Game_Streak_Prior')
    return row
def role_flip(meetings,roles,fixture,canonical_id,at,backend):
    """Only last exact prior meeting with verified ordered CFBD home/away.
    Original V230 rule is home/road reversal, not spread favorite reversal.
    """
    _,h,a,kick,_,_=backend._v55_board_fixture_identity(fixture)
    if not canonical_id or not kick or at>=kick or not h or not a or h==a:return None
    pair=frozenset((h,a))
    prior=[(date,k) for k,(date,exact,scores) in meetings.get(pair,{}).items()
           if k[1]!=canonical_id and (date if exact else date+backend.timedelta(days=1))<min(kick,at)]
    if not prior:return None
    last=max(date for date,_ in prior)
    keys=[k for date,k in prior if date==last]
    if len(keys)!=1:return None
    r=roles.get(keys[0])
    if not r or r[0]!=last or frozenset(r[1:3])!=pair or r[3] is not False:return None
    return int(r[1]!=h)
def pair_overlay(home,away,hp,ap,fixture,canonical_id,at,meetings,roles,backend):
    counts=Counter()
    # Only current source records already bound to the ordered two-sided fixture.
    for row,source in ((home,hp),(away,ap)):
        clean=sanitize(source)
        for f in ('CFBD_QB_Returning_Flag','CFBD_Prior_TopPPA_Returned','CFBD_Prior_TopUsage_Returned','CFBD_Conference_Games_Prior','CFBD_Conference_Game_Streak_Prior'):
            if clean.get(f) is None:continue
            new=number(clean[f]);old=number(row.get(f))
            if new is not None and old is None:row[f]=new;counts['added:'+f]+=1
            elif old==new:counts['present:'+f]+=1
            elif old is not None:counts['conflict:'+f]+=1
    # Same-conference is a label-based original feature, not conferenceGame.
    vals={number(x.get('CFBD_Same_Conference')) for x in (hp,ap)}
    labels=[str(home.get(k) or '').strip() for k in ('Conference','Opponent_Conference')]
    if len(vals)==1 and next(iter(vals)) in (0,1) and all(x.lower() not in ('','none','null','nan','unknown','<na>') for x in labels):
        flag=next(iter(vals))
        if flag==int(labels[0].casefold()==labels[1].casefold()):
            for row in (home,away):row['CFBD_Same_Conference']=flag
            counts['verified:CFBD_Same_Conference']+=1
    if number(home.get('Neutral_Site'))==0 and number(away.get('Neutral_Site'))==0:
        flip=role_flip(meetings,roles,fixture,canonical_id,at,backend)
        if flip is not None:
            for row in (home,away):
                for key in ('Prior_H2H_Home_Road_Flip','Opp_Prior_H2H_Home_Road_Flip'):
                    old=number(row.get(key))
                    if old is None:row[key]=flip;counts['added:'+key]+=1
                    elif old!=flip:counts['conflict:'+key]+=1
        else:counts['hold:prior_role_unverified']+=1
    else:counts['hold:neutral_or_unknown_current_role']+=1
    return dict(counts)
