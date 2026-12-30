"""R75 display-only history and independent quote continuity receipts.
No research discovery, decision promotion, timestamp rewriting or wagers.
"""
from datetime import timedelta
import math,json
from collections import Counter,defaultdict

def history_record(src,basis,*,paper=False):
    if not isinstance(src,dict):return None
    w,l,p=(src.get(k) for k in ('wins','losses','pushes'))
    # Native published samples explicitly count decisive outcomes only.
    n=src.get('games',src.get('decisions',src.get('reference_rows')))
    if p is None and src.get('decisions') is not None and isinstance(w,int) and isinstance(l,int) and n==w+l:
        p=0
        basis += ' — decisive outcomes only'
    if not all(type(i) is int and i>=0 for i in (w,l,p,n)) or n==0 or n!=w+l+p:return None
    prob=src.get('posterior',src.get('posterior_prob'))
    def finite(x):return x if type(x) in (int,float) and math.isfinite(x) else None
    prob=finite(prob)
    return dict(wins=w,losses=l,pushes=p,games=n,basis=basis,posterior=prob if prob is not None and 0<=prob<=1 else None,
                actual_price_roi=finite(src.get('paper_roi') if paper else src.get('actual_price_roi')),
                assumed_minus110_roi=finite(src.get('assumed_minus110_roi',src.get('roi_at_assumed_minus110'))))

def saved_history(row,source):
    h=row.get('history') or {}
    full=history_record(row.get('r65_history'),str((row.get('r65_history') or {}).get('basis') or 'Saved historical reference')) or history_record(h,str(h.get('basis') or 'Saved historical reference'))
    corrected=row.get('r66_history') or {}
    if corrected.get('basis') in ('R82_QUOTED_REFERENCE_RECONSTRUCTED','R81_RECOVERED_OPENING_REFERENCE_ONLY'):
        full=history_record(corrected,corrected['basis']) or full
    if not full:
        x=row.get('r66_history') or {}
        full=history_record(x,str(x.get('basis') or 'Recovered historical reference'))
    if not full:
        full=history_record(h.get('native_original_full_history'),'Native original full history')
    paper=history_record(source,'Recorded 2026 paper results — original odds',paper=True) if isinstance(source,dict) and source.get('definition')==row.get('definition') else None
    return {'reference':full,'paper':paper,'status':'SAVED_RECORD' if full or paper else 'NO_SAVED_WLP_RECORD'}

def pair_signature(rows):
    import ncaaf_v55_backend as b
    if len(rows)!=2:return None
    out={}
    for r in rows:
        side=r['side']; line=r.get('line');odds=r.get('odds')
        if side in out or b.profit(odds) is None:return None
        out[side]=[line,odds]
    return out

def bind_opinions(opinions,scenarios,pairs):
    """Attach display reference to exact definition+side+quote; retain original
    full decision proof and record both sides of the exact decision price."""
    import ncaaf_v55_backend as b
    def ident(g,o):
        return (str(g),o.get('brain'),o.get('system'),o.get('definition_sha256',o.get('definition')),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),b.clock(o.get('quote_utc',o.get('quote'))))
    by={ident(r['game'],r):r.get('r75_saved_history') for r in scenarios}
    exact_history=defaultdict(dict)
    for k,v in by.items():
        if v:exact_history[k[:6]][json.dumps(v,sort_keys=True)]=v
    groups=defaultdict(list)
    for k,p in pairs.items():
        g,m,side,book,line,odds,stamp=k[0]
        groups[g,m,book,k[1]].append({'side':side,'line':line,'odds':odds,'stamp':stamp,'old':b.clock(p.get('oldest_pair_quote_observed_at_utc'))})
    for g,ops in opinions.items():
        for o in ops:
            k=ident(g,o);record=by.get(k)
            alternatives=exact_history.get(k[:6],{})
            if not record and len(alternatives)==1:record=next(iter(alternatives.values()))
            if record:o['r75_saved_history']=record
            if o.get('decision') not in ('TEST BET','TEST STRONG BET'):continue
            items=groups.get((str(g),o['market'],o['book'],b.clock(o['kickoff_utc'])),[])
            sig=pair_signature(items)
            side=next((x for x in items if x['side']==o['side']),{})
            if sig and side.get('stamp')==b.clock(o['quote_utc']) and side.get('old')==b.clock(o['oldest_quote_utc']) and sig.get(o['side'])==[o['line'],o['odds']]:
                o['r75_original_pair']=sig

def confirmation(g,o,latest,at,decision_at):
    import ncaaf_v55_backend as b
    kick=b.clock(o.get('kickoff_utc'));old=b.clock(o.get('oldest_quote_utc'))
    if not (kick and old and decision_at and old<=decision_at<=at<kick and at-decision_at<=timedelta(minutes=90)):
        return {'status':'DECISION_OR_FIXTURE_EXPIRED'}
    rows=[x for x in latest if str(x.get('game_id'))==str(g) and x.get('market')==o.get('market') and x.get('book')==o.get('book') and b.clock(x.get('kickoff_utc'))==kick]
    sig=pair_signature(rows)
    if not sig or not o.get('r75_original_pair'):return {'status':'NO_VERIFIED_TWO_SIDED_QUOTE'}
    if sig!=o['r75_original_pair']:return {'status':'PRICE_OR_LINE_CHANGED'}
    times=[b.clock(r.get('quote_observed_at_utc')) for r in rows]
    # Both sides must have genuine, newer observations. Never refresh a stored
    # timestamp using the read clock or the arrival of an unrelated game.
    orig=b.clock(o.get('quote_utc'))
    if not all(t and orig<t<=at and at-t<=timedelta(minutes=30) and t<kick for t in times):
        return {'status':'NO_NEW_FRESH_PAIR'}
    if not all(r.get('paired_source_verified') is True and r.get('quote_capture_ref') for r in rows):
        return {'status':'QUOTE_PROVENANCE_HOLD'}
    return {'status':'CONFIRMED_UNCHANGED','oldest_verified_utc':min(times).isoformat(),
            'confirmed_at_utc':at.isoformat(),'source_refs':[r['quote_capture_ref'] for r in rows],
            'original_quote_utc':o['quote_utc'],'pair':sig}

def read_confirmations(frame,meta,client,at):
    """Read-only display confirmation. Only recheck near expiration; full
    scheduled scoring remains the sole decision publisher."""
    import ncaaf_v55_backend as b
    if meta.get('r75_backend_revision')!='R75' or meta.get('publication_status')!='PASS':return {}
    due=[]
    rows=frame.to_dict('records')
    for r in rows:
        g=str(r.get('Game_ID') or r.get('game_id') or '')
        try:ops=json.loads(r.get('V55_R26L_Opinions_JSON') or '[]')
        except (ValueError,TypeError):continue
        for o in ops:
            old=b.clock(o.get('oldest_quote_utc'));kick=b.clock(o.get('kickoff_utc'))
            if o.get('decision') in ('TEST BET','TEST STRONG BET') and old and kick and at<kick and at-old>=timedelta(minutes=45):
                due.append((g,o))
    if not due:return {}
    def key(g,o):return json.dumps([str(g),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('system')],separators=(',',':'))
    decision=b.clock(meta.get('r74_decision_at_utc'))
    if not decision or not timedelta(0)<=at-decision<=timedelta(minutes=90):
        return {key(g,o):{'status':'DECISION_OR_FIXTURE_EXPIRED'} for g,o in due}
    try:
        from google.cloud import bigquery
        name='sharplogger.sharp_data.sharp_moves_master'
        fields={f.name for f in client.get_table(name).schema}
        need={'Sport','Market','Game_Start','Home_Team_Norm','Away_Team_Norm','Outcome','Snapshot_Timestamp','Value','Odds_Price'}
        books={'Bookmaker','Book'}&fields
        if not need<=fields or not books:raise ValueError('SOURCE_FIELDS_MISSING')
        cols=','.join('`'+x+'`' for x in sorted(need|books))
        cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter('now','TIMESTAMP',at),bigquery.ArrayQueryParameter('kicks','TIMESTAMP',list(sorted({b.clock(o['kickoff_utc']) for g,o in due})))])
        q=f"""SELECT DISTINCT {cols} FROM `{name}` WHERE UPPER(TRIM(CAST(Sport AS STRING)))='NCAAF'
            AND Game_Start IN UNNEST(@kicks) AND Game_Start>@now
            AND Snapshot_Timestamp BETWEEN TIMESTAMP_SUB(@now,INTERVAL 60 MINUTE) AND @now
            AND Snapshot_Timestamp<Game_Start"""
        raw=[dict(r.items()) for r in client.query(q,job_config=cfg).result()]
        latest,_=b._v55_r39_latest_pairs(rows,raw,asof=at,canonical=True)
        return {key(g,o):confirmation(g,o,latest,at,decision) for g,o in due}
    except Exception as e:
        return {key(g,o):{'status':'QUOTE_READ_HOLD','error':type(e).__name__} for g,o in due}

def effective_old(g,o,meta,at,old):
    """Never replace the original quote or proof. A validated read-only
    receipt can extend display freshness for the last computed research bet."""
    import ncaaf_v55_backend as b
    if o.get('decision') not in ('TEST BET','TEST STRONG BET') or meta.get('r75_backend_revision')!='R75':return old,None
    k=json.dumps([str(g),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('system')],separators=(',',':'))
    r=(meta.get('r75_quote_confirmations') or {}).get(k)
    if not r:return old,None
    if r.get('status')=='PRICE_OR_LINE_CHANGED':return None,r
    t=b.clock(r.get('oldest_verified_utc'));confirmed=b.clock(r.get('confirmed_at_utc'))
    original=b.clock(o.get('quote_utc'));dec=b.clock(meta.get('r74_decision_at_utc'))
    if r.get('status')=='CONFIRMED_UNCHANGED' and r.get('original_quote_utc')==o.get('quote_utc') and r.get('pair')==o.get('r75_original_pair') and len(r.get('source_refs') or [])==2 and t and confirmed and original and dec and original<t<=confirmed<=at and at-t<=timedelta(minutes=30) and timedelta(0)<=at-dec<=timedelta(minutes=90):
        return t,r
    return old,r
