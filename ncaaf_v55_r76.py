"""R76: exact capture explanation, display ranking, and evidence worklist.
No historical reconstruction or changes to recommendation authority.
"""
import math
from collections import Counter

LABELS={
 'TEAM_WINPCT_GE_600':'Prior team win percentage at least 60%',
 'CFBD_TALENT_POINTS_ADV_100PLUS':'CFBD talent-points advantage at least 100',
 'CFBD_EARLY_DOWN_PPA_DISADV_08':'At least 3 prior CFBD games; early-down PPA disadvantage of 0.08 or more',
 'TOTAL_45_52':'Opening total 45–52 (frozen predicate)',
}
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def scope_display(r):
    # Never mix WLP, confidence or EV from different scopes.
    for key in ('r66_scope','r65_scope'):
        s=r.get(key) or {}
        w,l,p,n=(s.get(k) for k in ('wins','losses','pushes','games'))
        if all(type(x) is int and x>=0 for x in (w,l,p,n)) and n and w+l+p==n:
            return {**{k:s.get(k) for k in ('wins','losses','pushes','games','posterior','research_ev','research_lower_ev','numerical_price_pass','assumed_minus110_pass','status','action')},'basis':key,'side':r.get('side'),'line':r.get('line'),'odds':r.get('odds')}
    return {}
def rank(r):
    # Only positive PLAY scopes with current-price metrics rank ordinary PASS.
    # Negative signals, conflicts and qualified recommendations retain R75 precedence.
    s=scope_display(r);ev=s.get('research_ev');lo=s.get('research_lower_ev')
    if r.get('decision')!='PASS' or not finite(ev) or not finite(lo) or s.get('action') not in (None,'PLAY') or (r.get('r65_scope') or {}).get('action')=='STAY_AWAY':
        return (0,0,0,0,0,0)
    return (int(s.get('numerical_price_pass') is True)+1,lo,ev,s['games'],s.get('posterior') or 0,1)
def trigger(r,e,reg,archive):
    if r['brain']!='SYSTEM_MINER':return {}
    sid=r['system'];definition=r['definition'];atoms=list(r.get('atoms') or [])
    native=reg.get('r64_native_records',{}).get(sid,{})
    spec=native if native.get('definition_sha256')==definition else archive.get('systems',{}).get('|'.join((r['brain'],sid,r['market'])),{})
    if (spec.get('definition_sha256') or spec.get('definition'))!=definition or sorted(spec.get('atoms',[]))!=sorted(atoms):
        return {'conditions':atoms,'description':' AND '.join(LABELS.get(a,a.replace('_',' ')) for a in atoms),'status':'DEFINITION_RECEIPT_UNAVAILABLE'}
    direction=spec.get('direction')
    values={}; anchors=[]
    # Only the SAME validated capture as the exact decision quote.
    if r.get('capture_verified') and r.get('capture')==e.get('signal_capture_ref'):
        if e.get('r64_native_receipt') and native.get('definition_sha256')==definition:
            receipt=e['r64_native_receipt']
            for prefix in ('home','away'):
                if receipt.get(prefix+'_state')=='TRUE':
                    anchors.append(prefix.upper())
                    values[prefix.upper()]={k:v for k,v in receipt.get(prefix+'_inputs',{}).items() if finite(v) or isinstance(v,str)}
        else:
            rec=e.get('r46_inputs') or {}
            for a in atoms:
                item=rec.get('conditions',{}).get(a,{})
                if item.get('fired') is True:
                    values[a]={k:v for k,v in item.get('inputs',{}).items() if finite(v)}
            anchors=['FROZEN UNIFIED PERSPECTIVE']  # do not infer a team from the selected bet
    return {'conditions':atoms,'description':' AND '.join(LABELS.get(a,a.replace('_',' ')) for a in atoms),'direction':direction,'trigger_perspective':anchors,'values':values,'status':'VERIFIED_LIVE_RECEIPT' if values else 'VALUES_NOT_AVAILABLE'}
def summary(rows,reg):
    work=[]
    for r in rows:
        s=scope_display(r)
        if r['market']!='spreads' or r['brain']!='SYSTEM_MINER' or r['decision']!='PASS' or s.get('numerical_price_pass') is not True:continue
        ident='|'.join(r[k] for k in ('brain','system','market','definition'))
        facts=reg.get('r65_source_facts',{}).get('items',{}).get(ident,{})
        rec=reg.get('r66_records',{}).get(ident,{})
        from ncaaf_v55_r66 import key
        exact=reg.get('r66_scopes',{}).get(key(ident,r['market'],r['side'],r['line']),{})
        work.append(dict(**{k:r.get(k) for k in ('game','system','definition','capture','atoms','side','line','odds','book','history_holds')},scope=s,
                         historical_sample_sha256=facts.get('sample_sha256') or rec.get('reference_sample_sha256'),source_sha256=facts.get('source_sha256'),saved_source_facts=rec.get('source_facts',facts.get('facts',{})),source_receipts=facts.get('sources',{}),scope_sample_sha256=exact.get('scope_sample_sha256'),reference_sample_kind=rec.get('reference_sample_kind'),reference_rows=rec.get('reference_rows'),regraded_rows=rec.get('regraded_rows')))
    return {'spread_numeric_pass_held':len(work),'distinct_systems':len({x['system'] for x in work}),'holds':dict(Counter(h for x in work for h in x['history_holds'] or [])),'worklist':work}
def bind(opinions,captures):
    # Exact capture ref + identity + quote. No substitution from another book.
    for g,ops in opinions.items():
        for o in ops:
            k=(str(g),o.get('brain'),o.get('system'),o.get('definition_sha256'),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('quote_utc'),o.get('signal_capture_ref'))
            row=captures.get(k)
            if row:
                o['r76_trigger']=row.get('r76_trigger',{})
                o['r76_scope']=scope_display(row)
def capture_key(r):
    return (str(r['game']),r['brain'],r['system'],r['definition'],r['market'],r['side'],r['book'],r['line'],r['odds'],r['quote'],r['capture'])
