"""R97 exact matched historical replay receipts. Never changes eligibility."""
import json,hashlib,base64,zlib
from functools import lru_cache
from ncaaf_v55_r97_data import DIGEST,PACKED
PIN='e9013a247b085c123c4e03af8c20e833cccd35fb6036f1029db31b5beb604b49'
@lru_cache(maxsize=1)
def evidence():
    raw=zlib.decompress(base64.b64decode(PACKED,validate=True))
    if hashlib.sha256(raw).hexdigest()!=DIGEST:raise ValueError('R97_RECEIPT_DRIFT')
    d=json.loads(raw)
    if d['pin']!=PIN or d['authority']!=0:raise ValueError('R97_PIN_DRIFT')
    return d
def fixed(reg,i,m,side,line,prior):
    from ncaaf_v55_r66 import key
    if prior.get('authority')!=0 or prior.get('status')=='R82_CORRECTED_SCOPE':return None
    k=key(i,m,side,line);e=evidence()['fixed'].get(k)
    if not e:return None
    r=reg.get('r66_scopes',{}).get(k,{})
    if (r.get('identity'),r.get('market'),r.get('side'),r.get('line'),r.get('scope_sample_sha256'),r.get('sample_sha256'),r.get('history_games'))!=(i,m,side,line,e['scope_sample_sha256'],e['full_sample_sha256'],e['games']):return None
    if (e['identity'],e['market'],e['side'],e['line'],e['games'])!=(i,m,side,line,prior.get('games')) or e['wlp']!=[prior.get(x) for x in ('wins','losses','pushes')]:return None
    return e
def ml(reg,i,side,book,odds,ref):
    from ncaaf_v55_r90 import profit
    scope=ref.get('scope') or {};net=profit(odds)
    if net is None or ref.get('authority')!=0 or ref.get('identity')!=i or ref.get('market')!='h2h' or ref.get('side')!=side or ref.get('book')!=book or ref.get('odds')!=odds or ref.get('line') is not None:return None
    band=min(19,int(20/(1+net)));b=book if book in reg.get('r90_books',[]) else '*'
    k='|'.join((i,b,side,str(band)));e=evidence()['ml'].get(k)
    if not e:return None
    # Check the active unified database, not merely the display copy.
    registry=reg.get('r90_scopes',{}).get('|'.join(('|'.join(i.split('|')[:3]),b,side,str(band))),{})
    for s in (scope,registry):
        if (s.get('scope_sha256'),s.get('price_sample_sha256'),s.get('games'))!=(e['scope_sha256'],e['price_sample_sha256'],e['games']) or e['wlp']!=[s.get(x) for x in ('wins','losses','pushes')]:return None
    return e
def attach(result,ids,k,reg):
    if reg.get('r63_database_sha256')!=PIN or reg.get('r90_database_pin')!=PIN or len(ids)!=1:return result
    ev=result.get('r91_evidence') or {};i=ids[0]
    if ev.get('identity')!=i or ev.get('authority')!=0 or result.get('decision') not in ('PASS','FORECAST ONLY') or result.get('authority',0)!=0 or not i.startswith('SYSTEM_MINER|'):return result
    _,m,side,book,line,odds,_=k[0]
    if m in ('spreads','totals') and line is not None:e=fixed(reg,i,m,side,line,result.get('r66_scope') or {})
    elif m=='h2h' and ev.get('status')=='MATCHED_ARCHIVED_REFERENCE_CONNECTED':e=ml(reg,i,side,book,odds,result.get('r90_reference') or {})
    else:return result
    if not e:return result
    status=e['status_counts'];n=e['games'];full=status.get('FULL_NUMERICAL_REPLAY',0)
    if sum(status.values())!=n:return result
    receipt=dict(e,status='FULL_NUMERICAL_REPLAY_ORIGINAL_PROOF_OPEN' if full==n else 'PARTIAL_NUMERICAL_REPLAY_ORIGINAL_PROOF_OPEN',original_rule_equivalence_certified=False,original_vintage_certified=False,selection_certified=False,receipt_sha256=DIGEST)
    return dict(result,r91_evidence=dict(ev,r97_matched_replay=receipt))
def display(e):
    if not e:return ''
    n=e['games'];s=e['status_counts'];f=s.get('FULL_NUMERICAL_REPLAY',0);d=s.get('PREDICATE_DISAGREEMENT',0);u=s.get('REPLAY_INCOMPLETE',0)
    return f'R97 matched historical numerical replay {f}/{n}; {d} predicate disagreements, {u} incomplete; original equivalence/vintage/selection not certified'
def summary(rows):
    r=[x['r91_evidence']['r97_matched_replay'] for x in rows if (x.get('r91_evidence') or {}).get('r97_matched_replay')]
    return {'exact_matched_scope_rows':len(r),'full_numerical_replay_scopes':sum(x['status']=='FULL_NUMERICAL_REPLAY_ORIGINAL_PROOF_OPEN' for x in r),'predicate_disagreement_rows':sum(x['status_counts'].get('PREDICATE_DISAGREEMENT',0) for x in r),'incomplete_rows':sum(x['status_counts'].get('REPLAY_INCOMPLETE',0) for x in r),'authority':0,'new_approved_records':0}
