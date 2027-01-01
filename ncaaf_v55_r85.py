"""R85 read-only overlay. Numerical rule replay is not historical vintage or selection proof."""
import os
import ncaaf_v55_research_database as db
PIN='8a47e481ce9c444bac18f04fb6950b2c8faf48a2505c837016ca4327739a6a26'
PARENT='978d95d8e361421ad1a92e78a5c93c69f2645178d839172200115afb393a8d15'
EVIDENCE='38b69e8f662512207ac151af60d1d655cfdeb1c86ed18c2c3538896f828c61e6'
R84='fb89eaf297f8dbed05e928bf7164360b954ef27973b88ca653de8b35588c37e3'
PROVIDER='ed3bf1d1e117bd383950a3981462e81604c80b5584625d0419af45225fab5c50'
def req(ok,msg):
 if not ok:raise ValueError(msg)
def sha(x):return db.digest(db.canonical(x))
def validate(doc):
 p=doc['r85_recovered_evidence'];old=doc['r84_matched_evidence'];m=p['moneyline_archive'];s=p['scopes'];a=p['archived_scope_samples']
 req(p['schema']=='R85_RECOVERED_EVIDENCE_V1' and p['parent_sha256']==PARENT and p['r84_evidence_sha256']==doc['r84_matched_evidence_sha256']==R84 and p['atom_provider_sha256']==PROVIDER==doc['sources']['live_miner_library']['document']['atom_provider_sha256'] and sha(p)==doc['r85_recovered_evidence_sha256']==EVIDENCE,'R85_EVIDENCE_DRIFT')
 req(p['authority']==p['new_approved_records']==0 and len(s)==p['scope_inventory']==14 and set(s)==set(old['scopes'])==set(p['proof_rows']) and len(a)==6,'R85_INVENTORY_DRIFT')
 req(p['counts']=={'complete_numeric_replays':282,'missing_component_occurrences':222,'FROZEN_PROVIDER_TRUE_STORED_VINTAGE_UNVERIFIED':210,'ORIGINAL_PATHI_INPUT_UNAVAILABLE':12},'R85_COUNT_DRIFT')
 for k,r in s.items():
  o=old['scopes'][k];req(all(r[x]==o[x] for x in ('identity','side','line','scope_sample_sha256','games')) and r['previous_all_atoms_replayed']==o['all_atoms_replayed']<=r['all_atoms_replayed']<=r['games'] and r['authority']==0 and all(r[x] is False for x in ('rule_equivalence_verified','pregame_feature_lineage_verified','selection_control_verified','new_recommendation_eligible')) and len(p['proof_rows'][k])==r['games'] and sum(x['complete_numeric_replay'] is True for x in p['proof_rows'][k])==r['all_atoms_replayed'],'R85_SCOPE_DRIFT')
 for k,r in a.items():
  o=doc['r66_recovered']['scopes'][k];req(r['identity']==o['identity'] and r['scope_sample_sha256']==o['scope_sample_sha256']==sha(r['rows']) and r['full_sample_sha256']==o['sample_sha256'] and len(r['rows'])==o['history_games'] and r['authority']==0,'R85_ARCHIVE_SAMPLE_DRIFT')
 req(m['rows']==7711==len(m['rows_with_prices']) and m['games']==3975 and m['valid_pairs']==7652 and m['raw_pair_matches']==6934 and m['historical_price_scope_certified'] is False and m['authority']==0 and all(x['original_pregame_quote_time_verified'] is False and x['opening_price_verified'] is False for x in m['rows_with_prices']),'R85_MONEYLINE_EVIDENCE_DRIFT')
def projection(doc,pin):
 p=doc.get('r85_recovered_evidence')
 if not p:return {}
 from ncaaf_v55_r86 import PIN as child_pin,EVIDENCE as child_evidence
 from ncaaf_v55_r88 import child as r88_child
 req(pin==PIN or ((pin==child_pin or r88_child(doc)) and doc.get('r86_reconciled_evidence_sha256')==child_evidence),'R85_DATABASE_PIN_DRIFT')
 return {'r85_load_status':'LOADED','r85_evidence_sha256':doc['r85_recovered_evidence_sha256'],'r85_scopes':p['scopes'],'r85_cached_scopes':{k:{**{f:v for f,v in r.items() if f!='rows'},'games':len(r['rows'])} for k,r in p['archived_scope_samples'].items()},'r85_moneyline_archive':{k:v for k,v in p['moneyline_archive'].items() if k!='rows_with_prices'},'r85_counts':p['counts']}
def active(reg):
 from ncaaf_v55_r86 import active as child_active
 return reg.get('r85_load_status')=='LOADED' and (reg.get('r63_database_sha256')==PIN or child_active(reg)) and os.getenv('NCAAF_V55_R84_ENABLED')=='1'
def compare(result,ids,k,pair,reg,at,captures):
 if not active(reg) or len(ids)!=1 or len(captures)!=1 or not captures[0]:return result
 g,m,side,book,line,odds,qt=k[0]
 if m not in ('spreads','totals') or line is None:return result
 if result.get('research_disposition') in ('LIVE_PRICE_HOLD','LIVE_INPUT_HOLD','LOOKUP_UNAVAILABLE','RECOGNIZED_PRICE_SCOPE_UNAVAILABLE','NO_MATCH','FORECAST_ONLY'):return result
 sk=sha(('R58B_FROZEN_JOINT_V1',(ids[0],),m,side,float(line)));s=reg['r85_scopes'].get(sk);a=reg['r85_cached_scopes'].get(sk);shown=result.get('r66_scope') or {};old=result.get('r84_evidence') or {}
 if s and (s['identity']!=ids[0] or s['scope_sample_sha256']!=old.get('scope_sample_sha256') or s['games']!=shown.get('games')):s=None
 if a and (a['identity']!=ids[0] or a['games']!=shown.get('games') or shown.get('status')=='R82_CORRECTED_SCOPE'):a=None
 if not (s or a):return result
 e={'scope_replay':s,'cached_sample':a,'original_pregame_vintage_verified':False,'selection_control_verified':False,'authority':0}
 return dict(result,r85_evidence=e)
def summary(reg,results):
 return {'load_status':'LOADED','evidence_sha256':reg['r85_evidence_sha256'],'exact_scope_inventory':len(reg['r85_scopes']),'archived_scope_samples':len(reg['r85_cached_scopes']),'counts':reg['r85_counts'],'moneyline_archive':reg['r85_moneyline_archive'],'live_exact_scope_matches':sum(bool(x.get('r85_evidence')) for x in results),'new_approved_records':0}
