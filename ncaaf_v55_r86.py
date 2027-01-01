"""R86 exact immutable recovered evidence and per-evaluation diagnostics. No decision authority."""
import collections,os
import ncaaf_v55_research_database as db
PIN='3a23c9e5b10dc23ba34d3af3bd150cd25ff7a19b14b16b11d935d173d1a616dc'
PARENT='8a47e481ce9c444bac18f04fb6950b2c8faf48a2505c837016ca4327739a6a26'
EVIDENCE='3fd944d1ae96aeb136604f7f05ae52af0e565b19c17e76c5d40b21911449c267'
R85='38b69e8f662512207ac151af60d1d655cfdeb1c86ed18c2c3538896f828c61e6'
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(v):return db.digest(db.canonical(v))
def validate(doc):
    p=doc['r86_reconciled_evidence']
    req(p['schema']=='R86_RECONCILED_EVIDENCE_V1' and p['parent_sha256']==PARENT and p['parent_r85_evidence_sha256']==doc['r85_recovered_evidence_sha256']==R85 and sha(p)==doc['r86_reconciled_evidence_sha256']==EVIDENCE,'R86_EVIDENCE_DRIFT')
    req(p['authority']==p['new_approved_records']==doc['bet_authority']==0,'R86_AUTHORITY_DRIFT')
    s=p['pathi_scope'];old=doc['r85_recovered_evidence']['scopes'][s['scope_key']]
    req(s['identity']==old['identity'] and s['scope_sample_sha256']==old['scope_sample_sha256'] and s['games']==old['games']==12,'R86_SCOPE_DRIFT')
    missing={(int(x['season']),str(x['game'])) for x in doc['r85_recovered_evidence']['proof_rows'][s['scope_key']] if (x.get('new_component_evidence',{}).get('EXPERT_PATHI_ANY') or {}).get('status')=='ORIGINAL_PATHI_INPUT_UNAVAILABLE'}
    req({(int(x['target']['season']),str(x['target']['game'])) for x in s['rows']}==missing and len(s['rows'])==12 and s['retrospective_firing_matches']==12 and s['original_raw_input_replays']==0,'R86_PATHI_SCOPE_DRIFT')
    req(all(not x['original_pregame_capture_verified'] and not x['exact_raw_provider_replay_verified'] and not x['selection_control_verified'] and x['authority']==0 for x in s['rows']) and sum(len(x['expert_occurrences']) for x in s['rows'])==33,'R86_PATHI_PROOF_UPGRADE')
    req(len(p['native_definition_crosswalk'])==37 and len(p['selection_candidates'])==132 and sum(x['candidate_rows'] for x in p['selection_candidates'].values())==6625,'R86_INVENTORY_DRIFT')
    for i,x in p['native_definition_crosswalk'].items():
        row=x['row'];req(i in doc['runtime_identities'] and i=='|'.join(('SYSTEM_MINER',row['mechanism_id'],row['market'],row['definition_sha256'])) and x['historical_rule_equivalence_verified'] is False,'R86_NATIVE_DEFINITION_DRIFT')
    req(all(x['selection_control_verified'] is False for x in p['selection_candidates'].values()) and p['moneyline_staging']['populated_open_prices']==0 and p['moneyline_staging']['original_price_scope_certified'] is False and p['counts']['numerical_replays_unchanged']==282==doc['r85_recovered_evidence']['counts']['complete_numeric_replays'],'R86_PROOF_UPGRADE')
def projection(doc,pin):
    p=doc.get('r86_reconciled_evidence')
    if not p:return {}
    from ncaaf_v55_r88 import child as r88_child
    req(pin==PIN or r88_child(doc),'R86_DATABASE_PIN_DRIFT')
    s=p['pathi_scope']
    return {'r86_load_status':'LOADED','r86_evidence_sha256':EVIDENCE,'r86_counts':p['counts'],'r86_pathi_scope':{k:v for k,v in s.items() if k!='rows'},'r86_native_definitions':list(p['native_definition_crosswalk']),'r86_selection_candidates':{k:{f:v[f] for f in ('candidate_rows','prior_season_selection_rows','original_signal_certified_rows','selection_control_verified')} for k,v in p['selection_candidates'].items()},'r86_moneyline_staging':{k:v for k,v in p['moneyline_staging'].items() if k!='rows'}}
def active(reg):
    from ncaaf_v55_r88 import loaded
    return (reg.get('r63_database_sha256')==PIN or loaded(reg)) and reg.get('r86_load_status')=='LOADED' and reg.get('r86_evidence_sha256')==EVIDENCE and os.getenv('NCAAF_V55_R84_ENABLED')=='1'
def category(h):
    if h in ('R91_ML_EXACT_HISTORICAL_SAMPLE_UNAVAILABLE','R91_ML_MATCHED_PRICE_BAND_UNAVAILABLE'):return 'DATA NOT CONNECTED'
    if h=='R91_ML_REFERENCE_NUMERICAL_SCREEN_NOT_PASSED':return 'PERFORMANCE FAIL'
    if h.startswith('R91_ML_'):return 'VERIFICATION REQUIRED'
    if h=='MONEYLINE_PRICE_HISTORY_NOT_IMPLEMENTED':return 'DATA NOT CONNECTED'
    if h in ('SAVED_PERFORMANCE_NOT_PASSED','CURRENT_PRICE_EV_NOT_PASSED','SAVED_NEGATIVE_REFERENCE_NOT_AUTHORIZED','JOINT_RESEARCH_NOT_QUALIFIED_PERFORMANCE','DIRECT_CONFLICT'):return 'PERFORMANCE FAIL'
    if h in ('JOINT_NOT_IN_FROZEN_RESEARCH_REGISTRY','NO_EXACT_SAVED_DEFINITION'):return 'NO SAVED MATCH'
    if h=='FORECAST_ONLY':return 'FORECAST ONLY'
    if h=='NO_SAVED_PASSING_RESEARCH_DECISION':return 'SAVED DECISION ABSENT'
    if any(x in h for x in ('MISSING','UNVERIFIED','NOT_VERIFIED','UNRESOLVED','NOT_ESTABLISHED','NOT_SAVED','UNAVAILABLE','COMPONENT_VALIDATION','R84_','R82_','INPUT_HOLD')):return 'VERIFICATION REQUIRED'
    return 'REVIEW REQUIRED'
def source(h):
    if h=='R91_ML_EXACT_HISTORICAL_SAMPLE_UNAVAILABLE':return 'Exact historical sample for this definition is not in the R90 pinned reference catalog'
    if h=='R91_ML_MATCHED_PRICE_BAND_UNAVAILABLE':return 'Exact full historical sample exists; no comparable archived quote band for the current side and price'
    if h=='R91_ML_ARCHIVE_PRICE_TIMING_UNVERIFIED':return 'R90 R7/R9 matched archived quote band connected; historical quote timing/executability not certified'
    if h=='R91_ML_ORIGINAL_RULE_AND_PREGAME_VINTAGE_UNVERIFIED':return 'R90 original sample hash verified; original rule inputs and historical pregame vintage not certified'
    if h=='R91_ML_ORIGINAL_SELECTION_CONTROL_UNVERIFIED':return 'Original selection-control proof remains unverified'
    if h=='R91_ML_REFERENCE_NUMERICAL_SCREEN_NOT_PASSED':return 'Recovered matched-price reference failed the numerical screen at the current price (reference only)'
    if h=='R91_ML_REFERENCE_NUMERICAL_SCREEN_UNAVAILABLE':return 'Recovered matched-price reference lacks a complete numerical screen'
    if h=='MONEYLINE_PRICE_HISTORY_NOT_IMPLEMENTED':return 'R85 CFBD provider archive: 7,711 rows; R86 CFBD staging: 0 opening prices, 1,729 close-side rows; original timing not certified'
    if any(x in h for x in ('PREGAME','VINTAGE')):return 'R83/R85 stored CFBD/PT records and R86 expert/frozen-event ledgers; original pregame chronology not verified'
    if 'EQUIVALENCE' in h:return 'R66 exact reference, R84/R85 matched replay and R86 immutable native definition crosswalk; full rule equivalence not established'
    if 'SELECTION' in h or 'COMPONENT_VALIDATION' in h:return 'Frozen rule evidence v3 and retrospective decision ledger; scope selection proof not established'
    if 'LIVE_COMPONENT' in h or 'LIVE_INPUT' in h:return 'Exact current capture and component receipt; inspect producer input and paired quote'
    if category(h)=='NO SAVED MATCH':return 'Unified immutable research registry; no exact identity/combination located'
    if category(h)=='PERFORMANCE FAIL':return 'Saved matched-scope statistics and current price screen'
    if 'REFERENCE' in h or 'DECISION' in h:return 'Unified research registry and exact saved scope; inspect recorded disposition'
    return 'Exact evaluator hold; inspect current audit'
def compare(result,ids,k,pair,reg,at,captures):
    if not active(reg):return result
    g,m,side,book,line,odds,qt=k[0]
    ids=tuple(sorted(ids));holds=list(result.get('holds') or [])
    evidence={'categories':sorted({category(h) for h in holds}),'gaps':[{'hold':h,'category':category(h),'source':source(h)} for h in holds],
              'native_definition_hash_matches':sum(i in reg['r86_native_definitions'] for i in ids),'selection_candidate_identities':sum(i in reg['r86_selection_candidates'] for i in ids),'selection_candidate_rows':sum(reg['r86_selection_candidates'].get(i,{}).get('candidate_rows',0) for i in ids),'selection_control_verified':False,'authority':0}
    s=reg['r86_pathi_scope'];old=(result.get('r85_evidence') or {}).get('scope_replay') or {}
    if len(ids)==len(captures)==1 and captures[0] and m=='spreads' and line is not None:
        sk=sha(('R58B_FROZEN_JOINT_V1',ids,m,side,float(line)))
        if sk==s['scope_key'] and ids[0]==s['identity'] and old.get('scope_sample_sha256')==s['scope_sample_sha256'] and old.get('games')==s['games']:
            evidence['pathi']={'retrospective_firing_matches':12,'games':12,'original_raw_input_replays':0,'pregame_verified':False}
    if m=='h2h' and 'MONEYLINE_PRICE_HISTORY_NOT_IMPLEMENTED' in holds:evidence['moneyline']={'archive_rows':reg.get('r85_moneyline_archive',{}).get('rows',0),'staging_open_prices':0,'staging_close_side_rows':1729,'original_price_scope_certified':False}
    return dict(result,r86_evidence=evidence)
def bind(opinions,captures):
    for g,ops in opinions.items():
        for o in ops:
            k=(str(g),o.get('brain'),o.get('system'),o.get('definition_sha256'),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('quote_utc'),o.get('signal_capture_ref'))
            row=captures.get(k)
            if row and row.get('r86_evidence'):o['r86_evidence']=row['r86_evidence']
def summary(reg,results):
    matched=[r for r in results if 'r86_evidence' in r]
    per_game=collections.defaultdict(collections.Counter)
    per_brain=collections.defaultdict(collections.Counter)
    for result in matched:
        ev=result['r86_evidence'];per_game[str(result.get('game',''))].update(g['hold'] for g in ev['gaps'])
        for brain in {i.split('|')[0] for i in result.get('components',[])}:per_brain[brain].update(ev['categories'])
    return {'load_status':'LOADED','evidence_sha256':reg['r86_evidence_sha256'],'counts':reg['r86_counts'],'per_game_hold_counts':{k:dict(v) for k,v in per_game.items()},'per_brain_category_counts':{k:dict(v) for k,v in per_brain.items()},'live_diagnostic_occurrences':len(matched),'category_counts':dict(collections.Counter(c for r in matched for c in r['r86_evidence']['categories'])),'hold_counts':dict(collections.Counter(g['hold'] for r in matched for g in r['r86_evidence']['gaps'])),'live_pathi_scope_matches':sum(bool(r['r86_evidence'].get('pathi')) for r in matched),'live_moneyline_holds':sum(bool(r['r86_evidence'].get('moneyline')) for r in matched),'new_approved_records':0}
