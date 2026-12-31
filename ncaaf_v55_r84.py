"""R84 exact saved-scope evidence connection. Offline build; runtime lookup only.
A recovered PT atom is not a complete rule or a selection-control certificate.
Existing R65/R66/R82 recommendations retain precedence. No new independent vote.
"""
import os,math
from collections import Counter
import ncaaf_v55_research_database as db
PARENT='a173ddb31bb85640507ff8209bd75cc772caae7205625ab3889d173cc78fa10a'
R83_EVIDENCE='eee93d58c36774830c27f09ad866c1c5b0cf8c2c88d5ebfe9db913e1c7a99cf5'
SCHEMA='R84_MATCHED_SOURCE_EVIDENCE_V1'
TALENT='UNIFIED-F0114816BE046BDC72C7529C'
def enabled():
    return os.getenv('NCAAF_V55_R84_ENABLED')=='1' and os.getenv('NCAAF_V55_R82_ENABLED')=='1' and os.getenv('NCAAF_V55_R68_ENABLED')=='1' and os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF').upper()=='OFF'
def require(x,m):
    if not x:raise ValueError(m)
def digest(x):return db.digest(db.canonical(x))
def key(ident,side,line):return digest(('R58B_FROZEN_JOINT_V1',(ident,),'spreads',side,float(line)))
def finite(v):return type(v) in (int,float) and math.isfinite(v)
def _input_status(e,atom):
    # R81 already evaluated these saved values with the original atom provider.
    # No reconstruction from the final score or inferred absent inputs.
    from ncaaf_v55_r82 import trusted_source
    inp=(e.get('inputs') or {}).get(atom,{})
    vals=inp.get('values') or {};src=inp.get('sources') or {}
    if not vals or set(vals)!=set(src) or not all(finite(x) for x in vals.values()):return 'MISSING_SAVED_INPUT'
    state=(e.get('states') or {}).get(atom)
    if state is not True:return 'SAVED_PREDICATE_NOT_TRUE' if state is False else 'MISSING_SAVED_PREDICATE'
    if atom.startswith('EXPERT_'):return 'EXPERT_ORIGINAL_PERSPECTIVE_UNVERIFIED'
    if all(isinstance(x,str) and trusted_source(x) for x in src.values()):return 'REPLAY_TRUE_TRUSTED_CFBD_PRIOR'
    return 'REPLAY_TRUE_VINTAGE_UNVERIFIED'
def _side_evidence(row,side):
    if not row or row.get('side')!=side:return {}
    firing='HOME' if side=='AWAY' else 'AWAY' # all R83 target definitions are FADE
    evidence=[e for e in row.get('evidence',[]) if e.get('perspective')==firing]
    return evidence[0] if len(evidence)==1 else {}
def _selection(e,sid):
    info=e['selection']['original_native_records'].get(sid,{})
    original=info.get('original_mechanism') or {}
    native=info.get('native_record') or {}
    ids={sid,native.get('representative_system_id')}
    ids.discard(None)
    artifacts=e['selection'].get('additional_exact_artifacts',{})
    exact={}
    for name in ('exact_firings','exact_mechanisms','discovery_only_representatives'):
        a=artifacts.get(name,{})
        rows=[r for r in a.get('exact_id_rows',[]) if any(str(v) in ids for v in r.values())]
        # Retain original selected representatives and actual flags as supplied;
        # no semantic inference from a filename or a similar outcome.
        exact[name]={'rows':len(rows),'columns':a.get('columns',[]),'definition_exact_records':rows if name!='exact_firings' else [],'hold':a.get('hold')}
    # Compare explicit discovery-only representative identifiers, if the
    # retained export actually names one. Never mistake the originally
    # selected representative column for the discovery-only alternative.
    fields=('discovery_only_representative_system_id','discovery_representative_system_id',
            'discovery_only_system_id','discovery_only_representative_id','discovery_representative_id')
    discovery=[]
    for row in exact['discovery_only_representatives']['definition_exact_records']:
        for f in fields:
            if row.get(f):discovery.append((f,row[f]))
    values={v for f,v in discovery};representative=native.get('representative_system_id')
    rep_status='EXPLICIT_DISCOVERY_REPRESENTATIVE_UNAVAILABLE'
    if len(values)==1 and representative:rep_status='EXACT_DISCOVERY_REPRESENTATIVE_MATCH' if representative in values else 'DISCOVERY_REPRESENTATIVE_DIFFERS'
    elif len(values)>1:rep_status='DISCOVERY_REPRESENTATIVE_AMBIGUOUS'
    r55=e['selection']['selection_detail'].get('r55_archive',{}).get('miner_selection',{}).get('scalar_metadata',{})
    return {'native_confirmation_pass':original.get('confirmation_pass'),'native_live_eligible':native.get('native_live_eligible'),'split_audit':original.get('split_audit'),'retained_artifacts':exact,'discovery_representative_status':rep_status,'explicit_discovery_representatives':discovery,'original_search_adjustment_certified':r55.get('adjustment_certified'),'original_search_complete_certified':r55.get('complete_search_certified'),'matched_scope_control_verified':False}
def _matched_nonpt(row,scope_row,atoms):
    e=_side_evidence(row,scope_row['side'])
    return {a:_input_status(e,a) for a in atoms if not a.startswith('PTIDX_')}
def blockers(s):
    b=[]
    if not s['component_rule_equivalence_verified']:b.append('R84_FULL_MATCHED_RULE_EQUIVALENCE_UNVERIFIED')
    if not s['pregame_feature_lineage_verified']:b.append('R84_HISTORICAL_INPUT_VINTAGE_UNVERIFIED')
    if not s['selection_control_verified']:b.append('R84_MATCHED_SCOPE_SELECTION_CONTROL_UNVERIFIED')
    if s['component_matches']!=s['games']:b.append('R84_SAVED_REFERENCE_COMPONENT_DIFFERENCE')
    if s['numerical_reference_pass'] is not True:b.append('SAVED_PERFORMANCE_NOT_PASSED')
    return b
def build(doc):
    """One-time build from saved R83/R81/R82 data only; no research or repricing."""
    e=doc['r83_source_recovery']
    require(doc.get('r83_source_recovery_sha256')==R83_EVIDENCE and digest(e)==R83_EVIDENCE,'R84_R83_EVIDENCE_PIN_DRIFT')
    require(e['authority']==0 and e['selection']['selection_control_verified'] is False,'R84_R83_AUTHORITY_DRIFT')
    r81=doc['r81_integrity'];require(digest(r81)==doc['r81_integrity_sha256'],'R84_R81_DIGEST_DRIFT')
    records={};scopes={};proof_rows={}
    for ident,r in e['pt_systems'].items():
        sid=ident.split('|')[1];rr=doc['r66_recovered']['records'][ident]
        require(rr['reference_sample_sha256']==r['reference_sample_sha256'],'R84_SAMPLE_DRIFT')
        selection=_selection(e,sid)
        spec=doc.get('r64_native_records',{}).get(sid) or doc['sources']['r46_archive']['document']['systems'].get(ident.rsplit('|',1)[0],{})
        require((spec.get('definition_sha256') or spec.get('definition'))==ident.split('|')[-1] and spec.get('direction')=='FADE' and sorted(spec.get('atoms',[]))==sorted(r['atoms']),'R84_FROZEN_RULE_DRIFT:'+sid)
        records[ident]={'reference_sample_sha256':r['reference_sample_sha256'],'atoms':r['atoms'],'source_counts':r['counts'],'selection':selection,'authority':0}
        prior=r81['occurrences'].get(sid,[])
        index={(int(x['season']),str(x['game'])):x for x in prior}
        require(len(index)==len(prior),'R84_R81_DUPLICATE')
        for k,s in e['pt_matched_scopes'].items():
            if s['identity']!=ident:continue
            old=doc['r66_recovered']['scopes'][k];lo,hi=s['band']
            rows=[x for x in r['rows'] if x['side']==s['side'] and lo<=x['saved_line']<=hi]
            ref=sorted([[int(x['season']),str(x['game']),x['side'],x['saved_line'],x['saved_grade']] for x in rows])
            require(len(rows)==s['reference_rows'] and digest(ref)==s['saved_scope_sha256']==old['scope_sample_sha256'],'R84_SCOPE_SAMPLE_DRIFT')
            counters=Counter();detail=[]
            for x in rows:
                p=index.get((int(x['season']),str(x['game'])))
                nonpt=_matched_nonpt(p,x,r['atoms'])
                matched=x['saved_reference_edge']>=2-1e-9
                all_replayed=matched and all(v in ('REPLAY_TRUE_TRUSTED_CFBD_PRIOR','REPLAY_TRUE_VINTAGE_UNVERIFIED') for v in nonpt.values())
                counters['component_matches']+=int(matched)
                counters['all_atoms_replayed']+=int(all_replayed)
                counters['all_nonpt_trusted']+=int(all(v=='REPLAY_TRUE_TRUSTED_CFBD_PRIOR' for v in nonpt.values()))
                # Separate price-reference evidence, never substitute the PT opener
                # for the original reference or change saved historical grades.
                opening=(p or {}).get('opening_reference') or {}
                # An independently fixed R81 opening reference is only
                # corroboration: it must not retroactively replace the line.
                prior_edge=None
                if opening.get('field')=='spread_open' and opening.get('stage1_identity_and_final_match') is True and finite(opening.get('line')) and finite(x.get('cfbd_home_forecast_margin')):
                    from statistics import median_low
                    vals=[v for _,v in opening.get('provider_values',[]) if finite(v)]
                    if vals and len(vals)==len(opening['provider_values']) and median_low(vals)==opening['line']:
                        prior_edge=(1 if x['side']=='HOME' else -1)*(x['cfbd_home_forecast_margin']+opening['line'])
                detail.append({'season':x['season'],'game':x['game'],'pt_component_match':matched,'pt_saved_edge':x['saved_reference_edge'],'pt_archive_opening_edge':x['pt_opening_reference_edge'],'other_atoms':nonpt,'r81_same_side_occurrence':bool(p and p.get('side')==x['side']),'r81_opening_reference':opening,'independent_r81_opening_edge':prior_edge,'authority':0})
            require(counters['component_matches']==s['pt_component_matches'],'R84_PT_SCOPE_COUNT_DRIFT')
            # Source evidence expressly denies original vintage and complete
            # selection control. Even complete numeric atom replay is not
            # full historical/live rule equivalence until those are verified.
            item={'identity':ident,'side':s['side'],'line':s['line'],'scope_sample_sha256':s['saved_scope_sha256'],'scope_kind':'R66_SAVED_REFERENCE','games':len(rows),'recovered':len(rows),'component':'PT','component_matches':counters['component_matches'],'all_atoms_replayed':counters['all_atoms_replayed'],'all_nonpt_trusted':counters['all_nonpt_trusted'],'component_rule_equivalence_verified':False,'pregame_feature_lineage_verified':False,'selection_control_verified':False,'numerical_reference_pass':old['assumed_minus110_pass'],'authority':0,'new_recommendation_eligible':False}
            item['blockers']=blockers(item);scopes[k]=item;proof_rows[k]=detail
    talent=e['talent'];ident=talent['identity'];s=talent['r82_corrected_scope'];k=s['scope_key'];old=doc['r82_spread_research']['scopes'][k];rows=s['exact_rows']
    ref=sorted([[int(x['season']),str(x['game']),x['side'],x['line'],x['grade']] for x in rows])
    require(len(rows)==old['games']==44 and digest(ref)==old['sample_sha256']==s['scope']['sample_sha256'],'R84_TALENT_R82_SCOPE_DRIFT')
    detail=[]
    for row in rows:
        ev=_side_evidence(row,old['side']);status=_input_status(ev,'CFBD_TALENT_POINTS_ADV_100PLUS')
        detail.append({'season':row['season'],'game':row['game'],'talent_input_status':status,'authority':0})
    n=sum(x['talent_input_status'].startswith('REPLAY_TRUE') for x in detail)
    item={'identity':ident,'side':old['side'],'line':old['line'],'scope_sample_sha256':old['sample_sha256'],'scope_kind':'R82_CORRECTED_SCOPE','games':44,'recovered':44,'component':'CFBD_TALENT','component_matches':n,'all_atoms_replayed':n,'all_nonpt_trusted':0,'component_rule_equivalence_verified':False,'pregame_feature_lineage_verified':False,'selection_control_verified':False,'numerical_reference_pass':bool(old['original_screen_pass'] and old['target_screen_pass']),'authority':0,'new_recommendation_eligible':False}
    item['blockers']=blockers(item);scopes[k]=item;proof_rows[k]=detail
    records[ident]={'reference_sample_sha256':talent['reference_sample_sha256'],'atoms':['CFBD_TALENT_POINTS_ADV_100PLUS'],'source_counts':talent['counts'],'selection':{'matched_scope_control_verified':False},'authority':0}
    require(len(records)==12 and len(scopes)==14,'R84_SCOPE_INVENTORY')
    return {'schema':SCHEMA,'parent_database_sha256':PARENT,'r83_evidence_sha256':R83_EVIDENCE,'authority':0,'records':records,'scopes':scopes,'proof_rows':proof_rows,'new_approved_records':0}
def validate(doc):
    e=doc.get('r83_source_recovery')
    if e is not None:
        require(digest(e)==doc.get('r83_source_recovery_sha256'),'R84_R83_EVIDENCE_HASH_DRIFT')
    p=doc.get('r84_matched_evidence')
    if p is None:return
    require(doc['r83_source_recovery_sha256']==R83_EVIDENCE and p['schema']==SCHEMA and p['parent_database_sha256']==PARENT and p['r83_evidence_sha256']==R83_EVIDENCE and digest(p)==doc.get('r84_matched_evidence_sha256') and p['authority']==p['new_approved_records']==0,'R84_EVIDENCE_HASH_DRIFT')
    require(len(p['records'])==12 and len(p['scopes'])==14 and set(p['scopes'])==set(p['proof_rows']),'R84_SCOPE_INVENTORY')
    for ident,r in p['records'].items():
        require(ident in doc['runtime_identities'] and doc['r66_recovered']['records'][ident]['reference_sample_sha256']==r['reference_sample_sha256'] and r['authority']==0,'R84_RECORD_IDENTITY_DRIFT')
    for k,s in p['scopes'].items():
        require(k==key(s['identity'],s['side'],s['line']) and s['identity'] in p['records'] and s['authority']==0 and s['new_recommendation_eligible'] is False,'R84_SCOPE_IDENTITY_DRIFT')
        require(all(s[f] is False for f in ('component_rule_equivalence_verified','pregame_feature_lineage_verified','selection_control_verified')) and s['blockers']==blockers(s),'R84_UNATTESTED_PROMOTION')
        old=doc['r82_spread_research']['scopes'][k] if s['scope_kind']=='R82_CORRECTED_SCOPE' else doc['r66_recovered']['scopes'][k]
        require(s['scope_sample_sha256']==(old.get('scope_sample_sha256') or old.get('sample_sha256')) and s['games']==(old.get('history_games') or old.get('games'))==len(p['proof_rows'][k]) and 0<=s['all_atoms_replayed']<=s['component_matches']<=s['recovered']==s['games'],'R84_SCOPE_SAMPLE_DRIFT')
def compare(result,ids,k,pair,reg,at,captures):
    """Exact live lookup; retain all prior decisions, numeric checks, and vetoes."""
    if not enabled() or reg.get('r84_load_status')!='LOADED' or len(ids)!=1:return result
    g,m,side,book,line,odds,qt=k[0]
    if m!='spreads' or line is None:return result
    s=reg.get('r84_scopes',{}).get(key(ids[0],side,line))
    if not s or s['identity']!=ids[0] or s['side']!=side or s['line']!=line:return result
    if not all(captures) or len(captures)!=1:return result
    if result.get('research_disposition') in ('LIVE_PRICE_HOLD','LIVE_INPUT_HOLD','LOOKUP_UNAVAILABLE','RECOGNIZED_PRICE_SCOPE_UNAVAILABLE','NO_MATCH','FORECAST_ONLY'):return result
    # The consumer may only bind the same reference sample that R66/R82
    # supplied. R82 scope, not the older R66 scope, governs talent.
    shown=result.get('r66_scope') or {}
    if shown.get('games')!=s['games']:return result
    if (shown.get('status')=='R82_CORRECTED_SCOPE')!=(s['scope_kind']=='R82_CORRECTED_SCOPE'):return result
    out=dict(result,r84_evidence={k:v for k,v in s.items() if k not in ('identity','side','line')})
    if result.get('decision')!='PASS':return out
    # Preserve the existing decision and generic holds; append precise recovered
    # evidence blockers, never erase an independent original conflict/price hold.
    out['holds']=list(dict.fromkeys((result.get('holds') or [])+s['blockers']))
    return out
def bind(opinions,captures):
    # Bind only exact current capture, identity, book, line and quote.
    from ncaaf_v55_r76 import capture_key
    for g,ops in opinions.items():
        for o in ops:
            k=(str(g),o.get('brain'),o.get('system'),o.get('definition_sha256'),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('quote_utc'),o.get('signal_capture_ref'))
            row=captures.get(k)
            if row and row.get('r84_evidence'):o['r84_evidence']=row['r84_evidence']
            if row and row.get('r85_evidence'):o['r85_evidence']=row['r85_evidence']
