"""R82 corrected spread reference lane. Offline reconstruction, live comparison only.
Research labels (authority=0); no additional independent vote or actual historical price claim.
"""
import os, math
from collections import Counter
TARGETS={
'UNIFIED-24131E613601852CE83744D9':'TEAM_WINPCT_GE_600',
'UNIFIED-2C919ED7129207279C4896E3':'CFBD_ELO_ADV_75',
'UNIFIED-087106BEFB18056607CD7306':'CFBD_EARLY_DOWN_PPA_DISADV_08',
'UNIFIED-76C649D7E0ACF571D47367B8':'TOTAL_45_52',
'UNIFIED-06B24A88787E8F19A9C89616':'CFBD_RECENT3_NET_PPA_UP_08',
'UNIFIED-AAE61210FC797FA90D4CB0BB':'CFBD_PASSING_DOWN_SUCCESS_EDGE_05',
'UNIFIED-F0114816BE046BDC72C7529C':'CFBD_TALENT_POINTS_ADV_100PLUS'}
SCHEMA='R82_FIXED_SPREAD_QUOTED_REFERENCE_V1'
def enabled():return os.getenv('NCAAF_V55_R82_ENABLED')=='1'
def trusted_source(s):
    if s.startswith('PAIR_DIFFERENCE:'):return all(trusted_source(x) for x in s.split(':',1)[1].split('|'))
    if s.startswith('OPPONENT:'):return trusted_source(s.split(':',1)[1])
    return s in ('CFBD_FULL_AVAILABLE_ARCHIVE_PRIOR','CFBD_CORRECTED_PRIOR_RECEIPT',
                 'R26_ORIGINAL_PRIOR_ENGINE_EXACT_ADVANCED_TRUE_AND_RAW_BUILD','R26E_PINNED_CORRECTED_PRIOR_RECEIPT',
                 'CFBD_STORED_HISTORICAL_FEATURE_NO_ORIGINAL_VINTAGE:R26_RAW_CFBD_PREGAME_ELO',
                 'PINNED_PROVIDER_MEDIAN_LOW')
def trusted(r,atom):
    ref=r['grading_reference']
    if ref['field']!='spread_quoted' or ref.get('stage1_identity_and_final_match') is not True:return False
    e=r['evidence'][0]['inputs'].get(atom,{})
    return bool(atom!='CFBD_TALENT_POINTS_ADV_100PLUS' and e.get('values') and set(e['values'])==set(e['sources']) and all(trusted_source(s) for s in e['sources'].values()))
def build_evidence(base,parent,result,summary,universe,b,db):
    from ncaaf_v55_r66 import key
    scopes={};holds={};records={}
    for sid,rows in result.items():
        ids=[i for i in base['runtime_identities'] if i.startswith('SYSTEM_MINER|'+sid+'|spreads|')]
        if len(ids)!=1:raise ValueError('R82_IDENTITY_DRIFT')
        ident=ids[0];atom=TARGETS[sid]
        good={ (r['season'],r['game']):r for r in rows if trusted(r,atom)}
        allrows={(r['season'],r['game']):r for r in rows}
        if len(allrows)!=len(rows):raise ValueError('R82_DUPLICATE_GAME')
        holds[sid]=len(rows)-len(good)
        counts=Counter(r['grade'] for r in rows)
        records[ident]={'atom':atom,'wins':counts['WIN'],'losses':counts['LOSS'],'pushes':counts['PUSH'],'games':len(rows),
                        'reconstructed_pregame_rows':len(good),'grade_reference':'spread_quoted','actual_price_roi':None,'assumed_minus110_roi':(counts['WIN']*100/110-counts['LOSS'])/len(rows) if rows else None}
        for side in ('HOME','AWAY'):
            bands={}
            for k,r in allrows.items():
                if r['side']!=side:continue
                band=b._r48_band('spreads',r['line'])
                if band:bands.setdefault(tuple(band),{})[k]=r
            for band,ss in bands.items():
                original={k:(side,r['line'],r['grade']) for k,r in ss.items()}
                if any(b._r48_grade('spreads',side,x[1],*universe[k]['scores'])!=x[2] for k,x in original.items()):raise ValueError('R82_GRADE_DRIFT')
                _,a=b._v55_r4_history_screen(original);am=b._v55_r4_current_ev(original,-110)
                sample=b.sha(b._v55_r4_occurrence_rows(original))
                lineage=all(k in good for k in ss)
                for half in range(round(band[0]*2),round(band[1]*2)+1):
                    line=half/2
                    if abs(line)>100:continue
                    target={k:(side,line,b._r48_grade('spreads',side,line,*universe[k]['scores'])) for k in ss}
                    _,c=b._v55_r4_history_screen(target);cm=b._v55_r4_current_ev(target,-110)
                    def passing(sc,m):return bool(sc.get('pass') and m and m['repriced_roi']>=max(.02,b.V55_R4_MIN_EV) and m['repriced_lower_roi']>0)
                    scopes[key(ident,'spreads',side,line)]={'identity':ident,'side':side,'line':line,'band':list(band),'games':len(ss),
                      'sample_sha256':sample,'original_metrics':am,'target_metrics':cm,'original_posterior':a.get('posterior_prob'),
                      'target_posterior':c.get('posterior_prob'),'target_wlp':dict(Counter(v[2] for v in target.values())),'original_screen_pass':bool(a.get('pass')),
                      'target_screen_pass':bool(c.get('pass')),'lineage_pass':lineage,
                      'assumed_minus110_pass':bool(lineage and passing(a,am) and passing(c,cm)),'authority':0}
    return {'schema':SCHEMA,'parent_database_sha256':parent,'authority':0,'records':records,'scopes':scopes,
            'lineage_holds':holds,'occurrences':result,'summary':summary,
            'reference_timestamps_verified':False,'selection_control_verified':False}
def validate(doc,db):
    from ncaaf_v55_r66 import key,_metrics,_pin
    p=doc.get('r82_spread_research')
    if not p:return
    if p['schema']!=SCHEMA or p['authority']!=0 or not _pin(p['parent_database_sha256']) or db.digest(db.canonical(p))!=doc.get('r82_spread_research_sha256'):raise ValueError('R82_EVIDENCE_HASH_DRIFT')
    if 'r81_integrity' not in doc or db.digest(db.canonical(doc['r81_integrity']))!=doc['r81_integrity_sha256']:raise ValueError('R82_R81_EVIDENCE_MISSING_OR_CHANGED')
    if {i.split('|')[1] for i in p['records']}!=set(TARGETS):raise ValueError('R82_RECORD_INVENTORY')
    for i,r in p['records'].items():
        if i not in doc['runtime_identities'] or i.split('|')[0]!='SYSTEM_MINER' or i.split('|')[2]!='spreads' or r['atom']!=TARGETS[i.split('|')[1]] or r['actual_price_roi'] is not None:raise ValueError('R82_IDENTITY_DRIFT')
    for k,s in p['scopes'].items():
        if s['identity'] not in p['records'] or s['side'] not in ('HOME','AWAY') or not math.isfinite(s['line']) or k!=key(s['identity'],'spreads',s['side'],s['line']) or s['authority']!=0 or not _pin(s['sample_sha256']) or not 0<s['games']<=p['records'][s['identity']]['games']:raise ValueError('R82_SCOPE_DRIFT')
        for m in ('original_metrics','target_metrics'):_metrics(s[m],s['games'])
        if s['assumed_minus110_pass'] and not (s['lineage_pass'] and s['original_screen_pass'] and s['target_screen_pass']):raise ValueError('R82_SCREEN_DRIFT')
def compare(base,out,ids,k,pair,reg,at,captures):
    import ncaaf_v55_backend as b
    from ncaaf_v55_r66 import key,unified_enabled
    if not enabled() or not unified_enabled() or len(ids)!=1:return out
    g,m,side,book,line,odds,qt=k[0];kick=k[1]
    if m!='spreads' or line is None:return out
    ident=ids[0];scope=key(ident,m,side,line)
    r=reg.get('r82_records',{}).get(ident);s=reg.get('r82_scopes',{}).get(scope)
    if not r:
        # Retain R81's recovered PT-dependent results for display, but do not
        # pretend those forecast inputs have an original pregame timestamp.
        h=reg.get('r81_spread_summary',{}).get(ident.split('|')[1],{})
        w=h.get('wlp') or {};n=sum(w.values())
        if n and ident in reg.get('r63_runtime_identities',{}) and out.get('decision')=='PASS':
            return dict(out,r66_history={'basis':'R81_RECOVERED_OPENING_REFERENCE_ONLY','reference_rows':n,
                        'regraded_rows':n,'wins':w.get('WIN',0),'losses':w.get('LOSS',0),'pushes':w.get('PUSH',0),
                        'actual_price_roi':None,'assumed_minus110_roi':h.get('assumed_minus110_roi')})
        return out
    if not s:return out
    # Preserve completed and negative saved decisions, and current-input/price holds.
    assessment=reg.get('r63_saved_assessments',{}).get(scope) or {}
    if scope in reg.get('r58_joint_records',{}) or assessment.get('direct_history') or assessment.get('action')=='STAY_AWAY' or base.get('decision')!='PASS' or base.get('research_disposition') in ('LIVE_PRICE_HOLD','LIVE_INPUT_HOLD','LOOKUP_UNAVAILABLE','RECOGNIZED_PRICE_SCOPE_UNAVAILABLE'):return out
    if any('CONFLICT' in str(h) or 'DEFECT' in str(h) for h in reg.get('r65_source_facts',{}).get('items',{}).get(ident,{}).get('holds',[])):return out
    a=s['original_metrics'];c=s['target_metrics'];n=s['games']
    history={'basis':'R82_QUOTED_REFERENCE_RECONSTRUCTED','reference_rows':r['games'],'regraded_rows':r['games'],'wins':r['wins'],'losses':r['losses'],'pushes':r['pushes'],'actual_price_roi':None,'assumed_minus110_roi':r.get('assumed_minus110_roi')}
    h={'status':'R82_CORRECTED_SCOPE','games':n,'wins':s['target_wlp'].get('WIN',0),'losses':s['target_wlp'].get('LOSS',0),'pushes':s['target_wlp'].get('PUSH',0),'posterior':s['target_posterior'],'authority':0,'research_disposition':'REFERENCE_ONLY'}
    out=dict(base,r66_history=history,r66_scope=h)
    old=b.clock(pair.get('oldest_pair_quote_observed_at_utc'))
    holds=[]
    if not s['lineage_pass']:holds.append('R82_INPUT_VINTAGE_UNRESOLVED')
    if not (s['original_screen_pass'] and s['target_screen_pass'] and min(s['original_posterior'] or 0,s['target_posterior'] or 0)>=.8 and n>=b.V55_HISTORY_MIN_DECISIONS):holds.append('SAVED_PERFORMANCE_NOT_PASSED')
    if len(captures)!=1 or not captures[0] or not old or not old<=qt<=at<kick or at-old>b.timedelta(minutes=b._v55_direct_quote_minutes()) or b.profit(odds) is None:holds.append('LIVE_INPUT_OR_PRICE_HOLD')
    av=b._r58_current_return(a,odds) if a and b.profit(odds) is not None else None
    cv=b._r58_current_return(c,odds) if c and b.profit(odds) is not None else None
    h['numerical_price_pass']=bool(av and cv and min(av[0],cv[0])>=max(.02,b.V55_R4_MIN_EV) and min(av[1],cv[1])>0)
    if cv:h.update(research_ev=cv[0],research_lower_ev=cv[1])
    if not h['numerical_price_pass']:holds.append('CURRENT_PRICE_EV_NOT_PASSED')
    if holds:return dict(out,holds=holds,research_disposition='R82_CORRECTED_SCOPE_PASS')
    ev,lower=cv;pin=s['sample_sha256']
    return dict(out,decision='TEST BET',numeric_pass=True,holds=[],research_disposition='R82_SAVED_SCOPE_MATCH',
      selection={'method':'R82_FIXED_RULE_QUOTED_REFERENCE','selection_verified':False,'rule_equivalence':True,'pregame_feature_lineage':True,
                 'reference_timestamp_verified':False,'scope_key':scope,'scope_sha256':b.sha(s),'database_sha256':reg.get('r63_database_sha256'),'authority':0},
      history_games=n,verified=n,posterior=s['target_posterior'],ev=ev,lower_ev=lower,win=c['win_probability'],wins=c['wins'],losses=c['losses'],pushes=c['pushes'],sample_sha256=pin,
      band=dict(games=n,verified=n,sample_sha256=pin,range_pass=True,replay_ev=ev,price_holds=[],authority=0),authority=0)
