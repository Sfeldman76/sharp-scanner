"""R64 research publication and original-definition native Miner bridge.
Research facts are persisted once. A native aggregate is not price-scope proof.
"""
import copy, json, math, hashlib, inspect, ast
from collections import Counter
import ncaaf_v55_research_database as db

PRODUCER='NCAAF_V55_R64_NATIVE_MINER_RESEARCH_CAPTURE'
FLAG='NCAAF_V55_R64_ENABLED'
NATIVE_POLICY='NATIVE_V2_SAVED_CONFIRMATION'
def enabled():
    import os
    return os.getenv(FLAG)=='1' and os.getenv('NCAAF_V55_R63_CANONICAL')=='1' and os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF').upper()=='OFF'

def _counts(n,rate):
    if not isinstance(n,int) or n<=0 or not isinstance(rate,(int,float)) or not 0<=rate<=1:
        raise ValueError('R64_INVALID_COUNT')
    w=round(n*rate)
    if abs(w/n-rate)>1e-7:raise ValueError('R64_RATE_COUNT_DRIFT')
    return w,n-w

def _posterior(w,l):
    # Exact Beta(1,1); performed in research writer only.
    return sum(math.comb(w+l+1,k) for k in range(w+1))/(1 << (w+l+1))

def native_records(report,input_pin):
    """Join native inventory to original mechanism AND representative system.
    Do not invent a unified rule hash or transfer outcomes by name alone."""
    result={}; index={r['mechanism_id']:r for r in report['system_library_inventory']['records']}
    for market,m in report['system_miner_v3'].items():
        systems={x['system_id']:x for x in m['systems']}
        for mech in m['mechanism_families']:
            sid=mech['mechanism_id']; inv=index[sid]; rep=systems[mech['representative_system_id']]
            atoms=sorted(mech['representative_conditions']); native_def=mech['definition_sha256']
            if (inv['market']!=market or mech['market']!=market or sorted(inv['conditions'])!=atoms or sorted(rep['conditions'])!=atoms
                or inv['direction']!=mech['direction'] or rep['direction']!=mech['direction']
                or mech.get('id_integrity_state')!='UNIQUE_VERIFIED' or mech.get('legacy_id_collision')
                or len(native_def)!=64):raise ValueError('R64_NATIVE_DEFINITION_DRIFT:'+sid)
            if sid in result:raise ValueError('R64_DUPLICATE_NATIVE_ID')
            ready=inv.get('live_authority_eligible') is True
            if ready!=(mech.get('live_authority_eligible') is True):raise ValueError('R64_NATIVE_ELIGIBILITY_DRIFT')
            confirm=None;full=None
            if ready:
                w,l=_counts(mech['confirmation_n'],mech['confirmation_rate'])
                if rep['confirmation_n']!=w+l or abs(rep['confirmation_rate']-w/(w+l))>1e-7:
                    raise ValueError('R64_NATIVE_CONFIRMATION_DRIFT')
                byyear=mech['attribution']['season_breakdown']; seasons={}
                for row in byyear:
                    year=int(row['season'])
                    if year in seasons or not 2013<=year<=2025:raise ValueError('R64_NATIVE_SEASON_DRIFT')
                    seasons[year]=_counts(row['n'],row['rate'])
                if tuple(map(sum,zip(seasons[2024],seasons[2025])))!=(w,l):raise ValueError('R64_NATIVE_CONFIRMATION_YEAR_DRIFT')
                fw,fl=map(sum,zip(*seasons.values()))
                audit=rep['split_audit'];lane={'LEGACY':'legacy','EXTERNAL_PREDICTOR_BEHAVIOR':'external_predictor_behavior','CFBD_CONTEXT_HYPOTHESIS':'cfbd_context_hypothesis','RIVALRY_CONTEXT_HYPOTHESIS':'rivalry_context_hypothesis','EXPERT_OBSERVATION_HYPOTHESIS':'expert_observation_hypothesis'}.get(rep['miner_lane'])
                if lane is None:raise ValueError('R64_UNKNOWN_RESEARCH_LANE')
                q,alpha=rep['fdr_qvalue'],m['lanes'][lane]['fdr_q_cut']
                original=(rep['discovery_pass'] is True and rep['confirmation_pass'] is True and audit['disjoint'] is True and audit['row_overlap_n']==0 and q<=alpha and mech['confirmation_pass'] is True and report['miner_live_authority_policy']['uses_2026_selection'] is False)
                confirm=dict(wins=w,losses=l,decisions=w+l,rate=w/(w+l),roi_at_assumed_minus110=(w*100/110-l)/(w+l),original_selection_pass=original,fdr_qvalue=q,original_fdr_limit=alpha,confirmation_seasons=[2024,2025])
                full=dict(wins=fw,losses=fl,decisions=fw+fl,seasons=sorted(seasons),posterior_prob=_posterior(fw,fl),by_season={str(y):{'wins':v[0],'losses':v[1]} for y,v in seasons.items()},roi_at_assumed_minus110=(fw*100/110-fl)/(fw+fl))
            result[sid]=dict(brain='SYSTEM_MINER',system=sid,market=market,definition_sha256=native_def,atoms=atoms,direction=mech['direction'],representative_system_id=rep['system_id'],native_live_eligible=ready,
                source_sha256=input_pin,confirmation=confirm,full_history=full,
                research_disposition='ORIGINAL_RESEARCH_PLAY' if ready and confirm['original_selection_pass'] and full['posterior_prob']>=.8 and len(full['seasons'])>=3 else 'NOT_APPROVED_IN_ORIGINAL_NATIVE_RESEARCH',
                executable_disposition='PASS',price_scope_hold='NATIVE_ORIGINAL_REFERENCE_LINE_AND_EXECUTABLE_SCOPE_NOT_SAVED',
                evidence_family_key=mech['evidence_family_key'],authority=0)
    if set(result)!=set(index):raise ValueError('R64_NATIVE_INVENTORY_DRIFT')
    return result

def attach_qualification(doc,report,input_pin):
    """Actual Heavy Research final report publication, even if zero passed.
    Attach only exact hashes to the runtime index; keep other rows for research."""
    if report.get('uses_2026_outcomes') is not False or report.get('bet_authority')!=0 or report.get('schema')!='NCAAF_V55_FULL_HISTORY_QUALIFICATION_AUDIT_V3':
        raise ValueError('R64_INVALID_HEAVY_RESEARCH_REPORT')
    out=copy.deepcopy(doc);ids=out['runtime_identities'];passed={}
    for r in report['systems']:
        key='|'.join((r['family'],r['system_id'],r['market'],str(r.get('frozen_definition_sha256') or '')))
        if key not in ids:continue
        if r.get('holds') or r.get('oos_pass') is not True or r.get('historical_reference_not_executable_roi') is not True:
            raise ValueError('R64_INVALID_FINAL_RESEARCH_ROW')
        if key in passed:raise ValueError('R64_DUPLICATE_FINAL_RESEARCH_ROW')
        passed[key]=dict(record=r,source_sha256=input_pin,research_disposition='ORIGINAL_RESEARCH_PLAY',executable_disposition='PASS',price_scope_hold='HISTORICAL_REFERENCE_NOT_EXECUTABLE_PRICE_SCOPE',authority=0)
    out['sources']['qualification_report']={'input_sha256':input_pin,'content_sha256':db.digest(db.canonical(report)),'document':report}
    out['candidate_name_index']={}
    for i,r in enumerate(report['candidate_diagnostics']):
        key='|'.join((r['family'],r['system_id'],r['market']))
        out['candidate_name_index'].setdefault(key,[]).append(i)
    out['r64_final_research_results']=passed
    out['summary'].update(current_qualification_passed_rows=len(report['systems']),research_candidate_rows=len(report['candidate_diagnostics']),r64_exact_final_research_results=len(passed))
    return out

def migrate(doc):
    out=copy.deepcopy(doc);src=out['sources']['miner_report']; native=native_records(src['document'],src['input_sha256'])
    for sid,r in native.items():
        ident='|'.join((r['brain'],sid,r['market'],r['definition_sha256']))
        out['runtime_identities'][ident]=dict(brain=r['brain'],system=sid,market=r['market'],definition_sha256=r['definition_sha256'],origins=['NATIVE_V2_ORIGINAL_REPORT'])
        out['v2_miner_index'][sid]['original_definition_sha256']=r['definition_sha256']
    out['r64_native_records']=native
    out['summary'].update(runtime_exact_identities=len(out['runtime_identities']),runtime_brains=dict(Counter(r['brain'] for r in out['runtime_identities'].values())),r64_native_original_selection_play=sum(r['research_disposition']=='ORIGINAL_RESEARCH_PLAY' for r in native.values()),r64_native_executable_price_decisions=0)
    qual=out['sources']['qualification_report']
    return db.validate(attach_qualification(out,qual['document'],qual['input_sha256']))

def attach_price_decisions(doc,new,input_pin):
    """Persist a complete output from the existing research compiler. Exact
    sample/definition matches only. No decision is synthesized by this writer."""
    import ncaaf_v55_backend as b
    out=copy.deepcopy(doc);runtime=out['runtime_registry'];ids=out['runtime_identities']
    if (new.get('schema')!='R58B_FROZEN_JOINT_REGISTRY_V1' or new.get('bet_authority')!=0
        or new.get('history_sha256')!=runtime['history_sha256'] or new.get('base_registry_sha256')!=out['sources']['persistent_registry']['input_sha256']
        or new.get('score_sha256')!=b._R48_DIGEST):raise ValueError('R64_PRICE_SCOPE_DRIFT')
    # R65 uses the complete assessment itself when an approval lookup has
    # not been separately materialized. Validate both representations on
    # publication, including cases where the standalone lookup is absent.
    verified=dict(new['qualified'])
    from ncaaf_v55_r65 import direct_record
    rr={'r63_saved_assessments':new.get('research_assessments',{})}
    for key,row in rr['r63_saved_assessments'].items():
        if 'direct_history' not in row:continue
        try:d=direct_record(rr,tuple(row['components']),key,row['market'],row['side'],row['line'])
        except (KeyError,ValueError,TypeError):d=None
        if not d or (key in verified and verified[key]!=d):raise ValueError('R65_DIRECT_RESEARCH_DIVERGENCE:'+key)
        verified[key]=d
    for key,r in verified.items():
        members=r['components'];samples=r['component_samples']
        if (key!=b._r58_joint_key(members,r['market'],r['side'],r['line']) or len(members)!=len(samples) or any(i not in ids for i in members)
            or r.get('status')!='VALIDATED' or r.get('holds') or r.get('selection_control_verified') is not True or r.get('action') not in ('PLAY','STAY_AWAY')
            or r.get('history_sha256')!=runtime['history_sha256'] or r.get('bet_authority')!=0 or not r.get('source_ref')
            or not r.get('original_screen',{}).get('pass') or not r.get('target_screen',{}).get('pass') or r.get('verified')!=r.get('history_games')):
            raise ValueError('R64_PRICE_DECISION_INVALID:'+key)
        for i,p in zip(members,samples):
            row=runtime['systems'].get('|'.join(i.split('|')[:3]),{})
            if row.get('definition_sha256')!=i.split('|')[-1] or row.get('historical_sample_sha256')!=p:raise ValueError('R64_PRICE_SAMPLE_DRIFT')
    if not set(out['saved_decisions']['qualified']).issubset(set(new['qualified']) | set(new.get('research_assessments',{}))):raise ValueError('R64_PRIOR_DECISION_COVERAGE_LOST')
    out['saved_decisions']=new;pin=db.digest(db.canonical(new));out['decisions_sha256']=pin
    out['sources']['saved_decisions']={'input_sha256':input_pin,'content_sha256':pin}
    out['summary']['r65_complete_assessment_records']=sum('direct_history' in x for x in new.get('research_assessments',{}).values())
    out['summary'].update(saved_positive=sum(r['action']=='PLAY' for r in new['qualified'].values()),saved_negative=sum(r['action']=='STAY_AWAY' for r in new['qualified'].values()),research_assessments=len(new.get('research_assessments',{})))
    return db.validate(out)

def update_current(client,bucket,update):
    """Update existing single generation; cannot replace a concurrent update."""
    blob=client.bucket(bucket).blob(db.CURRENT);blob.reload();generation=int(blob.generation)
    pointer=json.loads(blob.download_as_bytes(if_generation_match=generation))
    pin=pointer['sha256'];path=db.PREFIX+'/generations/'+pin+'.json.gz'
    if pointer.get('schema')!=db.SCHEMA or pointer.get('object')!=path:raise ValueError('R64_POINTER_DRIFT')
    doc=db.load_bytes(client.bucket(bucket).blob(path).download_as_bytes(),pin)
    if 'r64_native_records' not in doc:doc=migrate(doc)
    out=update(doc);raw=db.encode(out)
    return db.publish(raw,db.digest(raw),client=client,bucket=bucket,expected_generation=generation)

# Explicit fields actually used by the pinned current atom evaluator. No
# missing values are interpreted as false. Grouped aliases are ordered as in
# the provider, not invented from a similar field name.
FIELDS={
 'CFBD_HIGH_USAGE_LOSSES_2PLUS':(('CFBD_Prior_HighUsage_Lost_Count',),),
 'CFBD_NET_SUCCESS_ADV_05':(('CFBD_Games_Prior',),('CFBD_Matchup_Net_Success_Adv',)),
 'CFBD_QB_PPA_STRONG_015':(('CFBD_Games_Prior',),('CFBD_QB_Game_PPA_SeasonPrior',)),
 'CURRENT_FAVORITE':(('Consensus_Open_Spread','Opening_Spread'),),
 'HOME':(('Is_Home',),),
 'META_PT_PIGSKIN_INDEX_TEAM_2PLUS':(('_V212_PT_PIGSKIN_INDEX_EDGE_POINTS',),),
 'CFBD_PORTAL_NET_OUT_3PLUS':(('CFBD_Portal_Net_Count',),),
 'CFBD_QB_RETURNING':(('CFBD_QB_Returning_Flag',),),
 'ATS_SEQ1_L':(('Pregame_Prev_ATS_Margin','Prev_ATS_Margin','Prev_ATS_Cover_Margin','Context_Prev_ATS_Margin'),),
 'CFBD_SACK_RATE_ADV_03':(('CFBD_Games_Prior',),('CFBD_Season_CFBD_Game_Off_Sack_Rate_Prior',),('CFBD_Opp_Season_CFBD_Game_Off_Sack_Rate_Prior',)),
 'OPP_HAS_SU_WIN':(('Opp_WinPct_Prior','Core_Opp_WinPct_Prior','Opp_WinPct_Prior_System','HC_Opp_WinPct_Prior'),),
 'CFBD_PORTAL_OUT_QB':(('CFBD_Portal_Out_QB_Count',),),
 'OFF_SU_LOSS':(('Pregame_Prev_SU_Margin','Prev_SU_Margin','Context_Prev_SU_Margin'),),
 'STAT_EDGE_2_MINUS':(('_V1355_STAT_EDGE_POINTS',),),
 'PTIDX_LINEMIDWEEK_OPP_2PLUS':(('_V218_PTIDX_LINEMIDWEEK_EDGE_POINTS',),),
 'CFBD_CONFERENCE_GAME_4PLUS':(('CFBD_Same_Conference',),('CFBD_Conference_Games_Prior',)),
 'PTIDX_LINEDONCHESS_OPP_2PLUS':(('_V218_PTIDX_LINEDONCHESS_EDGE_POINTS',),),
 'PT_EXMETA_CONSENSUS_OPP_75':(('_V2182_PT_EXMETA_AVAILABLE_COUNT',),('_V2182_PT_EXMETA_OPP_AGREE_FRAC',)),
 'PT_ALL_CONSENSUS_OPP_65':(('_V218_PTIDX_AVAILABLE_COUNT',),('_V218_PTIDX_OPP_AGREE_FRAC',)),
 'CFBD_HAVOC_MATCHUP_STRESS':(('CFBD_Games_Prior',),('CFBD_Season_CFBD_Game_Def_Havoc_Prior',),('CFBD_Opp_Season_CFBD_Game_Off_Havoc_Allowed_Prior',)),
 'ATS_LOSS_STREAK_2':(('ATS_Loss_Streak_Prior',),),
 'EITHER_OFF_ALLOWED_35_PLUS':(('Prev_Opponent_Score','Pregame_Prev_Opponent_Score','Context_Prev_Opponent_Score','Prev_Points_Against'),('Opp_Prev_Opponent_Score','Opp_Pregame_Prev_Opponent_Score','Context_Opp_Prev_Opponent_Score','Opp_Prev_Points_Against')),
 'TEAM_H2H_ROLE_FLIP':(('Prior_H2H_Home_Road_Flip',),),
 'EXPERT_PATHI_FB_CROSSED_KEY_AWAY_FROM_TEAM':(('Pathi_FB_Crossed_Key_Away_From_Team',),),
}
TEXT_FIELDS={'SAME_CONFERENCE':(('Conference','Team_Conference','Conference_Norm','Context_Conference'),('Opponent_Conference','Opp_Conference','Opponent_Conference_Norm','Context_Opp_Conference'))}

# R66 extends input contracts from the actual pinned _extended_atoms
# expressions, without altering any original R64 contract or predicate.
R66_FIELDS={
 'CFBD_RETURNING_PASS_PPA_LOW_45':(('CFBD_Returning_Pct_Pass_PPA',),),
 'CFBD_RETURNING_PASS_PPA_HIGH_70':(('CFBD_Returning_Pct_Pass_PPA',),),
 'CFBD_RETURNING_RUSH_PPA_HIGH_70':(('CFBD_Returning_Pct_Rush_PPA',),),
 'CFBD_TOP_PPA_PLAYER_LOST':(('CFBD_Prior_TopPPA_Returned',),),
 'CFBD_TOP_USAGE_PLAYER_LOST':(('CFBD_Prior_TopUsage_Returned',),),
 'CFBD_PRIOR_PPA_RETURN_70PLUS':(('CFBD_Prior_PPA_Return_Pct',),),
 'CFBD_PRIOR_USAGE_RETURN_70PLUS':(('CFBD_Prior_Usage_Return_Pct',),),
 'CFBD_PORTAL_IN_8PLUS':(('CFBD_Portal_In_Count',),),
 'CFBD_PORTAL_OUT_8PLUS':(('CFBD_Portal_Out_Count',),),
 'CFBD_PORTAL_IN_QB':(('CFBD_Portal_In_QB_Count',),),
 'CFBD_PORTAL_IN_QB_PRIOR_PPA_POS':(('CFBD_Portal_In_QB_Prior_TotalPPA',),),
 'CFBD_PORTAL_NET_RATING_NEG':(('CFBD_Portal_Net_Rating',),),
 'CFBD_PORTAL_BLUECHIP_NET_NEG':(('CFBD_Portal_In_4StarPlus',),('CFBD_Portal_Out_4StarPlus',)),
 'CFBD_PRIORYEAR_FPI_DISADV_5PLUS':(('CFBD_Matchup_PriorYear_FPI_Adv',),),
 'CFBD_RECRUIT_POINTS_ADV_40PLUS':(('CFBD_Matchup_Recruit_Adv',),),
 'CFBD_QB_PASS_SUCCESS_ADV_05':(('CFBD_Games_Prior',),('CFBD_QB_Game_Pass_Success_SeasonPrior',),('CFBD_Opp_QB_Game_Pass_Success_SeasonPrior',)),
 'CFBD_SAME_CONFERENCE':(('CFBD_Same_Conference',),),
 'TEAM_2PLUS_ROAD_LAST3':(('Team_Road_Games_Last3',),),
 'RECENT_H2H_730D':(('Days_Since_Last_Matchup','Days_Since_Last_Matchup_System','H2H2_Days_Since'),),
 'H2H_2_PLUS_MEETINGS':(('H2H2_Prior_Meetings','H2H_Prior_Meetings_Research'),),
 'H2H_LAST_LOSS_7_PLUS':(('H2H_Last_Loss_Margin',),),
 'OPP_H2H_LAST_LOSS_7_PLUS':(('Opp_H2H_Last_Loss_Margin',),),
 'CFBD_RIVALRY_PROXY_RECURRING':(('H2H2_Prior_Meetings','H2H_Prior_Meetings_Research','H2H_Meetings_Prior','H2H_Meetings_Prior_Research'),('Days_Since_Last_Matchup','Days_Since_Last_Matchup_System','H2H2_Days_Since','Days_Since_Last_H2H','H2H_Days_Since_Last')),
 'PRIOR_DOG':(('Prev_Is_ML_Dog',),),
 'ROLE_FLIP_FAVORITE_TO_DOG':(('Prev_Is_ML_Favorite',),('Prev_Is_ML_Dog',),('Consensus_Open_Spread','Opening_Spread')),
 'OFF_ATS_MISS_14_PLUS':(('Pregame_Prev_ATS_Margin','Prev_ATS_Margin','Prev_ATS_Cover_Margin','Context_Prev_ATS_Margin'),),
 'OFF_ATS_MISS_7_PLUS':(('Pregame_Prev_ATS_Margin','Prev_ATS_Margin','Prev_ATS_Cover_Margin','Context_Prev_ATS_Margin'),),
 'OPP_OFF_SU_WIN':(('Context_Opp_Prev_SU_Margin','Opp_Pregame_Prev_SU_Margin','Opp_Prev_SU_Margin'),),
 'OPP_OFF_SU_LOSS':(('Context_Opp_Prev_SU_Margin','Opp_Pregame_Prev_SU_Margin','Opp_Prev_SU_Margin'),),
 'OPP_OFF_ATS_LOSS':(('Context_Opp_Prev_ATS_Margin','Opp_Pregame_Prev_ATS_Margin'),),
 'OPP_SOS_ADV_10P':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Team_CTX_SOS_WinPct',),('Opp_CTX_SOS_WinPct',)),
 'TEAM_SOS_WEAK_450_MINUS':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Team_CTX_SOS_WinPct',)),
 'OPP_OPPADJ_NETYPP_NEG_050':(('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Opp_CTX_OppAdj_NetYPP',)),
 'TEAM_OPPADJ_NETYPP_NEG_050':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Team_CTX_OppAdj_NetYPP',)),
 'OPP_YPP_MATCHUP_EDGE_050PLUS':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Opp_CTX_Season_Off_YPP',),('Team_CTX_Season_Def_YPP_Allowed',)),
 'OPP_SCORING_MATCHUP_EDGE_5PLUS':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Opp_CTX_Season_Off_PPG',),('Team_CTX_Season_Def_PPG',)),
 'META_PT_COMPONENTS_5_OF_5_OPP':(('_V217_PT_COMPONENT_AVAILABLE_COUNT','_V210_PT_META_SYSTEM_COUNT'),('_V212_PT_COMPONENT_OPP_AGREE_COUNT',)),
 'PT_ALL_IQR_LE4':(('_V218_PTIDX_AVAILABLE_COUNT',),('_V218_PTIDX_IQR',)),
 'PT_CLUSTER_CONSENSUS_TEAM_70':(('_V218_PTIDX_CLUSTER_COUNT',),('_V218_PTIDX_CLUSTER_TEAM_AGREE_FRAC',)),
 'PT_EXMETA_LOW_DISPERSION_LE3':(('_V2182_PT_EXMETA_AVAILABLE_COUNT',),('_V2182_PT_EXMETA_STD',)),
 'PT_TRACKER_AVG_TEAM_2PLUS':(('_V218_PT_TRACKER_AVG_EDGE_POINTS',),),
 'EITHER_OFF_SCORED_35_PLUS':(('Prev_Team_Score','Pregame_Prev_Team_Score','Context_Prev_Team_Score','Prev_Points_For'),('Opp_Prev_Team_Score','Opp_Pregame_Prev_Team_Score','Context_Opp_Prev_Team_Score','Opp_Prev_Points_For')),
 'BOTH_OFF_ALLOWED_28_PLUS':(('Prev_Opponent_Score','Pregame_Prev_Opponent_Score','Context_Prev_Opponent_Score','Prev_Points_Against'),('Opp_Prev_Opponent_Score','Opp_Pregame_Prev_Opponent_Score','Context_Opp_Prev_Opponent_Score','Opp_Prev_Points_Against')),
 'OPP_MULTI_MATCHUP_EDGE_3PLUS':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Opp_CTX_Season_Rush_YPA',),('Team_CTX_Season_Def_Rush_YPA_Allowed',),('Opp_CTX_Season_Pass_YPA',),('Team_CTX_Season_Def_Pass_YPA_Allowed',),('Opp_CTX_Season_Off_YPP',),('Team_CTX_Season_Def_YPP_Allowed',),('Opp_CTX_Season_Off_PPG',),('Team_CTX_Season_Def_PPG',)),
 'TEAM_MATCHUP_EDGE_OVER_OPP_2PLUS':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Team_CTX_Season_Rush_YPA',),('Opp_CTX_Season_Def_Rush_YPA_Allowed',),('Team_CTX_Season_Pass_YPA',),('Opp_CTX_Season_Def_Pass_YPA_Allowed',),('Team_CTX_Season_Off_YPP',),('Opp_CTX_Season_Def_YPP_Allowed',),('Team_CTX_Season_Off_PPG',),('Opp_CTX_Season_Def_PPG',),('Opp_CTX_Season_Rush_YPA',),('Team_CTX_Season_Def_Rush_YPA_Allowed',),('Opp_CTX_Season_Pass_YPA',),('Team_CTX_Season_Def_Pass_YPA_Allowed',),('Opp_CTX_Season_Off_YPP',),('Team_CTX_Season_Def_YPP_Allowed',),('Opp_CTX_Season_Off_PPG',),('Team_CTX_Season_Def_PPG',)),
}
def r66_field_groups(atom):
    # The provider constructs precisely these names from actual source
    # columns; never substitute another rating or a consensus average.
    import re
    match=re.fullmatch(r'PTIDX_(LINE[A-Z0-9_]+)_(?:TEAM|OPP)_2PLUS',atom)
    if match:return (('_V218_PTIDX_'+match.group(1)+'_EDGE_POINTS',),)
    if atom in R66_FIELDS:return R66_FIELDS[atom]
    from ncaaf_v55_research import _V55_R26_ATOM_FIELDS
    fields=_V55_R26_ATOM_FIELDS.get(atom)
    # Do not reinterpret categorical fields as numbers or vice versa.
    return tuple((f,) for f in fields) if fields else None

def r66_contract_known(atom):
    return atom in FIELDS or atom in TEXT_FIELDS or atom in ('EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS') or bool(r66_field_groups(atom))

def provider_sha(evaluator):
    source=inspect.getsource(evaluator)
    return hashlib.sha256(ast.get_source_segment(source,ast.parse(source).body[0]).encode()).hexdigest()

def _pathi_fields(evaluator):
    tree=ast.parse(inspect.getsource(evaluator))
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='pathi_cols' for t in n.targets):
            return ast.literal_eval(n.value)
    raise ValueError('R64_PATHI_PROVIDER_FIELDS_MISSING')

def _r72_pathi_fields(evaluator,memo):
    if memo is None or memo.get('provider') is not evaluator:return _pathi_fields(evaluator)
    if 'pathi_fields' not in memo:memo['pathi_fields']=_pathi_fields(evaluator)
    return memo['pathi_fields']


def _r72_provider_sha(evaluator,memo):
    if memo is None or memo.get('provider') is not evaluator:return provider_sha(evaluator)
    if 'provider_sha256' not in memo:memo['provider_sha256']=provider_sha(evaluator)
    return memo['provider_sha256']


def _present(row,aliases,text=False):
    for f in aliases:
        v=row.get(f)
        if text:
            if isinstance(v,str) and v.strip().upper() not in ('','UNKNOWN','NONE','NAN','NULL','<NA>'):return f,v
        else:
            try:
                x=float(v)
                if math.isfinite(x):return f,x
            except (TypeError,ValueError):pass
    return None

def r66_possible(row,atoms,evaluator,*,pathi_fields=None):
    # No complete true conjunction is possible if either required source
    # field group is missing. Conservative precheck, only for new candidates.
    for a in atoms:
        if a in ('EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS'):
            # Reuse the same explicit threshold and input fields as states().
            fields=pathi_fields if pathi_fields is not None else _pathi_fields(evaluator)
            vals=[float(row[f]) for f in fields if _present(row,(f,)) and float(row[f]) in (0,1)]
            threshold=1 if a=='EXPERT_PATHI_ANY' else 2
            if sum(vals)<threshold and len(vals)!=len(fields):return False
            continue
        groups=FIELDS.get(a) or TEXT_FIELDS.get(a) or r66_field_groups(a)
        if not groups or any(_present(row,g,a in TEXT_FIELDS) is None for g in groups):return False
    return True

def states(row,market,atoms,evaluator,*,memo=None,memo_stats=None):
    """Replay only actual row evidence with provider; unknown is never false."""
    import pandas as pd
    from ncaaf_v55_r66 import enabled as r66_enabled
    evidence={};reviewed=set();pathi_atoms={'EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS'}
    for a in atoms:
        if a in pathi_atoms:
            fields=_r72_pathi_fields(evaluator,memo)
            vals={f:float(row[f]) for f in fields if _present(row,(f,)) and float(row[f]) in (0,1)}
            threshold=1 if a=='EXPERT_PATHI_ANY' else 2
            if sum(vals.values())>=threshold or len(vals)==len(fields):reviewed.add(a);evidence.update(vals)
            continue
        groups=FIELDS.get(a) or TEXT_FIELDS.get(a) or (r66_field_groups(a) if r66_enabled() else None)
        if not groups:continue
        selected=[_present(row,g,a in TEXT_FIELDS) for g in groups]
        if all(selected):
            if a in ('HOME','ROAD') and selected[0][1] not in (0,1):continue
            reviewed.add(a);evidence.update(selected)
    if not evidence:return {},{}
    key=None
    if memo is not None and memo.get('provider') is evaluator:
        # The original evaluator receives this exact one-row DataFrame.
        # Include observed column order, type, and full float representation.
        # No union of columns, approximate buckets, or missing->false conversion.
        key=(market,tuple((k,'float',v.hex()) if isinstance(v,float) else (k,'str',v) for k,v in evidence.items()))
        evaluated=memo['evaluated'].get(key)
        if evaluated is not None:
            if memo_stats is not None:memo_stats['exact_hits']+=1
            return {a:evaluated[a] for a in reviewed if a in evaluated},evidence
    import time
    started=time.perf_counter()
    evaluated={a['name']:bool(a['mask'][0]) for a in evaluator(pd.DataFrame([evidence]),for_live=True,market=market,enforce_support_floor=False)}
    if memo_stats is not None:
        memo_stats['provider_calls']+=1
        memo_stats['provider_seconds']+=time.perf_counter()-started
    if key is not None and len(memo['evaluated'])<4096:memo['evaluated'][key]=evaluated
    return {a:evaluated[a] for a in reviewed if a in evaluated},evidence

def evaluate_pair(rule,home,away,evaluator,*,memo=None,memo_stats=None):
    import ncaaf_v55_research as research
    from ncaaf_v55_research import v55_r26i_vote,v55_r26i_rule_state
    h,he=states(home,rule['market'],rule['atoms'],evaluator,memo=memo,memo_stats=memo_stats);a,ae=states(away,rule['market'],rule['atoms'],evaluator,memo=memo,memo_stats=memo_stats)
    hs,as_=v55_r26i_rule_state(h,rule),v55_r26i_rule_state(a,rule)
    status,side=v55_r26i_vote(rule['market'],rule['direction'],hs,as_)
    return dict(status=status,side=side,home_state=hs,away_state=as_,home_inputs=he,away_inputs=ae,home_atoms=h,away_atoms=a)

def native_events(reg,home,away,market,sides,source_time,at,evaluator,*,pt_ref=None,coverage=None,memo=None,memo_stats=None):
    """Original selection is recorded, never converted to a priced bet here."""
    import ncaaf_v55_backend as b
    events=[];counts=Counter()
    if not source_time or source_time>at:return events,{'SOURCE_TIME_HOLD':1}
    home=dict(home);away=dict(away)
    # These fields are signed model margin minus the recorded opener only.
    # The actual PT snapshot supplies the same forecast for both teams.
    if pt_ref and b.num(home.get('Opening_Spread')) is not None:
        for field,value in list(home.items()):
            if field.startswith(('_V218_PTIDX_','_V212_PT_')) and field.endswith('_EDGE_POINTS') and b.num(value) is not None:
                old=b.num(away.get(field))
                if old is None:away[field]=-b.num(value)
                elif not math.isclose(old,-b.num(value)):home.pop(field,None);away.pop(field,None)
    for field,value in list(home.items()):
        if field.startswith('Pathi_FB_') and field.endswith('__ROAD_SIDE'):
            away[field.removesuffix('__ROAD_SIDE')]=value
    from ncaaf_v55_r66 import native_catalog_enabled
    expanded=native_catalog_enabled(reg)
    # Identical atom presence checks are pure for this fixed pair.
    possible_cache={}
    def possible(row,atoms):
        if memo is None:return r66_possible(row,atoms,evaluator)
        for atom in atoms:
            key=(id(row),atom)
            if key not in possible_cache:
                fields=_r72_pathi_fields(evaluator,memo) if atom in ('EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS') else None
                possible_cache[key]=r66_possible(row,[atom],evaluator,pathi_fields=fields)
            if not possible_cache[key]:return False
        return True
    for sid,rule in reg.get('r64_native_records',{}).items():
        if rule['market']!=market or (not expanded and rule['research_disposition']!='ORIGINAL_RESEARCH_PLAY'):continue
        def mark(state):
            counts[state]+=1
            if coverage is not None:coverage.setdefault(sid,Counter())[state]+=1
        try:
            mark('CATALOG_RULES_CONSIDERED')
            atoms=rule['atoms']
            if expanded and any(not r66_contract_known(a) for a in atoms):
                mark('UNSUPPORTED_ATOM_CONTRACT_HOLD');continue
            if any(b._v55_miner_live_excluded_atom(a) for a in atoms):
                mark('EXCLUDED_ATOM_HOLD');continue
            if expanded and any('ATS' in a for a in atoms) and any(r.get('CFBD_Prior_ATS_Archive_Reference_Used') or r.get('CFBD_Prior_Market_Archive_Reference_Used') for r in (home,away)):
                mark('PRIOR_ATS_SOURCE_HOLD');continue
            if expanded and any(a.startswith(('PT_','PTIDX_','META_PT_')) for a in atoms) and not pt_ref:
                mark('PT_SOURCE_HOLD');continue
            if any(a.startswith(('PTIDX_','META_PT_','PT_EXMETA_','PT_ALL_')) for a in atoms) and not pt_ref:
                mark('PT_SOURCE_HOLD');continue
            if 'STAT_EDGE_2_MINUS' in atoms:
                mark('STAT_HISTORICAL_LIVE_PARITY_HOLD');continue
            if any(a.startswith('CFBD_PORTAL_') for a in atoms) and any(r.get('CFBD_Complete_Portal_Response_Shadow') for r in (home,away)):
                mark('PORTAL_SHADOW_HOLD');continue
            if any(a.startswith('ATS_') for a in atoms) and any(r.get('CFBD_Prior_ATS_Archive_Reference_Used') for r in (home,away)):
                mark('PRIOR_ATS_SOURCE_HOLD');continue
            if expanded and rule['research_disposition']!='ORIGINAL_RESEARCH_PLAY' and not (possible(home,atoms) or possible(away,atoms)):
                mark('MISSING_REQUIRED_INPUT_PRECHECK')
                if coverage is not None:
                    for atom in atoms:
                        if not possible(home,[atom]):coverage[sid]['missing_home:'+atom]+=1
                        if not possible(away,[atom]):coverage[sid]['missing_away:'+atom]+=1
                continue
            result=evaluate_pair(rule,home,away,evaluator,**({'memo':memo,'memo_stats':memo_stats} if memo is not None else {}));mark(result['status'])
            if coverage is not None:
                for atom in atoms:
                    if atom not in result['home_atoms']:coverage[sid]['provider_unknown_home:'+atom]+=1
                    if atom not in result['away_atoms']:coverage[sid]['provider_unknown_away:'+atom]+=1
            if result['status']!='FIRED':continue
            q=sides.get(result['side'])
            if not q:mark('NO_PAIRED_QUOTE');continue
            qt=b.clock(q['quote_observed_at_utc']);kick=b.clock(q['kickoff_utc'])
            if not qt or not kick or not qt<=at<kick or at-qt>b.timedelta(minutes=b._v55_direct_quote_minutes()):mark('QUOTE_TIME_HOLD');continue
            receipt={**result,'provider_sha256':_r72_provider_sha(evaluator,memo),'source_sha256':rule['source_sha256'],
                     'feature_asof_utc':source_time.isoformat(),'evaluated_at_utc':at.isoformat(),'pt_ref':pt_ref}
            fields={k:q[k] for k in ('game_id','market','side','book','line','odds','quote_observed_at_utc','kickoff_utc')}
            cid=b.sha([PRODUCER,sid,rule['definition_sha256'],fields,receipt])
            dep='SYSTEM_MINER|FROZEN_V5_SHARED_DISCOVERY'
            events.append({**fields,'producer':PRODUCER,'source_family':'SYSTEM_MINER','system_id':sid,'frozen_definition_sha256':rule['definition_sha256'],
                           'r64_native_receipt':receipt,'r26l_trigger_atoms':atoms,'capture_id':cid,
                           'quote_capture_ref':q.get('quote_capture_ref') or 'bq://sharplogger.sharp_data.sharp_moves_master#'+b.sha(fields),
                           'signal_observed_at_utc':at.isoformat(),'direction_verified':True,'original_event_created_prospectively':True,
                           'prospective_evaluation_after_quote':True,'qualification_level':'HISTORICAL_SCREEN_ONLY',
                           'evidence_family_key':dep,'independence_group':dep,'bet_authority':0})
            mark('CAPTURE_PREPARED')
        except Exception as exc:
            # A broken single recipe must not suppress unrelated Native rules.
            mark('RULE_EVALUATION_'+type(exc).__name__)
            continue
    return events,dict(counts)

def validate_capture(e,reg,at,evaluator,*,memo=None,memo_stats=None):
    import ncaaf_v55_backend as b
    rule=reg.get('r64_native_records',{}).get(e['system_id'])
    from ncaaf_v55_r66 import native_catalog_enabled
    if not rule or (rule['research_disposition']!='ORIGINAL_RESEARCH_PLAY' and not native_catalog_enabled(reg)) or rule['definition_sha256']!=e.get('frozen_definition_sha256') or rule['market']!=e['market'] or e.get('producer')!=PRODUCER or e.get('bet_authority')!=0:return None
    if not all(e.get(f) is True for f in ('direction_verified','original_event_created_prospectively','prospective_evaluation_after_quote')):return None
    r=e['r64_native_receipt'];source=b.clock(r['feature_asof_utc']);obs=b.clock(e['signal_observed_at_utc']);qt=b.clock(e['quote_observed_at_utc']);kick=b.clock(e['kickoff_utc'])
    if not source or not obs or not qt or not kick or not source<=obs<=at<kick or not qt<=obs or obs-qt>b.timedelta(minutes=b._v55_direct_quote_minutes()):return None
    if r['source_sha256']!=rule['source_sha256'] or r['provider_sha256']!=_r72_provider_sha(evaluator,memo) or r['evaluated_at_utc']!=e['signal_observed_at_utc']:return None
    if native_catalog_enabled(reg) and (any(not r66_contract_known(a) or b._v55_miner_live_excluded_atom(a) for a in rule['atoms']) or (any(a.startswith(('PT_','PTIDX_','META_PT_')) for a in rule['atoms']) and not r.get('pt_ref'))):return None
    replay=evaluate_pair(rule,r['home_inputs'],r['away_inputs'],evaluator,memo=memo,memo_stats=memo_stats)
    if any(r.get(k)!=v for k,v in replay.items()) or replay['status']!='FIRED' or replay['side']!=e['side']:return None
    fields={k:e[k] for k in ('game_id','market','side','book','line','odds','quote_observed_at_utc','kickoff_utc')}
    cid=b.sha([PRODUCER,e['system_id'],rule['definition_sha256'],fields,r])
    if e['capture_id']!=cid or not str(e.get('signal_capture_ref','')).endswith('#'+cid) or not e.get('quote_capture_ref'):return None
    return ('SYSTEM_MINER',e['system_id'],e['market'],rule['definition_sha256'])
