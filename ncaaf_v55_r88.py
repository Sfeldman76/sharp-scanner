"""R88 opt-in context and forecast lookup repair. No new authority."""
import math,os
PATHI=tuple('Pathi_FB_'+x for x in (
 'Dog_Below_Key_3','Dog_Below_Key_7','Dog_Hook_Above_3','Dog_Hook_Above_7','Dog_Hook_Above_10',
 'Dog_TotalSpread_Gap_LE10','Favorite_Below_Key_3','Favorite_Below_Key_7','Favorite_Below_Key_10',
 'Favorite_Laying_Hook_3','Favorite_Laying_Hook_7','Usually_Dog_Now_Favorite','Usually_Favorite_Now_Dog'))
BIGAL=('BigAl_CF2_Away_Tightener','BigAl_CF_Enhancer_RevengeDog')
FORECAST=frozenset(('CORE','STAT'))
def enabled():return os.getenv('NCAAF_V55_R88_ENABLED')=='1' and os.getenv('NCAAF_V55_R63_CANONICAL')=='1'
def number(x):
 try:
  n=float(x);return n if math.isfinite(n) else None
 except (ValueError,TypeError):return None
def state(v):return 'TRUE' if number(v)==1 else 'FALSE' if number(v)==0 else 'MISSING'
def conjunction(values):
 return 0 if any(x is False for x in values) else 1 if all(x is True for x in values) else None
def pred(x,fn):
 n=number(x);return None if n is None else bool(fn(n))
def bigal_context(row,flags):
 # Exact original context rules. Unknown inputs stay unknown. Do not add
 # these to EXPERT_BIGAL_ANY: the original frozen atom uses only base rules.
 return {BIGAL[0]:conjunction([pred(flags.get('BigAl_CF2_LateSeasonRevengeDog'),lambda n:n==1),pred(row.get('Is_Home'),lambda n:n==0)]),
         BIGAL[1]:conjunction([pred(row.get('Is_Regular_Season'),lambda n:n==1),pred(row.get('Revenge_Flag'),lambda n:n==1),pred(row.get('Current_Spread'),lambda n:n>0)])}
def pathi_context(fields,neutral):
 # Read only the freshly evaluated output of the existing generator.
 # The road-side evaluator intentionally excludes unknown/neutral site.
 return {side:{name:state(fields.get(name+suffix)) if side=='HOME' or number(neutral)==0 else 'MISSING' for name in PATHI}
         for side,suffix in (('HOME',''),('AWAY','__ROAD_SIDE'))}
def context_record(context,metadata):
 return {'role':'CONTEXT_ONLY','independent_vote':False,'authority':0,
         'source':metadata,'rules':{name:state(v) for name,v in context.items()}}
def forecast_access(reg,ids,m,side,line,key):
 # Only a verified standalone scope may escape forecast-only. CORE+STAT
 # remains dependent until independently qualified joint evidence exists.
 if not enabled() or len(ids)!=1 or ids[0].split('|')[0] not in FORECAST or m not in ('spreads','totals') or line is None:return False
 if reg.get('r58_joint_load_status')!='LOADED' or ids[0] not in reg.get('r63_runtime_identities',{}):return False
 ident=ids[0];f=reg.get('r65_source_facts',{}).get('items',{}).get(ident,{})
 if not all(f.get('facts',{}).get(n) is True for n in ('rule_equivalence','pregame_feature_lineage','selection_control')) or any('CONFLICT' in str(h) or 'DEFECT' in str(h) for h in f.get('holds',[])):return False
 d=reg.get('r58_joint_records',{}).get(key)
 if not d:
  a=reg.get('r63_saved_assessments',{}).get(key,{})
  p=a.get('direct_history',{})
  if a.get('evidence')!='READY' or p.get('source_and_reference_verified') is not True:return False
  d=p.get('record')
 if not isinstance(d,dict):return False
 return (d.get('components')==list(ids) and d.get('market')==m and d.get('side')==side and d.get('line')==line and d.get('status')=='VALIDATED' and d.get('action')=='PLAY' and d.get('selection_control_verified') is True and d.get('bet_authority')==0 and not d.get('holds') and bool(reg.get('history_sha256')) and d.get('history_sha256')==reg.get('history_sha256') and (d.get('research_selection') or {}).get('method')=='REUSE_ORIGINAL_FROZEN_SYSTEM_SELECTION' and bool(d.get('source_ref')) and d.get('component_samples')==[f.get('sample_sha256')] and bool(f.get('sample_sha256')))

def forecast_diagnostics(reg,ids,m,side,line,key):
 """Read-only proof inventory; do not treat a fact as verified if absent."""
 ids=tuple(ids)
 if len(ids)!=1:return {'status':'DEPENDENT_OR_COMBINED_FORECAST','authority':0}
 ident=ids[0]
 f=reg.get('r65_source_facts',{}).get('items',{}).get(ident,{})
 facts={n:f.get('facts',{}).get(n) is True for n in ('rule_equivalence','pregame_feature_lineage','selection_control')}
 saved=reg.get('r63_saved_assessments',{}).get(key,{}) if key else {}
 scope=reg.get('r66_scopes',{}).get(key,{}) if key else {}
 d=reg.get('r58_joint_records',{}).get(key) if key else None
 if not d and saved.get('evidence')=='READY' and (saved.get('direct_history') or {}).get('source_and_reference_verified') is True:
  d=(saved.get('direct_history') or {}).get('record')
 return {'identity':ident,'market':m,'side':side,'line':line,'scope_key':key,'authority':0,
         'lookup_loaded':reg.get('r58_joint_load_status')=='LOADED','exact_identity_present':ident in reg.get('r63_runtime_identities',{}),
         'source_fact_record_present':bool(f),'source_facts':facts,'source_holds':f.get('holds',[]),
         'saved_scope_present':bool(scope),'saved_assessment_present':bool(saved),'saved_decision_present':bool(d),
         'saved_decision_status':d.get('status') if isinstance(d,dict) else None,
         'saved_decision_action':d.get('action') if isinstance(d,dict) else None,
         'forecast_access':forecast_access(reg,ids,m,side,line,key)}

# The same immutable research database carries the R88 evidence. The payload
# is pinned at build time; the child generation is byte-pinned at preparation.
import hashlib,json
PARENT='3a23c9e5b10dc23ba34d3af3bd150cd25ff7a19b14b16b11d935d173d1a616dc'
EVIDENCE='0170d2293751b2733f47ffd1df478b027690fea8716e93637373c0314285cc20'
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def require(ok,label):
 if not ok:raise ValueError(label)
def child(doc):
 p=doc.get('r88_consolidated_evidence')
 return bool(isinstance(p,dict) and p.get('parent_sha256')==PARENT and doc.get('r88_consolidated_evidence_sha256')==EVIDENCE and digest(p)==EVIDENCE)
def validate(doc):
 require(child(doc),'R88_EVIDENCE_DRIFT')
 p=doc['r88_consolidated_evidence'];r=p['recovered'];s=p['selection']
 require(p['authority']==r['authority']==s['authority']==doc['bet_authority']==0,'R88_AUTHORITY_DRIFT')
 require(len(r['scope_references'])==3039 and len(r['full_reference_samples'])==62 and len(s['systems'])==10 and len(r['expert_context_catalog'])==15,'R88_INVENTORY_DRIFT')
 require(r['counts']['new_approved_records']==s['counts']['new_approved_records']==0,'R88_APPROVAL_DRIFT')
 parent=doc['r66_recovered'];records=parent['records'];scopes=parent['scopes']
 for ident,x in r['full_reference_samples'].items():
  require(ident in doc['runtime_identities'] and records[ident]['reference_sample_sha256']==x['sample_sha256'] and digest([row[:5] for row in x['rows']])==x['sample_sha256'],'R88_FULL_SAMPLE_DRIFT')
 for k,x in r['scope_references'].items():
  y=scopes[k]
  require(x['identity']==y['identity'] and x['market']==y['market'] and x['side']==y['side'] and x['line']==y['line'] and x['scope_sha256']==y['scope_sample_sha256'] and x['count']==y['history_games'] and x['authority']==0,'R88_SCOPE_DRIFT')
 for ident,record in s['systems'].items():
  require(record['original_freeze_verified'] is True and record['selection_adjustment_verified'] is False and record['complete_trial_universe_verified'] is False and record['authority']==0,'R88_SELECTION_UPGRADE')
  require(ident in r['priority_selection_targets'] and set(record['scopes'])==set(r['priority_selection_targets'][ident]['scopes']),'R88_TARGET_SCOPE_DRIFT')
  for k,x in record['scopes'].items():
   y=scopes[k]
   require(x['scope_sha256']==y['scope_sample_sha256'] and x['matched_metrics']==y['target_metrics'] and x['matched_posterior']==y['target_posterior'] and x['selection_control_verified'] is False,'R88_PRIORITY_DRIFT')
 require(sum(len(v['scopes']) for v in s['systems'].values())==122,'R88_PRIORITY_COUNT')
 require(all(x['role']=='CONTEXT_ONLY' and x['independent_vote'] is False and x['authority']==0 for x in r['expert_context_catalog'].values()) and sum(len(x['historical_occurrences']) for x in r['expert_context_catalog'].values())==6170,'R88_CONTEXT_DRIFT')
def projection(doc,pin):
 if 'r88_consolidated_evidence' not in doc:return {}
 require(child(doc),'R88_CHILD_EVIDENCE_INVALID')
 p=doc['r88_consolidated_evidence'];r=p['recovered'];s=p['selection']
 return {'r88_load_status':'LOADED','r88_database_pin':pin,'r88_evidence_sha256':EVIDENCE,'r88_counts':r['counts'],'r88_selection_counts':s['counts'],'r88_scope_references':r['scope_references'],'r88_priority_scopes':{k:v for x in s['systems'].values() for k,v in x['scopes'].items()},'r88_context_catalog':{k:{'role':v['role'],'historical_occurrences':len(v['historical_occurrences']),'independent_vote':False} for k,v in r['expert_context_catalog'].items()}}
def loaded(reg):
 return reg.get('r88_load_status')=='LOADED' and reg.get('r88_database_pin')==reg.get('r63_database_sha256') and reg.get('r88_evidence_sha256')==EVIDENCE
def active(reg):return enabled() and loaded(reg)
def compare(result,ids,k,pair,reg,at,captures):
 if not active(reg) or len(ids)!=1 or len(captures)!=1 or not captures[0]:return result
 g,m,side,book,line,odds,qt=k[0]
 if m not in ('spreads','totals') or line is None:return result
 key=digest(('R58B_FROZEN_JOINT_V1',tuple(ids),m,side,float(line)))
 rec=reg['r88_scope_references'].get(key)
 if not rec or (rec['identity'],rec['market'],rec['side'],rec['line'])!=(ids[0],m,side,line):return result
 saved=reg['r66_scopes'].get(key,{})
 if saved.get('scope_sample_sha256')!=rec['scope_sha256']:return result
 # Preserve all existing outcomes, even previously accepted research-only
 # TEST BETs whose original selection status was false. No new approval.
 scope=result.get('r66_scope') or {}
 metrics=saved.get('target_metrics') or {}
 matches=all(scope.get(f)==metrics.get(f) for f in ('wins','losses','pushes')) and scope.get('games')==rec['count']
 evidence={'scope_key':key,'scope_sample_sha256':rec['scope_sha256'],'reference_games':rec['count'],'exact_sample_recovered':True,'matched_metrics_agree':matches,'priority':key in reg['r88_priority_scopes'],'authority':0}
 # R82 corrected scope is the active display/decision reference, not the old R66 sample.
 # Keep the old receipt for audit but never describe it as the active matched sample.
 evidence['reference_kind']='R66_LEGACY_REFERENCE' if scope.get('status')=='R82_CORRECTED_SCOPE' else 'R66_RECOVERED_REFERENCE'
 evidence['active_scope_status']=scope.get('status')
 evidence['active_scope_games']=scope.get('games')
 evidence['comparison_status']='R82_CORRECTED_SCOPE_LEGACY_COMPARISON' if scope.get('status')=='R82_CORRECTED_SCOPE' else 'MATCHED_METRICS_AGREE' if matches else 'UNRECONCILED_METRICS'
 if evidence['priority']:
  p=reg['r88_priority_scopes'][key]
  evidence.update(original_frozen_selection_found=True,selection_control_verified=False,prior_selection_grade_matches=p['prior_selection_grade_matches'],selection_status='ORIGINAL_SELECTION_CONTROL_NOT_CERTIFIED')
 return dict(result,r88_evidence=evidence)
def bind(opinions,captures):
 for g,ops in opinions.items():
  for o in ops:
   key=(str(g),o.get('brain'),o.get('system'),o.get('definition_sha256'),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('quote_utc'),o.get('signal_capture_ref'))
   row=captures.get(key)
   if row and row.get('r88_evidence'):o['r88_evidence']=row['r88_evidence']
   if row and row.get('r88_forecast_scope_verified'):o['r88_forecast_scope_verified']=True
def summary(reg,results):
 matched=[r['r88_evidence'] for r in results if r.get('r88_evidence')]
 return {'load_status':'LOADED','evidence_sha256':EVIDENCE,'counts':reg['r88_counts'],'selection_counts':reg['r88_selection_counts'],'live_exact_scope_matches':len(matched),'live_priority_scope_matches':sum(x['priority'] for x in matched),'live_matched_metrics_agree':sum(x['matched_metrics_agree'] for x in matched),'context_rule_count':len(reg['r88_context_catalog']),'new_approved_records':0,'authority':0}
