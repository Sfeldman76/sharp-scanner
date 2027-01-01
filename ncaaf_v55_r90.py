"""R90 recovered historical reference, never a decision or qualification lane."""
import hashlib,json,math
from datetime import datetime,timedelta
PARENT='73459ece0d3d74d61f786eed97edc0b58ef906972d8c6bd7c105cc41d2dcc4c0'
SOURCE='3b1ae3219b497a65f839152853dba1e3d23dacf7c568d3c1d9a48663295f8436'
CATALOG='4df58fc1ff6cc602d3574f0a3441831c1a735077d4d52d045f85486ee1ebb61a'
HOLD='REFERENCE_ONLY_ORIGINAL_PREGAME_VINTAGE_AND_SELECTION_NOT_CERTIFIED'
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def require(b,msg):
 if not b:raise ValueError('R90_'+msg)
def identities(doc,cat):
 out={}
 reg=doc['runtime_registry']['systems']; index=doc['runtime_identities']
 for i,r in cat['models'].items():
  short='|'.join(i.split('|')[:3]);rt=reg.get(short,{})
  if r['runtime_identity_present']:
   require(i in index and rt.get('definition_sha256')==i.split('|')[-1] and rt.get('historical_sample_sha256')==r['sample_sha256'] and rt.get('recipe_sha256')==r['recipe_sha256'] and rt.get('model_artifact_sha256')==r['artifact_sha256'],'MODEL_IDENTITY_DRIFT')
  else:
   # Original exact R24 recipe/definition only, deliberately not inserted into runtime registry.
   require(i.split('|')[2]=='h2h' and i not in index,'MODEL_REFERENCE_IDENTITY_DRIFT')
  out[i]=r|{'binding':'R24_EXACT_MODEL_RECIPE_REFERENCE'}
 for i in index:
  short='|'.join(i.split('|')[:3]);r=cat['ml'].get(short)
  if not r:continue
  saved=doc.get('r66_recovered',{}).get('records',{}).get(i,{})
  if saved.get('identity')!=i or saved.get('reference_sample_sha256')!=r['sample_sha256']:continue
  rt=reg.get(short,{})
  if rt and (rt.get('definition_sha256')!=i.split('|')[-1] or rt.get('historical_sample_sha256')!=r['sample_sha256']):continue
  out[i]=r|{'binding':'R66_EXACT_IDENTITY_AND_R7_SAMPLE_HASH','source':'R7'}
 return out
def validate(doc):
 p=doc['r90_restored_reference'];cat=p['catalog'];source=p['source']
 require(doc['bet_authority']==0 and p['authority']==0 and source['parent_sha256']==PARENT and cat['source_sha256']==SOURCE and digest(source)==SOURCE and digest(cat)==CATALOG and digest(p)==doc.get('r90_restored_reference_sha256'),'PIN_DRIFT')
 bound=identities(doc,cat)
 require(len(bound)==98 and sum(x['binding']=='R66_EXACT_IDENTITY_AND_R7_SAMPLE_HASH' for x in bound.values())==92,'REFERENCE_CROSSWALK_DRIFT')
def projection(doc,pin):
 if 'r90_restored_reference' not in doc:return {}
 cat=doc['r90_restored_reference']['catalog']
 return {'r90_database_pin':pin,'r90_bound':identities(doc,cat),'r90_scopes':cat['scopes'],'r90_books':cat['books'],'r90_catalog_sha256':CATALOG}
def clock(x):
 try:return datetime.fromisoformat(str(x).replace('Z','+00:00'))
 except (ValueError,TypeError):return None
def profit(o):
 try:o=float(o)
 except (TypeError,ValueError):return None
 return (o/100 if o>=100 else 100/-o) if math.isfinite(o) and abs(o)>=100 else None
def metrics(rec,market,odds):
 from scipy.special import betainc,betaincinv
 w,l,p,n=(rec[k] for k in ('wins','losses','pushes','games'));net=profit(odds)
 if not n or not w+l or net is None:return {}
 baseline=1/(1+net) if market=='h2h' else .5
 posterior=float(betainc(l+1,w+1,1-baseline)) if w+l>=12 and rec['seasons']>=3 else None
 mean=(w+1)/(w+l+2);lo=float(betaincinv(w+1,l+1,.2));frac=(w+l)/n
 ev=frac*(mean*net-(1-mean));lower=frac*(lo*net-(1-lo))
 return dict(posterior=posterior,research_ev=ev,research_lower_ev=lower,numerical_price_pass=posterior is not None and posterior>=.8 and ev>=.02 and lower>0)
def compare(base,ids,k,pair,reg,at,captures,*,max_minutes=60):
 if len(ids)!=1 or len(captures)!=1 or not captures[0] or reg.get('r90_catalog_sha256')!=CATALOG or reg.get('r90_database_pin')!=reg.get('r63_database_sha256'):return base
 i=ids[0];r=reg.get('r90_bound',{}).get(i)
 if not r:return base
 g,m,s,b,line,odds,qt=k[0];kick=k[1];old=clock(pair.get('oldest_pair_quote_observed_at_utc'))
 if not old or not old<=qt<=at<kick or at-old>timedelta(minutes=max_minutes) or profit(odds) is None or i.split('|')[2]!=m:return base
 if s not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY')):return base
 if m=='h2h' and line is not None:return base
 full=r['full']|{'basis':'R90 original '+r['source']+' full-system reference','sample_sha256':r['sample_sha256']}
 ref={'identity':i,'source':r['source'],'binding':r['binding'],'status':HOLD,'full':full,'scope':{},'market':m,'side':s,'book':b,'line':line,'odds':odds,'authority':0}
 scopes=reg['r90_scopes'];scope=None
 if m=='totals' and isinstance(line,(int,float)) and math.isfinite(line) and 0<line<=150 and float(2*line).is_integer():
  scope=scopes.get('|'.join((i,s,str(int(2*line)))))
  basis='R12 original total direction; fixed +/-1.5 line band; regraded at current line'
 elif m=='h2h':
  book=b if b in reg['r90_books'] else '*';band=min(19,int(20/(1+profit(odds))))
  scope=scopes.get('|'.join(('|'.join(i.split('|')[:3]),book,s,str(band))))
  basis='R9 archived quoted price band, not historical executable odds'
 elif m=='spreads':
  # R66/R82 remains the existing active scope. Merely expose its own numeric diagnostics for forecast-only rows.
  prior=base.get('r66_scope') or {}
  if prior.get('games') and all(type(prior.get(z)) is int for z in ('wins','losses','pushes','games')) and prior['wins']+prior['losses']+prior['pushes']==prior['games']:
   ref['scope']={z:prior.get(z) for z in ('wins','losses','pushes','games','posterior','research_ev','research_lower_ev','numerical_price_pass')}|{'basis':'Existing R66 matched scope (reference only)'}
 if scope:
  met=metrics(scope,m,odds)
  if m=='totals':
   orig=metrics(scope['original'],m,odds)
   met['numerical_price_pass']=bool(met.get('numerical_price_pass') and orig.get('numerical_price_pass'))
  ref['scope']=scope|met|{'basis':basis}
 return dict(base,r90_reference=ref)
def bind(opinions,captures):
 for g,ops in opinions.items():
  for o in ops:
   key=(str(g),o.get('brain'),o.get('system'),o.get('definition_sha256'),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('quote_utc'),o.get('signal_capture_ref'))
   r=captures.get(key)
   if r and r.get('r90_reference'):o['r90_reference']=r['r90_reference']
def summary(reg,rows):
 refs=[r['r90_reference'] for r in rows if r.get('r90_reference')]
 return {'catalog_sha256':reg.get('r90_catalog_sha256'),'bound_references':len(reg.get('r90_bound',{})),'live_reference_rows':len(refs),'matched_scope_rows':sum(bool(x['scope']) for x in refs),'numerical_screen_passes_reference_only':sum(x['scope'].get('numerical_price_pass') is True for x in refs),'authority':0,'new_approved_records':0}
def compact(ref):
 # Board projection only: keep exact metrics; raw scope hashes and provider evidence remain in audit.
 return {'status':ref['status'],'full':{k:ref['full'].get(k) for k in ('wins','losses','pushes','games','basis')},'scope':{k:ref['scope'].get(k) for k in ('wins','losses','pushes','games','basis','posterior','research_ev','research_lower_ev','numerical_price_pass')} if ref['scope'] else {}}
