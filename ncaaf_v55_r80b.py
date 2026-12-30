"""Exact two-perspective spread inputs; no outcome, authority or odds changes."""
import math
PT_FIELDS=tuple('_V218_PTIDX_'+p+'_EDGE_POINTS' for p in ('LINECONG','LINETALIS','LINEMASSEY','LINEPIMEAN','LINELOUD'))
def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None
def exact(a,b):
    return a is not None and b is not None and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9)
def spread_pair(home,away,forecast,opener,pt_ref,backend,pathi_fields=()):
    """Re-express the signed home forecast on the other side of the SAME opener.
    Do not use current price, infer a missing forecast, or invert arbitrary fields.
    Road Pathi flags are explicit independently calculated values, not negations.
    """
    counts={'pt_away_connected':0,'pt_conflicts':0,'pathi_away_connected':0,'pathi_conflicts':0}
    op=number(opener)
    if pt_ref and isinstance(forecast,dict) and op is not None and exact(number(home.get('Opening_Spread')),op) and exact(number(away.get('Opening_Spread')),-op):
        expected=backend._v55_miner_pt_fields(forecast,op,{})
        for field in PT_FIELDS:
            val=number(expected.get(field))
            if val is None:continue
            present=number(home.get(field));old=number(away.get(field))
            # Proven original home input, same forecast and opener. Conflicts
            # remove both atom inputs from the native evaluator only.
            if not exact(present,val) or (old is not None and not exact(old,-val)):
                home.pop(field,None);away.pop(field,None);counts['pt_conflicts']+=1;continue
            if old is None:away[field]=-val;counts['pt_away_connected']+=1
    if number(home.get('Neutral_Site'))==0:
        for field in pathi_fields:
            val=number(home.get(field+'__ROAD_SIDE'))
            if val not in (0,1):continue
            old=number(away.get(field))
            if old is not None and old!=val:
                away.pop(field,None);counts['pathi_conflicts']+=1
            elif old is None:away[field]=int(val);counts['pathi_away_connected']+=1
    return counts
