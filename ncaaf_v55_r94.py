"""R94 exact source recovery receipt; evidence-only, no eligibility changes."""
import hashlib,json,base64,zlib
from functools import lru_cache
PIN='e9013a247b085c123c4e03af8c20e833cccd35fb6036f1029db31b5beb604b49'
DIGEST='b1ebcdc253625165262970a464aeda3bb5f133bd4f80655f39f154c95a43b235'
PACKED='eNq9lNtu4zYQht9F105BcngY+k615Y0Bx144zu6mRUEMT1kBimXYyrbFJu9eKhdNjWyKRQsspAuJJIbzz3z/fK3oYfjcH9vhz2rKJlWkgTydkju0+2paJcs4kJDGM1SBCwgyMaCMQbCEACGECCp7zUBnzoSNHrhXPpUV6aWtJlWfc9fuk0tf2pj2IbnTZxJKl+AcgCvgOYPhATjaJIUp8aSwXkcCUibkGHkipTkPOTHFM0SFHBGTxxL8FPpDOlXTr9X17fWuuXJXy3WzfVzP6npxcdXMLi/mDOTP3ALox9PhmCieHoWWEZMlwwCF9B6CkcC1QC3KEpisDWCQmAm9IcokAH3RnDBG4zUfrzuvWn7oOnei+0P3D3nBEqDCqI2FGBRIj1FgSsoaDbY8UnsFRBiip5QVD0ZZrsptwJhSrMi7o/tRHbeTaize8HzfD5U6qcbmlRTYT6r08tjetXvq3Jd2P9BdciEdhza3KVbTTN0pTarDse2P7nAgV1KIbaBhVIDjRj8ScHT3ZZn2Lv1BYXiu3mE4Ozuqfe7rq4piDAJFZt5bZrIRwhdNSctSQsVNihmjxEJfiIIxL4BASSoI+WhBCyVGYFKXwtD2exf6/XDsu29IeDlzGmh4KClVm+3y3XJdr9y63i0/NG692bn6/fvt5kMzH6MWYeVU/bG+Hf+Gvsh5VYNR10BdaaMb+vJxtsnGveNdGtzv3aGa/srFxEzYb0+T827frJeLZTO/QK1mCwX1rLZYg1FmsagN1i+NN1Jq8pYzr7hgurwFNUm2+MkaqQptlIQMBoONUkeOJGW0yI3PXmptv5NxLyLaEDJZDlkUG5NWzKZstCdgmUqrchLCFtqKg4NNZUCgNmhLNkGz/MK44G8z/uNU/427+V+4szdx5/iKd/YW7p5Kbb2kgnZO3KKUYH0xq8jaC18KDB551mUkc6lFUmackmXsCrIs8JD+O+6Lm9XKXS6vd5vtrbtuVs1s18zd7nK7uXl36QQTqjjANZ/q2c4ttptfmrVbbFZzt918vP5eO7B/ccMIw7kdYIKjHZ6e/gKXoxKK'
@lru_cache(maxsize=1)
def evidence():
    data=zlib.decompress(base64.b64decode(PACKED,validate=True))
    if hashlib.sha256(data).hexdigest()!=DIGEST:raise ValueError('R94_RECEIPT_DRIFT')
    d=json.loads(data)
    if d['database_pin']!=PIN or d['authority']!=0:raise ValueError('R94_PIN')
    return d
def compare(reg,identity,market,side,line,prior):
    if reg.get('r63_database_sha256')!=PIN or reg.get('r90_database_pin')!=PIN or market!='spreads':return None
    if prior.get('status')=='R82_CORRECTED_SCOPE' or prior.get('authority')!=0:return None
    e=evidence()['scopes'].get(identity)
    if not e or (e['side'],e['line'],e['games'])!=(side,line,prior.get('games')) or e['target_wlp']!=[prior.get(x) for x in ('wins','losses','pushes')]:return None
    from ncaaf_v55_r66 import key
    scope=reg.get('r66_scopes',{}).get(key(identity,market,side,line),{})
    if (scope.get('identity'),scope.get('side'),scope.get('line'),scope.get('scope_sample_sha256'),scope.get('sample_sha256'),scope.get('history_games'))!=(identity,side,line,e['scope_sample_sha256'],e['full_sample_sha256'],e['games']):return None
    return dict(e,source_sha256=evidence()['offline_evidence_sha256'])
def display(e):
    if not e:return ''
    n=e['games']
    if e['talent_total_predicates']:
        return f'R94: {n}/{n} talent + opening-total numeric predicates; {e["provider_median_exact"]}/{n} ledger/median opens equal; original selection/vintage not certified'
    return f'R94: PT Pi Ratings {e["pt_predicates"]}/{n}; stored PPA/drive {e["stored_ppa_predicates"]}/{n}; prior-only CFBD {e["prior_ppa_predicates"]}/{n}; original native not approved'
