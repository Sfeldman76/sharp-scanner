"""Typed positive witnesses for the frozen Miner evaluator; no historical approval."""
from ncaaf_v55_r92 import number
PATHI_BASE=('Pathi_FB_Dog_Hook_Above_3', 'Pathi_FB_Dog_Hook_Above_7', 'Pathi_FB_Dog_Hook_Above_10', 'Pathi_FB_Dog_10_Plus', 'Pathi_FB_Dog_0_to_3', 'Pathi_FB_Dog_3_to_3_5', 'Pathi_FB_Dog_3_5_to_6_5', 'Pathi_FB_Dog_On_7', 'Pathi_FB_Dog_Above_7', 'Pathi_FB_Dog_Below_Key_3', 'Pathi_FB_Dog_Below_Key_7', 'Pathi_FB_Favorite_Below_Key_3', 'Pathi_FB_Favorite_Below_Key_7', 'Pathi_FB_Favorite_Below_Key_10', 'Pathi_FB_Favorite_Laying_Hook_3', 'Pathi_FB_Favorite_Laying_Hook_7', 'Pathi_FB_Dog_TotalSpread_Gap_LE10', 'Pathi_FB_Dog_Moved_Below_Key_3', 'Pathi_FB_Dog_Moved_Above_Key_3', 'Pathi_FB_Dog_Moved_Below_Key_7', 'Pathi_FB_Dog_Moved_Above_Key_7', 'Pathi_FB_Dog_Moved_Below_Key_10', 'Pathi_FB_Dog_Moved_Above_Key_10', 'Pathi_FB_Crossed_Key_Toward_Team', 'Pathi_FB_Crossed_Key_Away_From_Team', 'Pathi_FB_Usually_Dog_Now_Favorite', 'Pathi_FB_Usually_Favorite_Now_Dog')
PATHI_FIELDS=PATHI_BASE+tuple(x+'__ROAD_SIDE' for x in PATHI_BASE)
PATHI={'EXPERT_PATHI_ANY':1,'EXPERT_PATHI_MULTI_2PLUS':2}
CONF={'CONF_ACC','CONF_MOUNTAIN_WEST'}
CONF_FIELDS=('Conference','Team_Conference','Conference_Norm','Context_Conference')
UNDER='TEAM_OFF_RESULT_UNDERPERFORMANCE'
MARGINS=('Pregame_Prev_SU_Margin','Prev_SU_Margin','Context_Prev_SU_Margin')
SCORES=('Team_RQ_Prev_Deceptive_Loss_Score','Team_RQ_Prev_Loss_Adversity_Score')
ATOMS=set(PATHI)|CONF|{UNDER}
def text_value(v):
    return v if isinstance(v,str) and v.strip().upper() not in ('','NAN','NONE','<NA>','UNKNOWN') else None
def capture(atom,row):
    # Only actual source components. A positive OR/threshold may be proved
    # by observed true witnesses; an unknown is never converted to zero.
    if atom in PATHI:
        return {k:number(row[k]) for k in PATHI_FIELDS if k in row and number(row[k]) in (0,1)}
    if atom in CONF:
        for k in CONF_FIELDS:
            v=text_value(row.get(k))
            if v is not None:return {k:v}
            # Frozen tfirst stops on nonempty UNKNOWN: never skip it.
            if str(row.get(k)).strip().upper() not in ('','NAN','NONE','<NA>'):return {}
        return {}
    if atom==UNDER:
        values={}
        for k in MARGINS:
            if (v:=number(row.get(k))) is not None:
                values[k]=v;break
        for k in SCORES:
            if (v:=number(row.get(k))) is not None:values[k]=v
        return values
    return {}
def valid(atom,values):
    if not isinstance(values,dict) or not values:return False
    if atom in PATHI:
        return set(values)<=set(PATHI_FIELDS) and all(type(v) in (int,float) and number(v) in (0,1) for v in values.values()) and sum(v==1 for v in values.values())>=PATHI[atom]
    if atom in CONF:
        return len(values)==1 and set(values)<=set(CONF_FIELDS) and all(text_value(v) is not None for v in values.values())
    if atom==UNDER:
        ms=set(values)&set(MARGINS)
        return len(ms)==1 and set(values)<=set(MARGINS+SCORES) and all(type(v) in (int,float) and number(v) is not None for v in values.values()) and values[next(iter(ms))]<0 and (values.get(SCORES[0],-1)>=2 or values.get(SCORES[1],-1)>=1)
    return False
