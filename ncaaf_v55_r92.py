"""Reviewed R92 live numeric input contracts and CF1 negative-only chronology proof.
No historical certification, rule changes, new directional source or betting authority.
"""
from collections import defaultdict
from datetime import datetime,timezone
import math
# Each tuple contains exact frozen nfirst alternatives, in the original order.
# Numeric-only contracts: aggregates and categorical conference fields remain held.
FIELDS={
 'CFBD_RECRUIT_RANK_ADV_20PLUS':(('CFBD_Matchup_Recruit_Rank_Adv',),),
 'CFBD_RECRUIT_POINTS_ADV_40PLUS':(('CFBD_Matchup_Recruit_Adv',),),
 'CFBD_TALENT_TOP25':(('CFBD_Talent_Rank',),),
 'CFBD_TALENT_RANK_ADV_20PLUS':(('CFBD_Matchup_Talent_Rank_Adv',),),
 'CFBD_TALENT_POINTS_DISADV_100PLUS':(('CFBD_Matchup_Talent_Adv',),),
 'CFBD_PRIORYEAR_SRS_ADV_5PLUS':(('CFBD_Matchup_PriorYear_SRS_Adv',),),
 'CFBD_PRIORYEAR_FPI_ADV_5PLUS':(('CFBD_Matchup_PriorYear_FPI_Adv',),),
 'CFBD_PRIORYEAR_SP_ADV_5PLUS':(('CFBD_Matchup_PriorYear_SP_Adv',),),
 'CFBD_PRIOR_USAGE_RETURN_70PLUS':(('CFBD_Prior_Usage_Return_Pct',),),
 'SU_WIN_STREAK_2':(('Current_Win_Streak_Prior','Core_Win_Streak_Prior'),),
 'ATS_WIN_STREAK_2':(('ATS_Win_Streak_Prior',),),
 'OPP_TRAVEL_EASTWARD':(('Opp_Travel_Eastward',),),
 'OPP_TRAVEL_WESTWARD':(('Opp_Travel_Westward',),),
 'OPP_CROSSES_2_TZ_PLUS':(('Opp_Time_Zones_Crossed',),),
 'TEAM_TRAVEL_ADV_500_PLUS':(('Team_Travel_Miles','Travel_Miles'),('Opp_Travel_Miles','Opponent_Travel_Miles')),
 'TEAM_OPPADJ_NETYPP_ADV_075':(('Team_Deep_Game_Count_Prior','Team_Game_Number_Prior'),('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Team_CTX_OppAdj_NetYPP',),('Opp_CTX_OppAdj_NetYPP',)),
 'OPP_RECENT3_NET_YPP_UP_075':(('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Opp_CTX_Recent3_Net_YPP',),('Opp_CTX_Season_Net_YPP',)),
 'OPP_RECENT3_NET_YPP_DOWN_075':(('Opp_Deep_Game_Count_Prior','Opp_Game_Number_Prior'),('Opp_CTX_Recent3_Net_YPP',),('Opp_CTX_Season_Net_YPP',)),
 'TEAM_OFF_RESULT_UNDERPERFORMANCE':(('Pregame_Prev_SU_Margin','Prev_SU_Margin','Context_Prev_SU_Margin'),('Team_RQ_Prev_Deceptive_Loss_Score',),('Team_RQ_Prev_Loss_Adversity_Score',)),
 'EXPERT_PATHI_FB_CROSSED_KEY_AWAY_FROM_TEAM_ROAD_SIDE':(('Pathi_FB_Crossed_Key_Away_From_Team__ROAD_SIDE',),),
 'META_PT_KEEPER_TEAM_2PLUS':(('_V212_PT_KEEPER_EDGE_POINTS',),),
}
for atom,slug in {'PTIDX_LINEKERNS_TEAM_2PLUS':'LINEKERNS','PTIDX_LINEPFZ_TEAM_2PLUS':'LINEPFZ','PTIDX_LINECONG_TEAM_2PLUS':'LINECONG','PTIDX_LINEDWIG_OPP_2PLUS':'LINEDWIG','PTIDX_LINEFEI_OPP_2PLUS':'LINEFEI'}.items():
 FIELDS[atom]=((f'_V218_PTIDX_{slug}_EDGE_POINTS',),)
def number(v):
 try:
  x=float(v);return x if math.isfinite(x) else None
 except (ValueError,TypeError):return None
def fields(atom,row,default=()):
 if atom not in FIELDS:return default
 return tuple(next((k for k in group if number(row.get(k)) is not None),group[0]) for group in FIELDS[atom])
def stamp(v):
 try:
  d=datetime.fromisoformat(str(v).replace('Z','+00:00'));return d.astimezone(timezone.utc) if d.tzinfo else None
 except (ValueError,TypeError):return None
def cf1_negative(rows,*,season,game,home,away,kickoff,side,at,key):
 """Prove CF1 cannot be week 2 by >=2 uniquely completed same-season games.
 Do not infer full counts, home venue, or true predicate from partial history.
 Require canonical target match and source retrieval before decision/kickoff.
 """
 at,kickoff=stamp(at),stamp(kickoff);home,away=key(home),key(away)
 if not at or not kickoff or not at<kickoff or side not in ('HOME','AWAY') or not home or home==away:return None
 target=set();priors=defaultdict(set)
 team=home if side=='HOME' else away
 for r in rows:
  y=number(r.get('season'));g=str(r.get('game_id') or '');start=stamp(r.get('kickoff'));seen=stamp(r.get('observed'))
  h,a=key(r.get('home')),key(r.get('away'))
  if y!=season or not g or not start or not seen or seen>at or not h or not a or h==a:continue
  if g==str(game):
   target.add((start,h,a));continue
  if r.get('api_completed') is not True or not start<seen<=at or team not in (h,a):continue
  hp,ap=number(r.get('home_points')),number(r.get('away_points'))
  if hp is None or ap is None or min(hp,ap)<0:continue
  priors[g].add((start,h,a,hp,ap))
 if target!={(kickoff,home,away)}:return None
 by_start=defaultdict(list)
 for g,v in priors.items():
  if len(v)==1:by_start[next(iter(v))[0]].append(g)
 good=sorted(gs[0] for gs in by_start.values() if len(gs)==1)
 if len(good)<2:return None
 return {'basis':'CFBD_ARCHIVED_COMPLETED_PRIOR_GAMES_LOWER_BOUND','season':season,'canonical_game':str(game),'side':side,'team':team,'prior_count_lower_bound':len(good),'prior_game_ids':good,'predicate':'CF1_REQUIRES_EXACTLY_ONE_PRIOR_GAME','authority':0}
