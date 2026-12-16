import os,json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from core import *
st.set_page_config(page_title='CourtValue',layout='wide',page_icon='🏀')
st.markdown("""<style>
.stApp {background:#0F172A;color:#F8FAFC;}
[data-testid="stSidebar"] {background:#111C30;border-right:1px solid #334155;}
.st-key-cv_navigation [role="radiogroup"] {display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid #334155;padding-bottom:10px;}
.st-key-cv_navigation [role="radiogroup"] label {padding:10px 12px;border-radius:8px;background:#1E293B;cursor:pointer;}
.st-key-cv_navigation [role="radiogroup"] label > div:first-child {display:none;}
.st-key-cv_navigation [role="radiogroup"] label:has(input:checked) {background:#26354B;box-shadow:inset 0 -3px #F59E0B;}
.st-key-cv_navigation [role="radiogroup"] label:has(input:focus-visible) {outline:2px solid #F59E0B;}
.block-container {max-width:1500px;padding-top:2.5rem;padding-bottom:3rem;}
[data-testid="stMetric"] {background:#1E293B;border:1px solid #334155;border-top:3px solid #F59E0B;border-radius:12px;padding:16px;}
[data-testid="stMetricLabel"] {color:#94A3B8;}
[data-testid="stPlotlyChart"] {background:#1E293B;border:1px solid #334155;border-radius:12px;padding:8px;}
[data-testid="stDataFrame"] {border:1px solid #334155;border-radius:10px;overflow:hidden;}
h1,h2,h3 {letter-spacing:-.025em;}
.cv-brand {font-size:30px;font-weight:850;letter-spacing:-1.5px;color:#F8FAFC;}
.cv-brand span {color:#F59E0B;}
.cv-kicker {font-size:10px;letter-spacing:1.6px;color:#94A3B8;margin-bottom:20px;}

.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:#0F172A;color:#F8FAFC;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label,.stApp li,[data-testid="stMetricValue"],[data-testid="stMetricLabel"] {color:#F8FAFC !important;}
[data-testid="stCaptionContainer"] p,.cv-kicker {color:#CBD5E1 !important;}
[data-baseweb="select"] > div,[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"], [data-baseweb="popover"], [role="listbox"], [role="option"] {background-color:#1E293B !important;color:#F8FAFC !important;}
input,textarea,[role="option"] span,[data-baseweb="select"] span {color:#F8FAFC !important;}
input::placeholder,textarea::placeholder {color:#CBD5E1 !important;}
.stButton button,.stDownloadButton button {background:#1E293B;color:#F8FAFC;border:1px solid #64748B;}
.stApp a {color:#93C5FD;}
[data-testid="stSidebar"] {color:#F8FAFC;}

[data-testid="stChatMessage"] {background:#1E293B !important;color:#F8FAFC !important;border:1px solid #334155;border-radius:12px;}
[data-testid="stChatMessage"] :is(p,li,span,h1,h2,h3,h4,code,pre,td,th) {color:#F8FAFC !important;}
[data-testid="stChatMessage"] :is(pre,code,table) {background:#0F172A !important;}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea, [data-testid="stChatInput"] [data-baseweb="textarea"] {background:#1E293B !important;color:#F8FAFC !important;}
[data-testid="stChatInput"] button {background:#334155 !important;color:#F8FAFC !important;}
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {background:#0F172A !important;}
[data-testid="stChatInput"] textarea::placeholder {color:#CBD5E1 !important;}
</style>""",unsafe_allow_html=True)
px.defaults.color_discrete_sequence=['#3B82F6','#F59E0B','#22C55E','#A78BFA','#38BDF8','#F472B6']
ROOT=Path(__file__).parent
@st.cache_data
def load():
 p=pd.read_csv(ROOT/'data/players_clean.csv'); t=pd.read_csv(ROOT/'data/teams_clean.csv'); validate(p,t); return p,t
@st.cache_resource(show_spinner='Training salary models…')
def fit(p,m,g,l): return train(p,m,g,l)
p,t=load(); teams=roster_stats(p,t)
st.markdown('<div class="cv-brand">COURT<span>VALUE</span></div><div class="cv-kicker">NBA FRONT OFFICE ANALYTICS<br>2024–25 REGULAR SEASON</div>',unsafe_allow_html=True)
page=st.radio('Navigation',['League Overview','Team Analyzer','Player Explorer','Contract Valuation','Predictive Modeling Lab','Roster Simulator','GM Assistant'],horizontal=True,label_visibility='collapsed',key='cv_navigation')
with st.expander('Model settings', expanded=False):
 a,b,c=st.columns(3)
 minutes=a.slider('Model minimum total minutes',0,2000,500,100); group=b.selectbox('Model predictors',['Both','Traditional','Advanced']); log=c.checkbox('Log salary target')
try: v,scores,preds,models,features,choices=fit(p,minutes,group,log)
except Exception as e: st.error(str(e)); st.stop()
p=p.merge(v[['Player_ID','Predicted','Gap','Gap_Pct']],on='Player_ID',how='left',validate='one_to_one')
st.title(page); st.caption('2024–25 regular season | Salary figures in USD millions unless otherwise stated')
cols=['Player','Final_Team','Position','Age','Salary_Millions','PTS','PER','WS','Predicted','Gap','Gap_Pct']
def chart(fig):
 if not fig.layout.title.text:
  x=fig.layout.xaxis.title.text; y=fig.layout.yaxis.title.text
  if x and y: fig.update_layout(title=f'{y} by {x}')
 fig.update_layout(template='plotly_dark',paper_bgcolor='#1E293B',plot_bgcolor='#1E293B',font=dict(color='#F8FAFC',family='Arial',size=13),title_font=dict(color='#F8FAFC',size=18),margin=dict(l=35,r=25,t=55,b=45),legend=dict(bgcolor='rgba(0,0,0,0)'))
 fig.update_xaxes(gridcolor='#334155',zerolinecolor='#475569'); fig.update_yaxes(gridcolor='#334155',zerolinecolor='#475569')
 st.plotly_chart(fig,use_container_width=True,theme=None)
def table(d,c=cols): st.dataframe(d[[x for x in c if x in d]],hide_index=True,use_container_width=True)
def metrics(items):
 for c,(k,val) in zip(st.columns(len(items)),items): c.metric(k,val)
def money(x): return f'${x:,.2f}M'
def filters(d,key):
 a,b,c=st.columns(3); ts=a.multiselect('Team',sorted(p.Final_Team.unique()),key=key+'t'); ps=b.multiselect('Position',sorted(p.Position.unique()),key=key+'p'); age=c.slider('Age',18,45,(18,45),key=key+'a'); salary=st.slider('Salary ($M)',0.,60.,(0.,60.),key=key+'s'); mm=st.number_input('Minimum minutes',0,4000,0,key=key+'m'); return d[(d.Final_Team.isin(ts) if ts else True)&(d.Position.isin(ps) if ps else True)&d.Age.between(*age)&d.Salary_Millions.between(*salary)&(d.Total_Minutes>=mm)]
def scatter(d,x,y,hover='Player',color=None): chart(px.scatter(d,x=x,y=y,hover_name=hover,color=color))
def gapchart(d): chart(px.bar(d.sort_values('Gap'),x='Gap',y='Player',orientation='h',color=d.sort_values('Gap').Gap.gt(0).map({True:'Positive',False:'Negative'}),color_discrete_map={'Positive':'#22C55E','Negative':'#EF4444'}))
def actual(d):
 fig=px.scatter(d,x='Salary_Millions',y='Predicted',hover_name='Player'); hi=max(d.Salary_Millions.max(),d.Predicted.max()); fig.add_shape(type='line',x0=0,y0=0,x1=hi,y1=hi,line_dash='dash'); chart(fig)
if page=='League Overview':
 d=filters(p,'league');
 if d.empty: st.warning('No matching players'); st.stop()
 metrics([('Represented salary',money(d.Salary_Millions.sum())),('Mean',money(d.Salary_Millions.mean())),('Median',money(d.Salary_Millions.median())),('Players',len(d)),('Mean age',round(d.Age.mean(),1))]); st.write('Highest paid:',d.nlargest(1,'Salary').Player.iloc[0]); fig=px.histogram(d,x='Salary_Millions',nbins=30,log_y=st.checkbox('Log frequency')); fig.add_vline(x=d.Salary_Millions.mean(),line_color='orange'); fig.add_vline(x=d.Salary_Millions.median(),line_dash='dash'); chart(fig); chart(px.box(d,x='Position',y='Salary_Millions')); scatter(d,st.selectbox('Performance metric',TRAD+ADV),'Salary_Millions'); f=TRAD if st.radio('Correlation features',['Traditional','Advanced'],horizontal=True)=='Traditional' else ADV; chart(px.imshow(d[['Salary_Millions']+f].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r')); chart(px.box(d,x='Age',y='Salary_Millions')); table(d.nlargest(15,'Salary')); st.write(f'The mean-to-median salary ratio is {d.Salary_Millions.mean()/d.Salary_Millions.median():.2f}; this reflects the selected sample’s compensation distribution.')
elif page=='Team Analyzer':
 st.info('Estimated represented end-of-season roster salaries, not official payroll or actual expenses. Coverage may omit contracted players.')
 a,b=st.tabs(['Individual team','League comparison'])
 with a:
  team=st.selectbox('Franchise',teams.Team_ID,format_func=lambda x:teams.set_index('Team_ID').loc[x,'Team']); r=teams.set_index('Team_ID').loc[team]; d=p[p.Final_Team==team]; metrics([('Roster salary',money(r.Payroll)),('Players',len(d)),('Wins',int(r.W)),('Win %',f'{r.Win_Pct:.1%}'),('Net rating',r.NRtg)]); metrics([('Mean salary',money(r.Average)),('Median salary',money(r.Median)),('Salary per win',money(r.Cost_per_win)),('Top 3 share',f'{r.Top3:.1f}%')]); chart(px.treemap(d,path=['Position','Player'],values='Salary_Millions')); chart(px.bar(d.groupby('Position',as_index=False).Salary_Millions.sum(),x='Position',y='Salary_Millions')); chart(px.bar(d.dropna(subset=['Predicted']),y='Player',x=['Salary_Millions','Predicted'],barmode='group',orientation='h')); scatter(d,'Age','Salary_Millions'); top=d.Salary_Millions.nlargest(3); chart(px.pie(names=['Highest paid','Next two','Remaining'],values=[top.iloc[0],top.iloc[1:].sum(),d.Salary_Millions.sum()-top.sum()])); st.dataframe(pd.DataFrame({'Team':r[['ORtg','DRtg','NRtg','Win_Pct','Pace']],'League mean':teams[['ORtg','DRtg','NRtg','Win_Pct','Pace']].mean()})); table(d)
 with b:
  fig=px.scatter(teams,x='Payroll',y='Win_Pct',hover_name='Team',text='Team_ID'); fig.add_vline(x=teams.Payroll.mean()); fig.add_hline(y=teams.Win_Pct.mean()); chart(fig); scatter(teams,'Payroll','NRtg','Team'); chart(px.bar(teams.sort_values('Cost_per_win'),x='Team_ID',y='Cost_per_win')); scatter(teams,'Top3','Win_Pct','Team'); chart(px.box(p,x='Final_Team',y='Salary_Millions')); selected=st.multiselect('Compare franchises',teams.Team_ID,default=['BOS','OKC'],max_selections=2); st.dataframe(teams[teams.Team_ID.isin(selected)][['Team','Payroll','W','Win_Pct','NRtg','Top3','Cost_per_win']]); st.caption('Spending and winning associations do not establish causality.')
elif page=='Player Explorer':
 d=filters(p,'player'); name=st.text_input('Search player'); d=d[d.Player.str.contains(name,case=False,regex=False)]; d=d[d.G>=st.number_input('Minimum games',0,82,0)]; metric=st.selectbox('Additional metric',TRAD+ADV+['Gap']); lo=st.number_input('Minimum metric',value=float(p[metric].min())); d=d[d[metric]>=lo]; table(d); st.download_button('Download scouting results',d.to_csv(index=False),'scouting.csv');
 if d.empty: st.stop()
 ids=st.multiselect('Compare players',d.Player_ID,default=[d.Player_ID.iloc[0]],max_selections=3,format_func=lambda x:p.set_index('Player_ID').loc[x,'Player']); q=p[p.Player_ID.isin(ids)]; table(q,cols+TRAD+ADV); radar=['PTS','AST','TRB','STL','BLK','TS%','G']; fig=go.Figure(); ranks=p[radar].rank(pct=True)*100
 for i,r in q.iterrows(): fig.add_trace(go.Scatterpolar(r=ranks.loc[i].tolist()+[ranks.loc[i,radar[0]]],theta=radar+[radar[0]],name=r.Player,fill='toself'))
 chart(fig); st.caption('Percentiles rank players against all represented players; defensive box-score measures are imperfect proxies.'); x=st.selectbox('X axis',TRAD+ADV); y=st.selectbox('Y axis',['Salary_Millions']+TRAD+ADV); scatter(d,x,y)
 if ids:
  player=ids[0]; r=p.set_index('Player_ID').loc[player]; peers=p[p.Position==r.Position]; st.dataframe(pd.DataFrame({'League percentile':[(p[k]<=r[k]).mean()*100 for k in radar],'Position percentile':[(peers[k]<=r[k]).mean()*100 for k in radar]},index=radar)); table(similar(p,player,st.checkbox('Cheaper comparable players')),cols+['Distance'])
elif page=='Contract Valuation':
 d=filters(p.dropna(subset=['Gap']),'value'); st.caption('Positive gap = predicted minus actual salary. Nested out-of-fold estimates are retrospective statistical benchmarks, not market prices.');
 if d.empty: st.stop()
 rank=st.radio('Ranking',['Gap','Gap_Pct'],horizontal=True); a,b=st.columns(2)
 with a: st.subheader('Potentially undervalued'); table(d[d.Gap>0].nlargest(10,rank)); gapchart(d[d.Gap>0].nlargest(10,rank))
 with b: st.subheader('Potentially overvalued'); table(d[d.Gap<0].nsmallest(10,rank)); gapchart(d[d.Gap<0].nsmallest(10,rank))
 actual(d); chart(px.histogram(d,x='Gap')); d=d.assign(Age_Group=pd.cut(d.Age,[0,24,29,34,100]));
 for k in ['Position','Age_Group','Final_Team']: chart(px.box(d.assign(Age_Group=d.Age_Group.astype(str)),x=k,y='Gap'))
 table(d); st.download_button('Download acquisition shortlist',d[d.Gap>0].sort_values(rank,ascending=False).to_csv(index=False),'shortlist.csv'); st.caption('Low salaries inflate percentage gaps. Rookie and maximum contracts, injuries, contract timing and free agency restrictions are not modeled.')
elif page=='Predictive Modeling Lab':
 st.dataframe(scores); st.write(f'{len(v)} eligible players; {len(features)} raw predictors. Outer-fold model choices: {choices}'); chart(px.bar(scores,x='Model',y=['MAE','RMSE'],barmode='group')); chart(px.bar(scores,x='Model',y='MAE',error_y='Fold_SD')); name=st.selectbox('Inspect model',list(MODELS)); d=v.copy(); d['Predicted']=preds[name]; d['Residual']=d.Salary_Millions-d.Predicted; actual(d); chart(px.histogram(d,x='Residual')); scatter(d,'Predicted','Residual'); m=models[name].regressor_ if log else models[name]; estimator=m.steps[-1][1]; labels=m.steps[0][1].get_feature_names_out(); weights=estimator.feature_importances_ if hasattr(estimator,'feature_importances_') else estimator.coef_; chart(px.bar(x=weights,y=labels,orientation='h',labels={'x':'Importance / coefficient','y':'Predictor'})); st.caption('Coefficients are scaled numeric-feature effects in target units (log units if selected); importance is not causation. Nested selection row is the selection-aware evaluation.'); st.subheader('Hypothetical salary simulator'); inputs={}; a,b=st.columns(2)
 for i,k in enumerate(SIM):
  with (a if i%2==0 else b): inputs[k]=st.number_input(k,value=float(v[k].median()),key='sim'+k)
 inputs['Position']=st.selectbox('Position',sorted(p.Position.unique())); outside=[k for k in SIM if not v[k].min()<=inputs[k]<=v[k].max()];
 if outside: st.warning('Outside training range: '+', '.join(outside))
 sim=pipeline(SIM+['Position'],name,log).fit(v[SIM+['Position']],v.Salary_Millions); st.metric('Estimated salary',money(max(0,sim.predict(pd.DataFrame([inputs]))[0]))); st.caption('Separate reduced-feature model; hypothetical estimate, not a validated contract offer.')
elif page=='Roster Simulator':
 team=st.selectbox('Base team',teams.Team_ID); base=p[p.Final_Team==team]; budget=st.number_input('Hypothetical budget ($M)',1.,500.,140.588); key='roster'+team
 if st.button('Reset simulation'): st.session_state.pop(key+'r',None); st.session_state.pop(key+'a',None)
 fmt=lambda x:p.set_index('Player_ID').loc[x,'Player']; remove=st.multiselect('Remove players',base.Player_ID,key=key+'r',format_func=fmt); pool=filters(p[p.Final_Team!=team],'acq'); table(pool.sort_values('Gap',ascending=False).head(20)); add=st.multiselect('Add players',pool.Player_ID,key=key+'a',format_func=fmt); after=pd.concat([base[~base.Player_ID.isin(remove)],p[p.Player_ID.isin(add)]]); rows=[]
 for label,d in [('Before',base),('After',after)]:
  total=d.Salary_Millions.sum(); rows.append(dict(Scenario=label,Salary=total,Remaining=budget-total,Players=len(d),Age=d.Age.mean(),WS=d.WS.sum(min_count=1),Gap=d.Gap.sum(min_count=1),Eligible=d.Gap.notna().sum(),Top3=100*d.Salary_Millions.nlargest(3).sum()/total if total else 0))
 summary=pd.DataFrame(rows); st.dataframe(summary); st.progress(min(1,after.Salary_Millions.sum()/budget)); chart(px.bar(summary,x='Scenario',y='Salary')); chart(px.bar(pd.concat([base.assign(Scenario='Before'),after.assign(Scenario='After')]).groupby(['Scenario','Position'],as_index=False).size(),x='Position',y='size',color='Scenario',barmode='group')); table(after); st.session_state['roster_summary']=summary.to_dict('records'); st.caption('Soft cap reference only. No trade eligibility, matching, cap holds, tax, exceptions or apron rules. Existing salaries do not guarantee acquisition cost; aggregate WS is not a wins forecast.')
else:
 from chatbot import assistant
 assistant(p,teams,scores,st)
