import json,os
from core import similar

def query(p,t,s,kind='players',team=None,position=None,max_salary=None,max_age=None,metric='Gap',ascending=False,player=None,limit=10,cheaper=False):
 if kind=='models': return s.to_dict('records')
 if kind=='similar':
  matches=p[p.Player.str.contains(player or '',case=False,regex=False)];
  if len(matches)!=1: return {'matches':matches.Player.head(20).tolist(),'message':'Specify unique player name'}
  d=similar(p,matches.Player_ID.iloc[0],cheaper)
 elif kind=='teams':
  d=t.copy(); d=d[d.Team_ID.isin(team.split(','))] if team else d; allowed=['Team','Team_ID','Payroll','W','Win_Pct','NRtg','Top3','Cost_per_win']; metric=metric if metric in allowed else 'Cost_per_win'; return d.sort_values(metric,ascending=ascending)[allowed].head(min(30,max(1,limit))).to_dict('records')
 else:
  d=p.copy(); d=d[d.Final_Team.isin(team.split(','))] if team else d; d=d[d.Position.str.contains(position,case=False,regex=False)] if position else d; d=d[d.Salary_Millions<=max_salary] if max_salary is not None else d; d=d[d.Age<=max_age] if max_age is not None else d; d=d[d.Player.str.contains(player,case=False,regex=False)] if player else d
 allowed=['Player','Final_Team','Position','Age','Salary_Millions','PTS','AST','TRB','STL','BLK','PER','DBPM','WS','Predicted','Gap','Gap_Pct','Distance']; allowed=[k for k in allowed if k in d]; metric=metric if metric in allowed else 'Gap'; return d.sort_values(metric,ascending=ascending)[allowed].head(min(30,max(1,limit))).to_dict('records')
def assistant(p,t,s,st):
 from groq import Groq
 st.caption('Ask about 2024–25 players, teams, salary benchmarks or model results. All calculations use predefined Python functions.')
 try: key=st.secrets.get('GROQ_API_KEY',os.getenv('GROQ_API_KEY'))
 except Exception: key=os.getenv('GROQ_API_KEY')
 if not key: st.info('Configure GROQ_API_KEY in secrets to enable this page. Other pages work without it.'); return
 client=Groq(api_key=key); model=st.text_input('Groq model ID',value=os.getenv('GROQ_MODEL','')); 
 if not model:
  if st.button('List available models'):
   try: st.write([x.id for x in client.models.list().data])
   except Exception as e: st.error(type(e).__name__)
  return
 props={k:{'type':v} for k,v in {'kind':'string','team':'string','position':'string','max_salary':'number','max_age':'number','metric':'string','ascending':'boolean','player':'string','limit':'integer','cheaper':'boolean'}.items()}; props['kind']['enum']=['players','teams','similar','models','roster']; tool={'type':'function','function':{'name':'query_data','description':'Retrieve ranked player/team records, similar players, model scores or current roster scenario. team is comma-separated NBA codes; salary in millions. Player metrics: Gap, Gap_Pct, Salary_Millions, PTS, AST, TRB, STL, BLK, PER, DBPM, WS. Team metrics: Payroll, W, Win_Pct, NRtg, Top3, Cost_per_win.','parameters':{'type':'object','properties':props,'required':['kind'],'additionalProperties':False}}}
 history=st.session_state.setdefault('chat_history',[])
 if st.button('Clear conversation'): history.clear()
 for m in history:
  with st.chat_message(m['role']): st.write(m['content'])
 prompt=st.chat_input('Which undervalued centers earn less than $15M?')
 if not prompt:return
 history.append({'role':'user','content':prompt}); st.chat_message('user').write(prompt)
 messages=[{'role':'system','content':'You are CourtValue, retrospective 2024–25 analyst. Use query_data for every factual numeric answer. Do not invent values or perform arithmetic yourself. Explain filters, model limitations, represented salaries not official payroll. If unavailable say so. No current-season claims.'}]+history[-12:]
 try:
  for _ in range(5):
   msg=client.chat.completions.create(model=model,messages=messages,tools=[tool],temperature=.1).choices[0].message
   if not msg.tool_calls:
    answer=msg.content or 'No answer returned.'; history.append({'role':'assistant','content':answer}); st.chat_message('assistant').write(answer); return
   messages.append(msg.model_dump(exclude_none=True))
   for call in msg.tool_calls:
    args=json.loads(call.function.arguments); result=st.session_state.get('roster_summary','No roster simulation yet') if args.get('kind')=='roster' else query(p,t,s,**args); payload=json.dumps(result,default=str); messages.append({'role':'tool','tool_call_id':call.id,'content':payload});
    with st.expander('Retrieved data'): st.write(args); st.write(result)
  st.warning('Tool call limit reached.')
 except Exception as e: st.error('Groq request failed: '+type(e).__name__+'. Check model support, API key, connection and rate limits.')
