import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.neighbors import NearestNeighbors
TRAD='Age G GS MP PTS TRB AST STL BLK TOV FGA 3PA FT% eFG% Total_Minutes'.split()
ADV='PER TS% 3PAr FTr ORB% DRB% AST% STL% BLK% TOV% USG% WS WS/48 OBPM DBPM VORP'.split()
SIM='Age G MP PTS TRB AST TS% PER'.split()
MODELS={'Linear':LinearRegression,'Ridge':Ridge,'LASSO':Lasso,'Random Forest':RandomForestRegressor}
def validate(p,t):
 assert p.Player_ID.is_unique and t.Team_ID.is_unique and len(t)==30
 assert p.Final_Team.isin(t.Team_ID).all() and p.Salary.gt(0).all() and p.Total_Minutes.notna().all()
 assert p.Season.eq('2024-25').all() and t.Season.eq('2024-25').all()
def pipeline(features,name,log=False):
 nums=[x for x in features if x!='Position']; prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Position'])])
 model={'Linear':LinearRegression(),'Ridge':Ridge(alpha=10),'LASSO':Lasso(alpha=.1,max_iter=20000),'Random Forest':RandomForestRegressor(n_estimators=100,min_samples_leaf=4,random_state=42,n_jobs=1)}[name]
 if log and name=='LASSO': model.set_params(alpha=.01)
 pipe=make_pipeline(prep,model)
 return TransformedTargetRegressor(regressor=pipe,func=np.log1p,inverse_func=np.expm1) if log else pipe

def train(p,minutes=500,group='Both',log=False):
 f=(TRAD if group=='Traditional' else ADV if group=='Advanced' else TRAD+ADV)+['Position']; f=[x for x in f if x in p and p[x].notna().any()]
 d=p.loc[p.Total_Minutes>=minutes].copy(); X=d[f]; y=d.Salary/1e6
 if len(d)<30: raise ValueError('At least 30 eligible players required')
 folds=list(KFold(5,shuffle=True,random_state=42).split(X)); scores=[]; preds={}; models={}
 for name in MODELS:
  m=pipeline(f,name,log); pred=np.maximum(0,cross_val_predict(m,X,y,cv=folds)); preds[name]=pred; models[name]=m.fit(X,y)
  scores.append(dict(Model=name,R2=r2_score(y,pred),MAE=mean_absolute_error(y,pred),RMSE=mean_squared_error(y,pred)**.5,Fold_SD=np.std([mean_absolute_error(y.iloc[b],pred[b]) for a,b in folds])))
 # Nested selection: choose model on inner folds, predict outer held-out rows.
 nested=np.zeros(len(d)); choices=[]
 for a,b in folds:
  inner=KFold(4,shuffle=True,random_state=42); candidates=[]
  for name in MODELS:
   m=pipeline(f,name,log); q=np.maximum(0,cross_val_predict(m,X.iloc[a],y.iloc[a],cv=inner)); candidates.append((mean_absolute_error(y.iloc[a],q),name))
  name=min(candidates)[1]; choices.append(name); nested[b]=np.maximum(0,pipeline(f,name,log).fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b]))
 d['Predicted']=nested; d['Gap']=nested-y; d['Gap_Pct']=100*d.Gap/y
 scores.append(dict(Model='Nested selection',R2=r2_score(y,nested),MAE=mean_absolute_error(y,nested),RMSE=mean_squared_error(y,nested)**.5,Fold_SD=np.std([mean_absolute_error(y.iloc[b],nested[b]) for a,b in folds])))
 return d,pd.DataFrame(scores),preds,models,f,choices

def roster_stats(p,t):
 a=p.groupby('Final_Team').Salary_Millions.agg(Payroll='sum',Players='size',Average='mean',Median='median').reset_index(); a['Top3']=p.groupby('Final_Team').Salary_Millions.apply(lambda x:100*x.nlargest(3).sum()/x.sum()).reindex(a.Final_Team).values
 a=t.merge(a,left_on='Team_ID',right_on='Final_Team',how='left'); a['Cost_per_win']=a.Payroll/a.W.replace(0,np.nan); return a

def similar(p,player,cheaper=False):
 f=[x for x in ['PTS','TRB','AST','STL','BLK','TS%','PER','MP','BPM'] if x in p]; z=make_pipeline(SimpleImputer(strategy='median'),StandardScaler()).fit_transform(p[f]); i=np.flatnonzero(p.Player_ID.eq(player))[0]; d=p.copy(); d['Distance']=np.linalg.norm(z-z[i],axis=1); d=d[d.Player_ID!=player]; return d[d.Salary<p.iloc[i].Salary].nsmallest(10,'Distance') if cheaper else d.nsmallest(10,'Distance')
