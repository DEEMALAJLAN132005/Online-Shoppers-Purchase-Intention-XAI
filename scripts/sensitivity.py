import zipfile, pandas as pd, numpy as np, json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier,VotingClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score, average_precision_score
from pathlib import Path
df=pd.read_csv(Path(__file__).resolve().parents[1]/'dataset/online_shoppers_intention.csv'); X=df.drop(columns='Revenue'); y=df.Revenue.astype(int)
a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
h1=pd.util.hash_pandas_object(a,index=False); h2=pd.util.hash_pandas_object(b,index=False)
print('Duplicate predictor rows:', X.duplicated().sum(), 'test rows matching training predictors:',h2.isin(h1).sum(),flush=True)
print('Exact full-row overlap:',pd.util.hash_pandas_object(df.loc[b.index],index=False).isin(pd.util.hash_pandas_object(df.loc[a.index],index=False)).sum(),flush=True)
cat=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType']; num=[i for i in X if i not in cat+['Weekend']]
def make(drop):
 p=ColumnTransformer([('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),[i for i in num if i not in drop]),('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat),('weekend','passthrough',['Weekend'])],sparse_threshold=0)
 return Pipeline([('preprocess',p),('model',VotingClassifier([('extra',ExtraTreesClassifier(random_state=42,n_jobs=1,n_estimators=200,max_features=.5,min_samples_leaf=2,class_weight='balanced')),('hist',HistGradientBoostingClassifier(random_state=42,learning_rate=.05,max_iter=100,max_leaf_nodes=15,l2_regularization=0))],voting='soft',weights=[1,1],n_jobs=1))])
rows=[]
for drop in [[], ['PageValues']]:
 m=make(drop); scores=cross_val_score(m,a,c,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='f1',n_jobs=1); m.fit(a,c); pred=m.predict(b); prob=m.predict_proba(b)[:,1]; r=dict(excluded=str(drop),cv_f1=scores.mean(),cv_sd=scores.std(),accuracy=accuracy_score(d,pred),precision=precision_score(d,pred),recall=recall_score(d,pred),f1=f1_score(d,pred),auc=roc_auc_score(d,prob),ap=average_precision_score(d,prob)); rows.append(r); print(r,flush=True); pd.DataFrame(rows).to_csv(Path(__file__).resolve().parents[1]/'results/sensitivity_recomputed.csv',index=False)
