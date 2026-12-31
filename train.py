from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
X,y=fetch_california_housing(return_X_y=True,as_frame=True)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
model=make_pipeline(SimpleImputer(),RandomForestRegressor(n_estimators=80,max_depth=12,random_state=42,n_jobs=-1))
model.fit(Xtr,ytr);pred=model.predict(Xte)
print('MAE (target units):',round(mean_absolute_error(yte,pred),3));print('R2:',round(r2_score(yte,pred),3))
print('Sample prediction:',round(float(model.predict(Xte.iloc[[0]])[0]),3))
