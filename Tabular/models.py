from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMClassifier, LGBMRegressor

data = pd.read_csv("train.csv")

def model(type, num_of_folds):
  valid_predictions = {}
  test_predictions = []
  
  for i in range(num_of_folds):
     xtrain = data.loc[data.kfold != i].drop(['target', 'id'], axis=1)
     valid_ids = data.loc[data.kfold == i]['id']
     xvalid = data.loc[data.kfold == i].drop(['target', 'id'], axis=1)
      
     ytrain = data.loc[data.kfold != i]['target']
     yvalid = data.loc[data.kfold == i]['target']

     if type == "CatBoost":
        cat_model = CatBoostClassifier()
        cat_model.fit(xtrain, ytrain, eval_set= (xvalid, yvalid))
        yvalidpred = cat_model.predict(xvalid)
        ytestpred = cat_model.predict(xtest)
        valid_ids 
        test_predictions.append(ytestpred)
       
    elif type == "XGBBoost":
        xgb_model = XGBClassifier()
        xgb_model.fit(xtrain, ytrain, eval_set= (xvalid, yvalid))
        yvalidpred = xgb_model.predict(xvalid)
        ytestpred = xgb_model.predict(xtest)
        test_predictions.append(ytestpred)

    elif type == "LGBM":
        LGBM_model = LGBMClassifier()
        LGBM_model.fit(xtrain, ytrain, eval_set= (xvalid, yvalid))
        yvalidpred = LGBM_model.predict(xvalid)
        ytestpred = LGBM_model.predict(xtest)
        test_predictions.append(ytestpred)
  
  test_predictions = np.mean(np.stack(test_predictions), axis=0)
