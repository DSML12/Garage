from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMClassifier, LGBMRegressor


def model(data, type, num_of_folds):
  valid_predictions = {}
  test_predictions = []
  scores = []
  for i in range(num_of_folds):
     xtrain = data.loc[data.kfold != i].drop(['target', 'id', 'kfold'], axis=1)
     valid_ids = data.loc[data.kfold == i]['id'].values.tolist()
     xvalid = data.loc[data.kfold == i].drop(['target', 'id', 'kfold'], axis=1)
      
     ytrain = data.loc[data.kfold != i]['target']
     yvalid = data.loc[data.kfold == i]['target']

     if type == "catboost":
        model = CatBoostClassifier()
        
    elif type == "xgbboost":
        model = XGBClassifier()

    elif type == "lgbm":
        model = LGBMClassifier()

    model.fit(xtrain, ytrain, eval_set= (xvalid, yvalid))
    ytestpred = LGBM_model.predict(xvalid)
    ytestpred = LGBM_model.predict(xtest)
    score = loss(ytestpred, yvalid)

    valid_predictions.update(dict(zip(valid_ids, yvalidpred)))
    test_predictions.append(ytestpred)  
  
  test_predictions = np.mean(np.stack(test_predictions), axis=0)
  return test_predictions, valid_predictions

test_predictions, valid_predictions = model(data = pd.read_csv("train.csv"), type='catboost', num_of_folds=5)
valid_predictions1 = pd.DataFrame.from_dict(valid_predictions, orient="index").reset_index()
