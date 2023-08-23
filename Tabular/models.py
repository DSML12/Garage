from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMClassifier, LGBMRegressor


def model(data, type, num_of_folds):
  valid_predictions = {}
  test_predictions = []
  
  for i in range(num_of_folds):
     xtrain = data.loc[data.kfold != i].drop(['target', 'id', 'kfold'], axis=1)
     valid_ids = data.loc[data.kfold == i][['id']]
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
    yvalidpred = LGBM_model.predict(xvalid)
    ytestpred = LGBM_model.predict(xtest)

    valid_ids['pred'] = yvalidpred
    valid_ids.set_index('image_id', inplace =True)
    valid_prediction = valid_ids['pred'].to_dict()
    valid_predictions.update(valid_prediction)
    test_predictions.append(ytestpred)  
  
  test_predictions = np.mean(np.stack(test_predictions), axis=0)
  return test_predictions, valid_predictions

test_predictions, valid_predictions = model(data = pd.read_csv("train.csv"), type='catboost', num_of_folds=5)
