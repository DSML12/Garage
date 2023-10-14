from tensorflow import keras
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold

##############################################################
#          For multilabel classification problems            #
##############################################################
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold


if __name__ == '__main__':
  (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

  #Reshape 
  X_train_reshaped = x_train.reshape(x_train.shape[0],x_train.shape[2]*x_train.shape[1])
  X_test_reshaped = x_test.reshape(x_test.shape[0],x_test.shape[2]*x_test.shape[1])

  #Convert to DataFrame
  x_train = pd.DataFrame(X_train_reshaped).reset_index(drop=True)
  x_test = pd.DataFrame(X_test_reshaped).reset_index(drop=True)

  #Add y_train back to x_train 
  x_train['label'] = y_train

  #Now add a Column called kfold
  x_train['kfold'] = -1

  #Add image IDs 
  x_train['image_id'] = [f"Train_{i}" for i in range(60000)]

  #KFold, StratifiedKFold, MultiLabelStratifiedKFold
  skf = StratifiedKFold(n_splits=5, shuffle=True)

  #mskf = MultilabelStratifiedKFold(n_splits=5, shuffle=True)

  for fold, (train_idx, valid_idx) in enumerate(skf.split(x_train, x_train['label'])):
    x_train.loc[valid_idx, 'kfold'] = fold

  
  print(x_train.kfold.value_counts())
  x_train.to_csv("train_folds.csv", index=False)
                
  

  
