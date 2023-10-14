#######################################################################
#                  For Speed Save Every Image as pickle               #
#######################################################################

import glob
import joblib
import pandas as pd
from tqdm import tqdm

#If more than one train file
# files = glob.glob("/train_*.parquet")
# for file in files:
#    x_train = pd.read_parquet(f)

x_train = pd.read_csv("train_folds.csv")
image_ids = x_train.image_id.values #returns an array of image_ids
images_only = x_train.drop(['image_id','label', 'kfold'], axis=1).values
for idx, img_id in tqdm(enumerate(image_ids), total=len(image_ids)):
    joblib.dump(images_only[idx, :], f"images\{img_id}.pkl")
