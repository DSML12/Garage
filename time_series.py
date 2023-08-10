#######################################################################################################################
#                                                Time Series Split                                                    #
#######################################################################################################################

from sklearn.model_selection import TimeSeriesSplit
#gap in the smallest steps in train, eg. day/hour
tss = TimeSeriesSplit(gap=365, n_splits=3, test_size=365)

#Convert date column to date_time
train.date = pd.to_datetime(train['date'], format='%m%d%Y %H:%M:%S')
test.date = pd.to_datetime(test['date'], format='%m%d%Y %H:%M:%S')

#For multiple time series, date columns is repreted so.
# create a date dataframe using unique values of train['date']
date_df = pd.DataFrame(train.date.unique())
date_df = date_df.rename(columns={0: 'date'})

for i, (xtrain_index, xvalid_index) in enumerate(tss.split(date_df)):
    #print(f"Fold {i}:")
    #print(f"  Train: index={xtrain_index}")
    #print(f"  Test:  index={xvalid_index}")
    xtrain_start_date = date_df.iloc[xtrain_index]['date'].values[0]
    xtrain_end_date = date_df.iloc[xtrain_index]['date'].values[-1]
    xvalid_start_date = date_df.iloc[xvalid_index]['date'].values[0]
    xvalid_end_date = date_df.iloc[xvalid_index]['date'].values[-1]
    
    xtrain = train.loc[train['date'] <= xtrain_end_date]
    xvalid = train.loc[(train['date'] >= xvalid_start_date) & (train['date'] <= xvalid_end_date)]

