###################################################################################################################################################
#                                                      Lag features                                                                               #
###################################################################################################################################################

#Get all time_series
groupby_dict = xtrain.groupby(['country', 'store', 'product'])
import gc

train['lag2'] = np.NaN
for key, value in groupby_dict:
    #print(key)
    #print(value)
    
    single_time_series_df = train.loc[(train['country'] == key[0]) & (train['store'] == key[1]) & (train['product'] == key[2])][['date', 'num_sold']]
    single_time_series_df.set_index('date', inplace=True)

    #create a dictionary, with dates as key and the target as values
    single_time_series_dict = single_time_series_df['target'].to_dict()

    #single_time_series_df.index - pd.Timedelta('731 days') # 2021-01-01 -> 2019-01-01

    lag2 = list((single_time_series_df.index - pd.Timedelta('731 days')).map(single_time_series_dict))
    #lag3 = (single_time_series_df.index - pd.Timedelta('1095 days')).map(single_time_series_dict)
    
    #update
    train.loc[(train['country'] == key[0]) & (train['store'] == key[1]) & (train['product'] == key[2]), 'lag2'] = lag2
    
    del single_time_series_df
    del single_time_series_dict
    del lag2
    gc.collect()

train.head()
    
