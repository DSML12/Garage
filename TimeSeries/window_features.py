#due to a gap between train and test, window features must be applied on train, validation and test set separately.
import pandas as pd
import numpy as np
import gc

def window_features(data, lag_col_name, unit, single_timeseries):
    df = data.groupby(single_timeseries)[lag_col_name].rolling(unit).mean()
    print(df.head())
    df = df.droplevel(level=[i for i in range(len(single_timeseries))])
    data[str(unit)+"days_moving_average"] = df

    del df
    gc.collect()
    
    return data
