import csv
import datetime
import random
import joblib
import xgboost
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.svm import LinearSVR
import tensorflow.keras
from tensorflow.keras import layers
from geopy.geocoders import Nominatim
import openmeteo_requests
import requests
import requests_cache
from retry_requests import retry

ModelPerformanceFilePath = "ModelPerformance.csv"

#The Models
XGBoost = None
GRU = None
SVM = None
Meta = None

def DataFrameOperations():
    # merge dataset tables
    print("merging tables...")
    DataFrame = pd.read_csv("archive/ashrae-energy-prediction/train.csv")
    DataFrame = DataFrame.merge(pd.read_csv("archive/ashrae-energy-prediction/building_metadata.csv"), on='building_id',how='left')
    DataFrame = DataFrame.merge(pd.read_csv("archive/ashrae-energy-prediction/weather_train.csv"),on=['site_id', 'timestamp'], how='left')

    #find mean energy usage values across different building size bands (for forecasting).
    cutoffs = [0, 100, 1000, 5000, 10000, 25000, 50000, 10000000000]
    labels = ['0-100', '100-1000', '1000-5000', '5000-10000', '10000-25000', '25000-50000','50000+']
    DataFrame['SizeSortedMeans'] = pd.cut(DataFrame['square_feet'], bins=cutoffs, labels=labels)
    SizeSortedMeans = DataFrame.groupby('SizeSortedMeans')['meter_reading'].mean().to_dict()
    DataFrame = DataFrame.drop(columns=['SizeSortedMeans'])

    print("dropping unnecassery data...")
    #tried sampling only one building group, but this led to the model having weird predictions for other building types.
    #Dataset too big to reasonably train on everything, so instead take a sample of each building group to train on.
    #+drop site 0 because they don't record in KWH
    DataFrame = DataFrame[DataFrame['site_id'] != 0]
    BuildingSample = []
    sampled = []
    primaryUseArray = ['Education', 'Lodging/residential', 'Entertainment/public assembly', 'Public services', 'Office']
    for BuildingType in primaryUseArray:
        buildings = DataFrame[DataFrame['primary_use'] == BuildingType]['building_id'].unique()
        n = min(10, len(buildings))
        chosen = pd.Series(buildings).sample(n=n, random_state=42).tolist()
        BuildingSample.extend(chosen)

    DataFrame = DataFrame[DataFrame['building_id'].isin(BuildingSample)].copy()
    DataFrame = DataFrame.sort_values(['building_id', 'timestamp']).reset_index(drop=True)

    columns = ['cloud_coverage', 'dew_temperature', 'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction', 'wind_speed', 'air_temperature']
    for i in columns:
        DataFrame[i] = DataFrame[i].ffill().bfill()

    # metre types other than 0 aren't electricity.
    DataFrame = DataFrame[DataFrame['meter'] == 0]
    DataFrame = DataFrame.sort_values('timestamp').reset_index(drop=True)
    DataFrame = DataFrame.drop(columns=['site_id', 'meter'])
    # handle floors + year built. Lotta NAN'S here, so fill with the averages of their building types.
    print("handling NAN values for floors/year built...")
    for BuildingType in DataFrame['primary_use'].unique():
        mask = DataFrame['primary_use'] == BuildingType
        floorMedian = DataFrame.loc[mask, 'floor_count'].median()
        yearMedian = DataFrame.loc[mask, 'year_built'].median()
        if pd.isna(floorMedian):
            floorMedian = floorMedian
        if pd.isna(yearMedian):
            yearMedian = yearMedian
        DataFrame.loc[mask & DataFrame['floor_count'].isna(), 'floor_count'] = floorMedian
        DataFrame.loc[mask & DataFrame['year_built'].isna(), 'year_built'] = yearMedian

    # now, to handle the building types. Turn them all into their own columns, and make it a binary 1/0 if that building is that type.
    Types = DataFrame['primary_use'].unique()
    print("assigning building types...")
    for BuildingType in Types:
        DataFrame['primary_use_' + BuildingType] = (DataFrame['primary_use'] == BuildingType).astype(int)
    DataFrame = DataFrame.drop(columns=['primary_use'])
    return DataFrame, SizeSortedMeans

def preprocessDataset(DataFrame, window: int = 12):
    print("Preprocessing...\n=====================================")

    #add in hours and month columns. dates already exist, but trying to see if the AI will see more of a connection if it's made explicit.
    print("timestamp cyclical encoding and extra columns making...")
    DataFrame['timestamp'] = pd.to_datetime(DataFrame['timestamp'])
    DataFrame['Hour'] = DataFrame['timestamp'].dt.hour
    DataFrame['Month'] = DataFrame['timestamp'].dt.month
    DataFrame['MonthSin'] = np.sin(2 * np.pi * DataFrame['Month'] / 12)
    DataFrame['MonthCos'] = np.cos(2 * np.pi * DataFrame['Month'] / 12)
    DataFrame = DataFrame.drop(columns=['Month'])
    #cyclical encoding (map onto circle) better represents the day cycles.
    DataFrame['HourSin'] = np.sin(2 * np.pi * DataFrame['Hour'] / 24)
    DataFrame['HourCos'] = np.cos(2 * np.pi * DataFrame['Hour'] / 24)
    DataFrame = DataFrame.drop(columns=['Hour'])

    # decision tree can't see the past like GRU can. solution? add columns with values shifted back by one.
    def shiftrow(ColumnName: str, df: pd.DataFrame) -> pd.DataFrame:
        shift = [1, 2, 12, 24, 168]
        for i in shift:
            ColName = f"{ColumnName}Shifted{i}"
            if 'building_id' in df.columns:
                #in the first round, group the data to the correct building or it's just confusing
                df[ColName] = df.groupby('building_id')[ColumnName].shift(i)
            else:
                df[ColName] = df[ColumnName].shift(i)
            df[ColName] = df[ColName].fillna(df[ColName].mean())
        return df

    # I was smoothing energy consumption for some reason. No wonder the model couldn't predict energy far beyond the mean.
    # I've removed it, but am adding in an 'energy trend' column so the AI gets a bit of a hand in predictions.
    DataFrame['EnergyTrend'] = DataFrame['meter_reading'].rolling(window=window, center=False, min_periods=1).mean()

    print("making shifted columns...")
    #DataFrame = shiftrow("air_temperature", DataFrame)
    #DataFrame = shiftrow("meter_reading", DataFrame)
    #DataFrame = shiftrow("EnergyTrend", DataFrame)
    DataFrame = DataFrame.drop(columns=['EnergyTrend'])


    #moved this after shifting rows, to see if that has an effect.
    print("smoothing columns...")
    ColumnsToSmooth = ['air_temperature']
    for col in ColumnsToSmooth:
        if col in DataFrame.columns:
            filled = DataFrame[col].bfill()
            # was reviewing for data leaks, and found one! center = True leaks data! changed to center = False.
            smoothed = filled.rolling(window=window, center=False, min_periods=1).mean()
            DataFrame[col] = smoothed.fillna(filled)

    print("more timestamp encoding and column making...")
    DataFrame['DayOfWeek'] = DataFrame['timestamp'].dt.day_name()
    daymap = {'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4, 'Friday': 5, 'Saturday': 6, 'Sunday': 7}
    DataFrame['DayOfWeek'] = pd.to_numeric(DataFrame['DayOfWeek'].replace(daymap), errors='coerce')
    #holding days like this is inferior to cyclically encoding them, now that I know what that is. Use this old code to help construct
    #the cyclical encoding, and then drop this redundant column.
    DataFrame['DaySin'] = np.sin(2 * np.pi * DataFrame['DayOfWeek'] / 7)
    DataFrame['DayCos'] = np.cos(2 * np.pi * DataFrame['DayOfWeek'] / 7)
    DataFrame = DataFrame.drop(columns=['DayOfWeek'])
    #also add + cyclycally encode the week.
    DataFrame['WeekOfYear'] = DataFrame['timestamp'].dt.isocalendar().week.astype(int)
    DataFrame['WeekSin'] = np.sin(2 * np.pi * DataFrame['WeekOfYear'] / 52)
    DataFrame['WeekCos'] = np.cos(2 * np.pi * DataFrame['WeekOfYear'] / 52)
    DataFrame = DataFrame.drop(columns=['WeekOfYear'])
    if 'building_id' in DataFrame.columns:
        DataFrame = DataFrame.drop(columns=['building_id'])
    return DataFrame

def splitLine(line):
    lineArray = []
    a = ""
    for i in line:
        if i == ',':
            lineArray.append(a)
            a = ""
        else:
            a += i
    lineArray.append(a)
    return lineArray

def TestingMenu(mse, mae, r2):
    loop = True
    while loop:
        Changes = input("Did you make any new changes to the model? [y/n]: ")
        #there is a whitespace bug. this deletes whitespace in the file before processing anything.
        with open('ModelPerformance.txt', 'r') as file:
            lines = [line for line in file if line.strip()]
        with open('ModelPerformance.txt', 'w') as file:
            file.writelines(lines)
        if Changes == 'y':
            ModelChange = input("please input (CONCISELY) the change made: ")
            #format of addition: modelID, mse, mae, r2, ModelChange
            #modelID = last id + 1 or 1 if the file is empty.
            with open('ModelPerformance.txt', 'r') as file:
                lines = file.readlines()
                if lines:
                    LastLine = lines[-1]
                    arr = splitLine(LastLine)
                    modelID = int(arr[0]) + 1
                else:
                    modelID = 1
            with open('ModelPerformance.txt', 'a') as file:
                file.write(f"{modelID},{mse},{mae},{r2},{ModelChange}\n")
            loop = False
        elif Changes == 'n':
            #add changes under the modelID and modelChange of the last line.
            with open('ModelPerformance.txt', 'r') as file:
                lines = file.readlines()
                if lines:
                    LastLine = lines[-1]
                    arr = splitLine(LastLine)
                    modelID = int(arr[0])
                    ModelChange = arr[4]
                    with open('ModelPerformance.txt', 'a') as file:
                        file.write(f"{modelID},{mse},{mae},{r2},{ModelChange}\n")
            loop = False
        else:
            print("Invalid input. Please try again.")
        file.close()

def PrintModelPerformance():
    with open('ModelPerformance.txt', 'r') as file:
        lines = file.readlines()
    Models = []
    for line in lines:
        a = splitLine(line)
        try:
            temp = int(a[0]), float(a[1]), float(a[2]), float(a[3])
            while len(Models) <= temp[0]:
                Models.append([])
            Models[temp[0]].append(temp)
        except:
            #empty line, computer not like
            continue
    #calculate mean
    Results = []
    temp = []
    for model in Models:
        if not model:
            continue
        MSE = 0.0
        MAE = 0.0
        R2 = 0.0
        ID = 0
        for entry in model:
            MSE += entry[1]
            MAE += entry[2]
            R2 += entry[3]
            ID = entry[0]
        MSE /= len(model)
        MAE /= len(model)
        R2 /= len(model)
        temp = [ID,MSE,MAE,R2]
        Results.append(temp)
    Results.sort(key=lambda x: x[1])
    print("Model Performance Averages:\n-----------------------------")
    for model in Results:
        print("Model ID: ", model[0], ", MSE: ", model[1], ", MAE: ", model[2], ", R2: ", model[3])
    print("-----------------------------")

def trainXGBoost(Xtrain, Ytrain, Xtest, Ytest, MinMaxScalerY):
    print("\nTraining XGBoost model...")

    choice = input("Would you like to grid search parameters? [y/n]: ")
    if choice == 'y':
        model = xgboost.XGBRegressor(objective='reg:squarederror',random_state=42)
        #Best Parameters: {'gamma': 0, 'learning_rate': 0.05, 'max_depth': 3, 'min_child_weight': 1, 'n_estimators': 200, 'reg_alpha': 0, 'reg_lambda': 10}
        GridSearchGrid = {
            'n_estimators': [100,200,500],
            'learning_rate': [0.01,0.05,0.1],
            'max_depth': [3,4,5,6],
            'min_child_weight': [1, 5, 10],
            'gamma': [0, 0.1, 0.2],
            'reg_lambda': [1,10],
            'reg_alpha': [0, 1]
        }

        Split = TimeSeriesSplit(n_splits=5)

        Search = GridSearchCV(
            estimator=model,
            param_grid=GridSearchGrid,
            cv=Split,
            scoring='neg_mean_squared_error',
            verbose=2
        )
        Search.fit(Xtrain, Ytrain)
        model = Search.best_estimator_
        print("\nBest Parameters: " + str(Search.best_params_))

    else:
        model = xgboost.XGBRegressor(objective='reg:squarederror',random_state=42, gamma = 0, learning_rate = 0.05, max_depth = 3, min_child_weight = 1, n_estimators = 200, reg_alpha = 0, reg_lambda = 10)
        model.fit(Xtrain, Ytrain)

    predictions = model.predict(Xtest)

    joblib.dump(model, 'XGBoost.pkl')

    #reshape
    predictions = MinMaxScalerY.inverse_transform(predictions.reshape(-1, 1)).flatten()
    Ytest = MinMaxScalerY.inverse_transform(Ytest.reshape(-1, 1)).flatten()

    mse = mean_squared_error(Ytest, predictions)
    mae = mean_absolute_error(Ytest, predictions)
    r2 = r2_score(Ytest, predictions)
    return model, mse, mae, r2, predictions

def trainGRU(XtrainSeq, YtrainSeq, XtestSeq, YtestSeq, MinMaxScalerY):
    print("\nTraining GRU model...")
    model = tensorflow.keras.Sequential([
        layers.GRU(256,
                   activation='tanh',
                   recurrent_activation='sigmoid',
                   input_shape=(XtrainSeq.shape[1], XtrainSeq.shape[2]),
                   return_sequences=True,
                   dropout=0.2),
        layers.GRU(128,
                   return_sequences=False,
                   dropout=0.2),
        layers.Dense(64, activation='relu'),
        layers.Dense(1)
    ])

    reduce_lr = tensorflow.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
    )

    optimizer = tensorflow.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    early_stopping = tensorflow.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True, min_delta=1e-4
    )

    model_checkpoint = tensorflow.keras.callbacks.ModelCheckpoint(
        'BestModel.h5', save_best_only=True, monitor='val_loss', mode='min'
    )

    history = model.fit(
        XtrainSeq, YtrainSeq,
        epochs=120,
        batch_size=64,
        validation_split=0.2,
        shuffle=False,
        callbacks=[early_stopping, reduce_lr, model_checkpoint],
        verbose=1
    )

    joblib.dump(model, 'GRU.pkl')

    # inverse transform back to understandable data, and flatten so its not a sequential GRU thing anymore
    predictions = model.predict(XtestSeq)
    YtestOG = MinMaxScalerY.inverse_transform(YtestSeq.reshape(-1, 1)).flatten()
    PredictionsOG = MinMaxScalerY.inverse_transform(predictions).flatten()

    mse = mean_squared_error(YtestOG, PredictionsOG)
    mae = mean_absolute_error(YtestOG, PredictionsOG)
    r2 = r2_score(YtestOG, PredictionsOG)
    return model, mse, mae, r2, history, YtestOG, PredictionsOG

def plotPredictionsvsReal(truey, predy):
    plt.figure(figsize=(12, 5))
    plt.plot(truey, label="Actual", linewidth=1.5, alpha=0.8)
    plt.plot(predy, label="Predicted", linestyle="--", linewidth=1.5, alpha=0.8)
    plt.title("Actual vs Predicted Energy Consumption")
    plt.xlabel("Sample Index")
    plt.ylabel("Energy Consumption")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def TrainSVM(Xtrain, Ytrain, Xtest, Ytest,MinMaxScalerY, SVMColumns):
    print("\nTraining SVM model...")
    model = LinearSVR()

    #reduce down to just the columns SVM is training on
    Xtrain = Xtrain[SVMColumns]
    Xtest = Xtest[SVMColumns]
    #take a sample of the sample for SVM becAuse it takes a while
    XtrainSampled = Xtrain.iloc[-50000:]
    YtrainSampled = Ytrain[-50000:]

    choice = input("Would you like to grid search parameters? [y/n]: ")
    if choice == 'y':
        GridSearchGrid = {
            'C': [0.1, 1, 10, 100],
            'epsilon': [0.01, 0.05, 0.1, 0.2],
        }

        Split = TimeSeriesSplit(n_splits=5)

        Search = GridSearchCV(
            estimator=model,
            param_grid=GridSearchGrid,
            cv=Split,
            scoring='neg_mean_squared_error',
            verbose=2
        )

        Search.fit(XtrainSampled, YtrainSampled)
        model = Search.best_estimator_

        print("\nBest Parameters: " + str(Search.best_params_))

    else:
        #Best Parameters: {'C': 10, 'epsilon': 0.05, 'gamma': 0.01, 'kernel': 'rbf'}
        model = LinearSVR(C = 10, epsilon = 0.05)
        model.fit(XtrainSampled, YtrainSampled)

    predictions = model.predict(Xtest)

    joblib.dump(model, 'SVM.pkl')

    predictions = MinMaxScalerY.inverse_transform(predictions.reshape(-1, 1)).flatten()
    Ytest = MinMaxScalerY.inverse_transform(Ytest.reshape(-1, 1)).flatten()

    mse = mean_squared_error(Ytest, predictions)
    mae = mean_absolute_error(Ytest, predictions)
    r2 = r2_score(Ytest, predictions)
    return model, mse, mae, r2, predictions

def trainMetaLearner(ensDF):
    print("\ntraining meta learner...")
    X = ensDF[['XGBoost', 'GRU', 'SVM',
               'HourSin', 'HourCos', 'DaySin', 'DayCos']]
    #X = ensDF[['XGBoost', 'GRU', 'SVM']]
    Y = ensDF['Actual'].values

    MetaScaler = preprocessing.StandardScaler()
    Xscaled = MetaScaler.fit_transform(X)
    #save metascaler
    joblib.dump(MetaScaler, 'MetaScaler.pkl')

    choice = input("Would you like to grid search parameters? [y/n]: ")
    if choice == 'y':
        MetaModel = Ridge()
        GridSearchGrid = {'alpha': [0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.1, 1.0, 10.0, 15.0, 20.0, 50.0, 75.0, 100.0, 150.0, 200.0]}
        Search = GridSearchCV(
            estimator = MetaModel,
            param_grid = GridSearchGrid,
            cv = TimeSeriesSplit(n_splits=5),
            scoring = 'neg_mean_squared_error')
        Search.fit(Xscaled, Y)
        MetaModel = Search.best_estimator_
        print("\nBest Parameters: " + str(Search.best_params_))
    else:
        MetaModel = Ridge(alpha = 100)
        MetaModel.fit(Xscaled, Y)

    return MetaModel, MetaScaler

def GenerateBuildingDataframe(SVMColumns,Time,squareFootage, Occupancy, LightingUsage, renewable, address, OperatingHoursExist, HVACexists, OperatingHoursStart = None, OperatingHoursEnd = None, HVACconstant = None, HVAClower = None, HVACupper = None):
    #8760 periods = 1 year.
    dates = pd.date_range(start='2025-01-01 00:00:00', periods=Time, freq='h')
    DataFrame = pd.DataFrame({'timestamp': dates})

    #for actual weather, first use GeoPy library to convert the address to coordinates
    geolocator = Nominatim(user_agent="Energy Forecaster")
    location = geolocator.geocode(address)
    lat = location.latitude
    lon = location.longitude
    print("Latitude: " + str(lat) + "\nLongitude: " + str(lon))

    #Now, use Openmeteo (weather API) to grab weather info on that location.
    #First set up the client. The documentation says to do it with cache and retry on error, and I won't question that.
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    #get the start and end dates as the first and final timestamp in the dataframe.
    #Openmeteo wants 'year-month-day' format, so reduce the dates to these.
    start = DataFrame['timestamp'].min().strftime('%Y-%m-%d')
    end = DataFrame['timestamp'].max().strftime('%Y-%m-%d')

    url = "https://archive-api.open-meteo.com/v1/archive"

    #'cloud_coverage', 'dew_temperature', 'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction','wind_speed'
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "wind_speed_unit": "ms",
        "hourly": ["temperature_2m", "cloudcover", "dewpoint_2m", "precipitation", "pressure_msl", "winddirection_10m", "windspeed_10m"],
        "timezone": "auto"
    }
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]

    hourly = response.Hourly()

    Weatherdata = pd.DataFrame({
        "air_temperature": hourly.Variables(0).ValuesAsNumpy(),
        "cloud_coverage": hourly.Variables(1).ValuesAsNumpy(),
        "dew_temperature": hourly.Variables(2).ValuesAsNumpy(),
        "precip_depth_1_hr": hourly.Variables(3).ValuesAsNumpy(),
        "sea_level_pressure": hourly.Variables(4).ValuesAsNumpy(),
        "wind_direction": hourly.Variables(5).ValuesAsNumpy(),
        "wind_speed": hourly.Variables(6).ValuesAsNumpy(),
    })
    Weatherdata = Weatherdata.iloc[:len(DataFrame)]
    DataFrame = pd.concat([Weatherdata,DataFrame], axis=1)

    #convert to Oktas (between 1 and 8, API data is 0-100%)
    DataFrame['cloud_coverage'] = round(DataFrame['cloud_coverage'] / 100 * 8)
    DataFrame['square_feet'] = int(squareFootage)
    DataFrame['DayOfWeek'] = DataFrame['timestamp'].dt.day_name()
    DataFrame['floor_count'] = int(input("Please input number of floors: "))
    DataFrame['year_built'] = int(input("Please input year built: "))
    DataFrame['meter_reading'] = 0

    choice = input("Please input building primary use [1: Education, 2: Lodging/Residential, 3: Entertainment/public assembly, 4: Public Services, 5: Office]: ")
    primaryUseArray = ['primary_use_Education', 'primary_use_Lodging/residential','primary_use_Entertainment/public assembly', 'primary_use_Public services', 'primary_use_Office']
    errorCheck = True
    for idx, col in enumerate(primaryUseArray):
        if str(idx + 1) == choice:
            DataFrame[col] = 1
            errorCheck = False
        else:
            DataFrame[col] = 0
    if errorCheck:
        print("ERROR WARNING: primary use designation failed")

    #preprocess
    DataFrame = preprocessDataset(DataFrame,3)

    #for debugging purposes
    DataFrame.to_csv("Data.csv")

    return DataFrame, lat, lon

def Forecast(SizeSortedMeans, DataFrame, XGBoost, GRU, SVM, Meta, MetaScaler, MinMaxScalerX, MinMaxScalerY, columns, SVMColumns, Ytrain):
    DF = DataFrame.copy()
    #store the predictions in an array because dataframes are too slow for the scale of this.
    #initialise the array with mean values of tempurature from training dataset. functionally this only really affects the first value.
    #if set to 0, the AI will assume that in one hour its gone from zero to a really high number and will give a bad prediction which is why the mean is used.
    #(inverse transformed mean cos its scaled)
    Size = DataFrame['square_feet'].iloc[0]
    cutoffs = [0, 100, 1000, 5000, 10000, 25000, 10000000000]
    labels = ['0-100', '100-1000', '1000-5000', '5000-10000', '10000-25000', '25000-50000','50000+']

    mean = list(SizeSortedMeans.values())[0]
    for i, label in enumerate(labels):
        if cutoffs[i] <= Size:
            mean = SizeSortedMeans.get(label, mean)

    predictions = np.full(len(DF), mean)
    EnergyTrend = np.full(len(DF), mean)
    # fill the shifted columns with mean values so that the GRU doesn't freak out.

    #for i in range(24):
    #    for s in [1, 2, 12, 24, 168]:
    #        DF.at[i, ('meter_readingShifted' + str(s))] = mean
    #        DF.at[i, ('EnergyTrendShifted' + str(s))] = mean
    #
    for i in range(24, len(DF)):
    #    #start actually predicting and filling in the shifted columns with real predicted values.
    #    DF.at[i, 'meter_readingShifted1'] = predictions[i - 1]
    #    DF.at[i, 'meter_readingShifted2'] = predictions[i - 2]
    #    DF.at[i, 'meter_readingShifted12'] = predictions[max(0, i - 12)]
    #    DF.at[i, 'meter_readingShifted24'] = predictions[max(0, i - 24)]
    #    DF.at[i, 'meter_readingShifted168'] = predictions[max(0, i - 168)]
    #
    #    #find the trend. First, set the window.
    #    CurWindow = predictions[max(0, i-12):i]
    #    Trend = np.mean(CurWindow)
    #    DF.at[i, 'EnergyTrendShifted1'] = EnergyTrend[i - 1]
    #    DF.at[i, 'EnergyTrendShifted2'] = EnergyTrend[i - 2]
    #    DF.at[i, 'EnergyTrendShifted12'] = EnergyTrend[max(0, i - 12)]
    #   DF.at[i, 'EnergyTrendShifted24'] = EnergyTrend[max(0, i - 24)]
    #    DF.at[i, 'EnergyTrendShifted168'] = EnergyTrend[max(0, i - 168)]
    #    EnergyTrend[i] = Trend

        #grab the current row + the GRU window
        Current = DF.iloc[[i]][columns]
        GRUWindow = DF.iloc[i-23:i+1][columns]
        Current = MinMaxScalerX.transform(Current)
        GRUWindow = MinMaxScalerX.transform(GRUWindow).reshape(1,24, len(columns))

        #now predict
        GRUprediction = GRU.predict(GRUWindow)
        #decision tree is fussy about column names, so quickly convert to a dataframe
        XGBoostDF = pd.DataFrame(Current, columns=columns)
        XGBoostPrediction = XGBoost.predict(XGBoostDF)

        #inverse transform back to normal
        GRUprediction = MinMaxScalerY.inverse_transform(GRUprediction)[0][0]
        XGBoostPrediction = MinMaxScalerY.inverse_transform(XGBoostPrediction.reshape(-1,1))[0][0]
        SVMPrediction = SVM.predict(pd.DataFrame(Current, columns=columns)[SVMColumns])[0]

        #now give that to the Meta Learner
        Input = pd.DataFrame({
            'XGBoost': [XGBoostPrediction],
            'GRU': [GRUprediction],
            'SVM': [SVMPrediction],
            'HourSin': [DF.at[i, 'HourSin']],
            'HourCos': [DF.at[i, 'HourCos']],
            'DaySin': [DF.at[i, 'DaySin']],
            'DayCos': [DF.at[i, 'DayCos']],
            'WeekSin': [DF.at[i, 'WeekSin']],
            'WeekCos': [DF.at[i, 'WeekCos']],
            'MonthSin': [DF.at[i, 'MonthSin']],
            'MonthCos': [DF.at[i, 'MonthCos']],
            'air_temperature': [DF.at[i, 'air_temperature']],
        })
        Forecast = Meta.predict(MetaScaler.transform(Input[['XGBoost', 'GRU', 'SVM','HourSin', 'HourCos', 'DaySin', 'DayCos']]))[0]

        #store it so future predictions can be based on it, and reiterate.
        #cap forecast at 0, cos if the linear models are overly favoured, they will extrapolate below 0 sometimes if you let them.
        predictions[i] = max(0.0, Forecast)

    #the first 24 hours are temp so just throw them away. throw away the next day of data too to give the predictions time to settle.
    return predictions[100:]

def WriteCSVHeaders():
    #just for development, writes headers in the csv
    with open('BuildingData.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["HouseID", "squareFootage", "Occupancy", "LightingUsage",
                         "renewable","address", "OperatingHoursExist", "HVACexists",
                         "OperatingHoursStart","OperatingHoursEnd", "HVACconstant",
                         "HVAClower", "HVACupper"
        ])

def writeBuilding(squareFootage, Occupancy, LightingUsage, renewable, address, OperatingHoursExist, HVACexists, OperatingHoursStart = None, OperatingHoursEnd = None, HVACconstant = None, HVAClower = None, HVACupper = None):
    label = input("please enter a name/label for this building: ")
    with open('BuildingData.csv', 'a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([label,squareFootage, Occupancy, LightingUsage, renewable, address, OperatingHoursExist, HVACexists, OperatingHoursStart, OperatingHoursEnd, HVACconstant, HVAClower, HVACupper])

def GetBuilding(label):
    with open('BuildingData.csv', 'r') as file:
        reader = csv.DictReader(file, delimiter=',')
        for row in reader:
            if row['HouseID'] == label:
                return row

def ListBuildings():
    #lists all saved buildings, user chooses by index and that buildings data is retrieved.
    print("\nList of saved buildings:\n============================")
    count = 0
    buildings = []
    with open('BuildingData.csv', 'r') as file:
        reader = csv.reader(file, delimiter=',')
        for row in reader:
            if count == 0:
                #skip header
                count += 1
                continue
            print("Building number " + str(count) + ':' + row[0])
            buildings.append(row[0])
            count += 1

    choice = input("please input the number of the building you want: ")
    return GetBuilding(buildings[int(choice)-1])

def setTime():
    TimeInput = input(
        "Please input length of time you would like to predict for: (1: 1 week, 2: 2 weeks, 3: 1 month, 4: 3 months, 5: 6 months, 6: 1 year): ")
    # timeloss = hours dropped because of AI shenanigans.
    TimeLoss = 217
    if TimeInput == "1":
        Time = 168 + TimeLoss
    elif TimeInput == "2":
        Time = 336 + TimeLoss
    elif TimeInput == "3":
        Time = 731 + TimeLoss
    elif TimeInput == "4":
        Time = 2192 + TimeLoss
    elif TimeInput == "5":
        Time = 4383 + TimeLoss
    elif TimeInput == "6":
        Time = 8766 + TimeLoss
    return Time

def CalculateCosts(predictions, BuildingDataFrame, lat, lon):
    #first, find the postcode using geocode API from lat and lon
    url = f"https://api.postcodes.io/postcodes?lon={lon}&lat={lat}"
    response = requests.get(url)
    Postcode = response.json().get("result")
    Postcode = Postcode[0]['postcode']
    #using the octopus energy cost API (no account needed for energy prices)
    #first of all, we need to find the region code. The API can do this from the postcode.
    response = requests.get("https://api.octopus.energy/v1/industry/grid-supply-points/?postcode="+Postcode)
    RegionCode = response.json().get("results", [])
    #now we return the cost information
    ProductCode = "AGILE-24-04-03"
    TariffCode = "E-1R-"+ProductCode+"-"+ RegionCode[0]['group_id'].strip('_')
    #cut the dataframe to match predictions.
    BuildingDataFrame = BuildingDataFrame.iloc[-len(predictions):].copy()
    First = BuildingDataFrame['timestamp'].iloc[0]
    FirstString = First.strftime("%Y-%m-%dT%H:%M:%SZ")
    Last = BuildingDataFrame['timestamp'].iloc[-1] + pd.Timedelta(hours=1)
    LastString = Last.strftime("%Y-%m-%dT%H:%M:%SZ")
    url = str("https://api.octopus.energy/v1/products/"+ProductCode+"/electricity-tariffs/"+TariffCode+"/standard-unit-rates/"+"?period_from="+FirstString+"&period_to="+LastString)
    #fetch the results one page at a time, tried setting the page limit to max but it just didn't work. This is more robust anyway.
    results = []
    while url:
        response = requests.get(url)
        data = response.json()
        results.extend(data.get('results', []))
        url = data.get('next')
    DataDataframe = pd.DataFrame(results)
    DataDataframe['valid_from'] = pd.to_datetime(DataDataframe['valid_from'])
    DataDataframe['valid_to'] = pd.to_datetime(DataDataframe['valid_to'])
    #sort by date because Octopus doesn't all the time
    DataDataframe = DataDataframe.sort_values('valid_from').reset_index(drop=True)
    #only hourly data needed, so slice out every other row
    DataDataframe = DataDataframe.iloc[1::2].reset_index(drop=True)

    #now the comparison!
    DataDataframe = DataDataframe.iloc[:min(len(DataDataframe), len(predictions))]
    predictions = predictions[:min(len(DataDataframe), len(predictions))]
    DataDataframe['predictions'] = predictions
    DataDataframe['CostVAT'] = (DataDataframe['value_inc_vat']/100) * DataDataframe['predictions']
    DataDataframe['CostEXCVAT'] = (DataDataframe['value_exc_vat']/100) * DataDataframe['predictions']
    print("Cost statistics:")
    print("Average cost per hour with VAT: £" + str(DataDataframe['CostVAT'].mean()))
    print("Average cost per hour without VAT: £" + str(DataDataframe['CostEXCVAT'].mean()))
    print("Average cost per day (VAT): £" + str(round(DataDataframe['CostVAT'].sum() / (len(DataDataframe) / 24), 2)))
    print("Average cost per week (VAT): £" + str(round(DataDataframe['CostVAT'].sum() / (len(DataDataframe) / 168), 2)))
    plt.figure(figsize=(12, 5))
    plt.plot(DataDataframe['CostVAT'], label="predicted cost + VAT", linewidth=1.5, alpha=0.8)
    #plt.plot(DataDataframe['CostEXCVAT'], label="predicted raw cost", linewidth=1.5, alpha=0.8)
    #plt.plot(DataDataframe['value_exc_vat'] / 100, label="cost per KWH", linewidth=1.5, alpha=0.8)
    plt.plot(DataDataframe['value_inc_vat'] / 100, label="cost per KWH + VAT", linewidth=1.5, alpha=0.8)
    plt.title("Cost over time")
    plt.xlabel("Hours passed")
    plt.ylabel("£")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def LoadModels():
    ensDF = pd.read_csv('ensDF.csv')
    X = ensDF[['XGBoost', 'GRU', 'SVM', 'HourSin', 'HourCos', 'DaySin', 'DayCos']]
    MetaScaler = joblib.load('MetaScaler.pkl')
    Meta = joblib.load('Meta.pkl')
    SVM = joblib.load('SVM.pkl')
    GRU = joblib.load('GRU.pkl')
    XGBoost = joblib.load('XGBoost.pkl')
    return MetaScaler, Meta, SVM, GRU, XGBoost

def main():
    # Load raw data
    DataFrame, SizeSortedMeans = DataFrameOperations()
    PPData = preprocessDataset(DataFrame, window=3)
    MetaForecast = []
    lat = 1.0
    lon = 1.0

    #columns = [
    #    'air_temperature', 'square_feet', 'year_built', 'floor_count',
    #    'DaySin', 'DayCos', 'HourSin', 'HourCos',
    #    'MonthSin', 'MonthCos', 'WeekSin', 'WeekCos',
    #    'air_temperatureShifted1', 'air_temperatureShifted2', 'air_temperatureShifted12', 'air_temperatureShifted24',
    #    'air_temperatureShifted168',
    #    'meter_readingShifted1', 'meter_readingShifted2', 'meter_readingShifted12', 'meter_readingShifted24',
    #    'meter_readingShifted168',
    #    'EnergyTrendShifted1', 'EnergyTrendShifted2', 'EnergyTrendShifted12', 'EnergyTrendShifted24',
    #    'EnergyTrendShifted168',
    #]

    columns = [
        'air_temperature', 'cloud_coverage', 'dew_temperature', 'precip_depth_1_hr',
        'sea_level_pressure', 'wind_direction', 'wind_speed',
        'square_feet', 'year_built', 'floor_count',
        'DaySin', 'DayCos', 'HourSin', 'HourCos',
        'MonthSin', 'MonthCos', 'WeekSin', 'WeekCos',
    ]

    PrimaryUseCols = [col for col in PPData.columns if col.startswith('primary_use_')]

    SVMColumns = [
                     'air_temperature', 'cloud_coverage', 'dew_temperature',
                     'wind_direction', 'wind_speed',
                     'square_feet', 'year_built', 'floor_count',
                     'HourSin', 'HourCos', 'DaySin', 'DayCos',
    ]

    SVMColumns += PrimaryUseCols
    columns = columns + PrimaryUseCols
    X = PPData[columns]
    Y = PPData['meter_reading'].values.reshape(-1, 1)

    cols = columns + ['meter_reading']

    print(PPData[cols].corr()[['meter_reading']])

    #percentage splits
    TrainingEnd = int(len(X) * 0.7)
    TestSize = 5000
    MetaSize = 5000

    # scale so the AI can use
    MinMaxScalerX = preprocessing.MinMaxScaler()
    MinMaxScalerY = preprocessing.MinMaxScaler()
    # can't use fit_transform anymore cos it can only fit on the training data. it's a data leak otherwise!
    MinMaxScalerX.fit(X.iloc[:TrainingEnd])
    MinMaxScalerY.fit(Y[:TrainingEnd])
    #scale the rest of the data
    Yscaled = MinMaxScalerY.transform(Y)
    Xscaled = MinMaxScalerX.transform(X)
    #apply to dataframe
    Xdf = pd.DataFrame(Xscaled, columns=X.columns)
    Yflat = Yscaled.flatten()

    # Make GRU sequences
    samples = 24
    Xsequences = []
    Ysequences = []
    for i in range(samples, len(Xscaled)):
        Xsequences.append(Xscaled[i - samples + 1: i + 1])
        Ysequences.append(Yscaled[i][0])
    Xsequences = np.array(Xsequences)
    Ysequences = np.array(Ysequences)

    #match the X dataframe and Yflat data length with the sequences
    XdfMatched = Xdf.iloc[samples:].reset_index(drop=True)
    YflatMatched = Yflat[samples:]

    TrainingEnd = (len(X) - samples) - TestSize - MetaSize + samples
    MetaEnd = (len(X) - samples) - TestSize + samples

    # split off the training data
    Xtrain, Ytrain = XdfMatched.iloc[:TrainingEnd], YflatMatched[:TrainingEnd]
    # same for GRU sequence data
    XtrainSeq, YtrainSeq = Xsequences[:TrainingEnd], Ysequences[:TrainingEnd]

    # same idea for the Meta data
    XMeta, YMeta = XdfMatched.iloc[TrainingEnd:MetaEnd], YflatMatched[TrainingEnd:MetaEnd]
    XMetaSeq, YMetaSeq = Xsequences[TrainingEnd:MetaEnd], Ysequences[TrainingEnd:MetaEnd]

    # test data
    Xtest, Ytest = XdfMatched.iloc[MetaEnd:], YflatMatched[MetaEnd:]
    XtestSeq, YtestSeq = Xsequences[MetaEnd:], Ysequences[MetaEnd:]
    global Meta
    while True:
        print("\n=== Energy Consumption Prediction Model ===")
        print("1. Train the model")
        print("2. View model performance metrics")
        print("3. Forecast energy usage of a new building")
        print("4. Forecast energy usage of an existing building")
        print("5. Exit")

        choice = input("Enter your choice (1-8): ").strip()
        if choice == '1':
            ensDF = pd.DataFrame()
            ensDF['Actual'] = MinMaxScalerY.inverse_transform(YMeta.reshape(-1, 1)).flatten()

            print("\nENERGY PREDICTION MODEL TRAINING\n==============================")

            XGBoost, mse, mae, r2, XGBoostMetaPreds = trainXGBoost(Xtrain, Ytrain, XMeta, YMeta, MinMaxScalerY)
            print(f"\nXGBoost Model Results:\nMSE: {mse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")
            ensDF['XGBoost'] = XGBoostMetaPreds

            SVM, mse, mae, r2, SVMMetaPreds = TrainSVM(Xtrain, Ytrain, XMeta, YMeta, MinMaxScalerY, SVMColumns)
            print(f"\nSVM Model Results:\nMSE: {mse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")
            ensDF['SVM'] = SVMMetaPreds

            GRU, mse, mae, r2, history, YtestOG, PredictionsOG = trainGRU(XtrainSeq, YtrainSeq, XMetaSeq, YMetaSeq, MinMaxScalerY)
            print(f"\nGRU Model Results:\nMSE: {mse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")
            ensDF['GRU'] = PredictionsOG

            Unscaled = pd.DataFrame(MinMaxScalerX.inverse_transform(XMeta), columns=columns)
            ensDF['HourSin'] = Unscaled['HourSin'].values
            ensDF['HourCos'] = Unscaled['HourCos'].values
            ensDF['DaySin'] = Unscaled['DaySin'].values
            ensDF['DayCos'] = Unscaled['DayCos'].values
            ensDF['WeekSin'] = Unscaled['WeekSin'].values
            ensDF['WeekCos'] = Unscaled['WeekCos'].values
            ensDF['MonthSin'] = Unscaled['MonthSin'].values
            ensDF['MonthCos'] = Unscaled['MonthCos'].values
            ensDF['Temperature'] = Unscaled['air_temperature'].values

            Meta, MetaScaler = trainMetaLearner(ensDF)

            #evaluating performance against training data
            XGBoostMetaPreds = XGBoost.predict(Xtest)
            SVMMetaPreds = SVM.predict(Xtest[SVMColumns])
            GRUMetaPreds = GRU.predict(XtestSeq)
            #scale
            XGBoostMetaPreds = MinMaxScalerY.inverse_transform(XGBoostMetaPreds.reshape(-1, 1)).flatten()
            SVMMetaPreds = MinMaxScalerY.inverse_transform(SVMMetaPreds.reshape(-1, 1)).flatten()
            GRUMetaPreds = MinMaxScalerY.inverse_transform(GRUMetaPreds).flatten()
            #scale Ytest
            UnscaledYTest = MinMaxScalerY.inverse_transform(Ytest.reshape(-1, 1)).flatten()
            #transform test data
            UnscaledX = pd.DataFrame(MinMaxScalerX.inverse_transform(Xtest), columns=columns)
            #make ensDF
            ensDF = pd.DataFrame({
                'XGBoost': XGBoostMetaPreds,
                'GRU': GRUMetaPreds,
                'SVM': SVMMetaPreds,
                'HourSin': UnscaledX['HourSin'].values,
                'HourCos': UnscaledX['HourCos'].values,
                'DaySin': UnscaledX['DaySin'].values,
                'DayCos': UnscaledX['DayCos'].values,
                'WeekSin': UnscaledX['WeekSin'].values,
                'WeekCos': UnscaledX['WeekCos'].values,
                'MonthSin': UnscaledX['MonthSin'].values,
                'MonthCos': UnscaledX['MonthCos'].values,
                'Temperature': UnscaledX['air_temperature'].values,
            })

            predictions = Meta.predict(MetaScaler.transform(ensDF[['XGBoost', 'GRU', 'SVM',
               'HourSin', 'HourCos', 'DaySin', 'DayCos']]))

            ensDF.to_csv('ensDF.csv', index=False)

            mse = mean_squared_error(UnscaledYTest, predictions)
            mae = mean_absolute_error(UnscaledYTest, predictions)
            r2 = r2_score(UnscaledYTest, predictions)
            print(f"\nMeta Model Results:")
            print(f"MSE: {mse}")
            print(f"MAE: {mae}")
            print(f"R2: {r2}")

            plotPredictionsvsReal(UnscaledYTest, predictions)

            joblib.dump(Meta, 'Meta.pkl')

            input("Press Enter to continue...")

        elif choice == '2':
            PrintModelPerformance()
            input("\nPress Enter to continue...")

        elif choice == '3':
            params = {}
            print("----------------BUILDING INPUT MENU----------------")
            print("Buildings physical location/specs: ")
            print("--------------------------------")
            params['address'] = input("Please input building address: ")
            params['squareFootage'] = input("Please input buildings square footage: ")
            print("--------------------------------")
            print("Human specs:")
            print("--------------------------------")
            print("Please input special holidays: (non functional for now, probably need a calender for this)")
            params['Occupancy'] = input("Please input buildings occupancy: ")
            OperatingHoursExist = input("Does your building operate/is occupied 24/7? [y/n]: ")
            params['OperatingHoursExist'] = OperatingHoursExist
            if OperatingHoursExist == "y":
                print("(Oppertunity with a GUI here to allow some interaction to show what percentage of workforce is at night etc.)")
            else:
                params['OperatingHoursStart'] = input("please input operating hours start: (0-23)")
                params['OperatingHoursEnd'] = input("please input operating hours end: (0-23)")
            print("--------------------------------")
            print("Direct Energy Specs:")
            print("--------------------------------")
            HVACexists = input("Does your building have HVAC?: (y/n): ")
            params['HVACexists'] = HVACexists
            if HVACexists == "y":
                HVACconstant = input("Does your building have constant HVAC usage? (y/n): ")
                params['HVACconstant'] = HVACconstant
                if HVACconstant == "n":
                    print("Please input the upper and lower tempurature bounds for HVAC use:")
                    params['HVAClower'] = input("What is the lower tempurature bound?: ")
                    params['HVACupper'] = input("What is the upper tempurature bound?: ")
                    print("Please select any months of the year where HVAC is not utilised: (non functional for now, probably need a calender for this)")

            params['LightingUsage'] = input("Does your building require constant lighting usage, even outside operating hours? (y/n): ")
            renewable = input("Please input the rough contribution of renewable energy as a percentage. If this is unknown, please input 'x': ")
            if renewable == 'x':
                #okay, so this is a bit contentious. I have checked the dataset, and am not 100% certain what this means exactly.
                #my personal deduction, is that this accounts for renewable energy produced and consumed on-site, as opposed to generated elsewhere.
                #This is because it makes the most logical sense for impact on energy consumption numbers, and also because the values (0-30 roughly) fall vaguely in line with what I'd expect.
                #So, what do we expect? It's actually fairly unclear how much energy non-domestic buildings generate and consume through these means, as it isn't metered.
                #according to this government paper: https://assets.publishing.service.gov.uk/media/68a5c7618e2cb87576994d45/non-domestic-national-energy-efficiency-data-framework-2025.pdf
                #74% of non-domestic energy consumption comes from the grid. This implies that ~26% of the consumption is from something like renewables.
                #This number falls in-line with the upper values in the generated dataset, but I fear may be highly skewed as schoolbuildings impact on these statistics are negligible compared to
                #factories, for example, which greatly skew the dataset. For now, I will leave it at 26, but this should be reviewed and a better figure found for an average if possible.
                renewable = 26
            print("--------------------------------")
            params['renewable'] = renewable
            choice = input("do you want to save this building? [y/n]: ")
            if choice == "y":
                #WriteCSVHeaders()
                writeBuilding(**params)
            params["Time"] = setTime()
            #holidays will be set to all 'no' for now.
            params['SVMColumns'] = SVMColumns
            BuildingDataFrame, lat, lon = GenerateBuildingDataframe(**params)
            if Meta == None:
                MetaScaler, Meta, SVM, GRU, XGBoost = LoadModels()
            MetaForecast = Forecast(SizeSortedMeans, BuildingDataFrame, XGBoost, GRU, SVM, Meta, MetaScaler, MinMaxScalerX, MinMaxScalerY, columns, SVMColumns, Ytrain)
            PlottableForecast = pd.Series(MetaForecast)
            plt.figure(figsize=(15, 6))
            plt.plot(PlottableForecast,alpha=0.2, color='blue', label='Hourly consumption')
            plt.plot(PlottableForecast.rolling(window=24).mean(), color='red', linewidth=2, label='Weekly average')
            plt.ylabel("Energy Consumption (kWh)")
            plt.show()

            CalculateCosts(MetaForecast, BuildingDataFrame, lat, lon)

        elif choice == '4':
            Building = ListBuildings()
            params = {}
            params['squareFootage'] = float(Building['squareFootage'])
            params['Occupancy'] = int(Building['Occupancy'])
            params['LightingUsage'] = Building['LightingUsage']
            params['renewable'] = float(Building['renewable'])
            params['address'] = Building['address']
            params['OperatingHoursExist'] = Building['OperatingHoursExist']
            params['HVACexists'] = Building['HVACexists']
            if params['OperatingHoursExist'] == "n":
                params['OperatingHoursStart'] = int(Building['OperatingHoursStart'])
                params['OperatingHoursEnd'] = int(Building['OperatingHoursEnd'])
            if params['HVACexists'] == "y":
                params['HVACconstant'] = Building['HVACconstant']
                if params['HVACconstant'] == "n":
                    params['HVAClower'] = int(Building['HVAClower'])
                    params['HVACupper'] = int(Building['HVACupper'])
            params["Time"] = setTime()
            params['SVMColumns'] = SVMColumns
            BuildingDataFrame, lat, lon = GenerateBuildingDataframe(**params)
            if Meta == None:
                MetaScaler, Meta, SVM, GRU, XGBoost = LoadModels()
            MetaForecast = Forecast(SizeSortedMeans, BuildingDataFrame, XGBoost, GRU, SVM, Meta, MetaScaler, MinMaxScalerX, MinMaxScalerY, columns, SVMColumns, Ytrain)
            PlottableForecast = pd.Series(MetaForecast)
            plt.figure(figsize=(15, 6))
            plt.plot(PlottableForecast, alpha=0.2, color='blue', label='Hourly consumption')
            plt.plot(PlottableForecast.rolling(window=24).mean(), color='red', linewidth=2, label='Weekly average')
            plt.ylabel("Energy Consumption (kWh)")
            plt.show()

            pd.DataFrame(MetaForecast).to_csv('forecast.csv', index=False)
            pd.DataFrame(PlottableForecast).to_csv('plottable.csv', index=False)

            CalculateCosts(MetaForecast, BuildingDataFrame, lat, lon)

        elif choice == '5':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()