import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow.keras
from tensorflow.keras import layers

ModelPerformanceFilePath = "ModelPerformance.csv"

def preprocessDataset(data: pd.DataFrame, window: int = 12, WeekendToggle: bool = True) -> pd.DataFrame:
    data = data.copy()

    # Smooth columns with numbers
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        filled = data[col].bfill()
        smoothed = filled.rolling(window=window, center=True, min_periods=1).mean()
        data[col] = smoothed.fillna(filled)

    # decision tree can't see the past like GRU can. solution? add columns with values shifted back by one.
    def shiftrow(ColumnName: str, df: pd.DataFrame) -> pd.DataFrame:
        shift = [1, 2, 12, 24]
        for i in shift:
            ColName = f"{ColumnName}Shifted{i}"
            df[ColName] = df[ColumnName].shift(i)
        df = df.dropna().reset_index(drop=True)
        return df

    data = shiftrow("Temperature", data)
    data = shiftrow("Humidity", data)
    data = shiftrow("RenewableEnergy", data)
    data = shiftrow("EnergyConsumption", data)

    def WordsToData(colname, mapping):
        data[colname] = data[colname].replace(mapping)
        #Fill any NA values with int 0.
        data[colname] = pd.to_numeric(data[colname], errors='coerce')
        data[colname] = data[colname].fillna(0).astype(int)

    WordsToData('HVACUsage', {'Off': 0, 'On': 1})
    WordsToData('LightingUsage', {'Off': 0, 'On': 1})
    WordsToData('Holiday', {'No': 0, 'Yes': 1})
    #WordsToData('holidayType', {'No Holiday': 1, 'Country Holiday': 0, 'Term 1 Holiday' : 0, 'Term 2 Holiday': 0, 'Term 3 Holiday' : 0, 'Term 4 Holiday' : 0})
    #WordsToData('season', {'Summer': 0,'Autumn': 1, 'Spring': 2, 'Winter': 3})
    #WordsToData('term', {'Out of Term' : 0, 'Term 1' : 1, 'Term 2' : 2, 'Term 3' : 3, 'Term 4' : 4})
    #WordsToData('dayType', {'Country Holiday': 0, 'Term 1 Holiday' : 0, 'Term 2 Holiday': 0, 'Term 3 Holiday' : 0, 'Term 4 Holiday' : 0, 'Term 1 Weekend': 1, 'Term 2 Weekend': 1, 'Term 3 Weekend': 1, 'Term 4 Weekend': 1, 'Term 1 School Day': 2, 'Term 2 School Day': 2, 'Term 3 School Day': 2, 'Term 4 School Day': 2})
    #WordsToData('schoolDay', {'no': 0, 'yes': 1})

    #weekendtoggle on is always better so this may be redundant, but I will leave it incase its useful on a new dataset.
    if WeekendToggle:
        daymap = {'Monday': 0, 'Tuesday': 0, 'Wednesday': 0, 'Thursday': 0, 'Friday': 0, 'Saturday': 1, 'Sunday': 1}
    else:
        daymap = {'Monday': 1, 'Tuesday': 2, 'Wednesday': 3, 'Thursday': 4, 'Friday': 5, 'Saturday': 6, 'Sunday': 7}
    data['DayOfWeek'] = data['DayOfWeek'].replace(daymap)

    #drop any new NA values that may have occured.
    data = data.dropna().reset_index(drop=True)
    return data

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

def trainDecisionTree(Xtrain, Ytrain, Xtest, Ytest):
    print("\nTraining Decision Tree model...")

    choice = input("Would you like to grid search parameters? [y/n]: ")
    if choice == 'y':
        model = DecisionTreeRegressor(random_state=42)

        GridSearchGrid = {'max_depth': [5, 10, 15, 20, None],
                          'min_samples_split': [2, 5, 10],
                          'min_samples_leaf': [1, 2, 4]}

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
        model = DecisionTreeRegressor(max_depth=5, min_samples_leaf=4, min_samples_split=2,random_state=42)
        model.fit(Xtrain, Ytrain)

    predictions = model.predict(Xtest)

    mse = mean_squared_error(Ytest, predictions)
    mae = mean_absolute_error(Ytest, predictions)
    r2 = r2_score(Ytest, predictions)
    return model, mse, mae, r2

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
        layers.Dense(1),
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
        'best_model.h5', save_best_only=True, monitor='val_loss', mode='min'
    )

    history = model.fit(
        XtrainSeq, YtrainSeq,
        epochs=100,
        batch_size=64,
        validation_split=0.2,
        shuffle=False,
        callbacks=[early_stopping, reduce_lr, model_checkpoint],
        verbose=1
    )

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

def trainMetaLearner(ensDF):
    X = ensDF[['DecisionTree','GRU']]
    Y = ensDF[['Actual']]
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(X, Y, test_size=0.2, random_state=42)

    choice = input("Would you like to grid search parameters? [y/n]: ")
    if choice == 'y':
        MetaModel = Ridge()
        GridSearchGrid = {'alpha': [0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.1, 1.0, 10.0, 15.0, 20.0, 50.0, 75.0, 100.0, 150.0, 200.0]}
        Search = GridSearchCV(
            estimator = MetaModel,
            param_grid = GridSearchGrid,
            cv = 5,
            scoring = 'neg_mean_squared_error')
        Search.fit(Xtrain, Ytrain)
        MetaModel = Search.best_estimator_
        print("\nBest Parameters: " + str(Search.best_params_))
    else:
        MetaModel = Ridge(alpha = 100)
        MetaModel.fit(Xtrain, Ytrain)

    predictions = MetaModel.predict(Xtest)
    mse = mean_squared_error(Ytest, predictions)
    mae = mean_absolute_error(Ytest, predictions)
    r2 = r2_score(Ytest, predictions)
    print(f"\nMeta Model Results:")
    print(f"MSE: {mse}")
    print(f"MAE: {mae}")
    print(f"R2: {r2}")

    plotPredictionsvsReal(Ytest.values.flatten(), predictions)

    return MetaModel

def main():
    # Load raw data
    raw = pd.read_csv("archive/Energy_consumption.csv")
    #other dataset
    #raw = pd.read_csv("archive/other datasets/combined_enhanced.csv")
    PPData = preprocessDataset(raw, window=3, WeekendToggle=True)

    columns = ['Temperature', 'Humidity', 'SquareFootage', 'Occupancy', 'HVACUsage',
        'LightingUsage', 'RenewableEnergy', 'DayOfWeek', 'Holiday',
        'TemperatureShifted1', 'TemperatureShifted2', 'TemperatureShifted12', 'TemperatureShifted24',
        'HumidityShifted1', 'HumidityShifted2', 'HumidityShifted12', 'HumidityShifted24',
        'RenewableEnergyShifted1', 'RenewableEnergyShifted2', 'RenewableEnergyShifted12', 'RenewableEnergyShifted24',
        'EnergyConsumptionShifted1', 'EnergyConsumptionShifted2', 'EnergyConsumptionShifted12',
        'EnergyConsumptionShifted24'
    ]
    #columns = ['month','weekday','holidayType','hour','season','term','dayType','schoolDay']
    X = PPData[columns]
    y = PPData['EnergyConsumption'].values.reshape(-1, 1)  # 2D for scaler
    #y = PPData['kWh'].values.reshape(-1, 1)

    # scale so the AI can use
    MinMaxScalerX = preprocessing.MinMaxScaler()
    MinMaxScalerY = preprocessing.MinMaxScaler()
    Xscaled = MinMaxScalerX.fit_transform(X)
    Yscaled = MinMaxScalerY.fit_transform(y)
    #apply to dataframe
    Xdf = pd.DataFrame(Xscaled, columns=X.columns)
    Yflat = Yscaled.flatten()

    #no shuffle because time series
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(Xdf, Yflat, test_size=0.2, random_state=42, shuffle=False)

    # Make GRU sequences
    samples = 24
    Xsequences = []
    Ysequences = []
    for i in range(len(Xscaled) - samples):
        Xsequences.append(Xscaled[i:(i + samples)])
        Ysequences.append(Yscaled[i + samples - 1][0])
    Xsequences = np.array(Xsequences)
    Ysequences = np.array(Ysequences)

    Size = int(len(Xsequences) * 0.8)
    XtrainSeq, XtestSeq = Xsequences[:Size], Xsequences[Size:]
    YtrainSeq, YtestSeq = Ysequences[:Size], Ysequences[Size:]

    #initialise the ensemble data frame
    ensDF = pd.DataFrame()
    #add the test data to the ensDF straight away. we scale it now to fit the other data.
    ensDF['Actual'] = MinMaxScalerY.inverse_transform(Ytest.reshape(-1, 1)).flatten()
    DecisionTreeAdded = False
    GRUAdded = False

    while True:
        print("\n=== Energy Consumption Prediction Model ===")
        print("1. Train and evaluate Decision Tree model")
        print("2. Train and evaluate GRU model")
        print("3. View model performance metrics")
        print("4. View current contents of ensemble Dataset")
        print("5. Train and evaluate Meta Learner")
        print("6. Exit")

        choice = input("Enter your choice (1-6): ").strip()
        if choice == '1':
            model, mse, mae, r2 = trainDecisionTree(Xtrain, Ytrain, Xtest, Ytest)
            print(ensDF)
            predictions = model.predict(Xtest)
            print(f"\nDecision Tree Results:\nMSE: {mse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")
            if hasattr(model, 'feature_importances_'):
                choice = input("would you like to see decision tree analasis of variables' importance in the dataset? (y/n, no error checking): ")
                if choice == "y":
                    plt.figure(figsize=(12, 6))
                    fi = model.feature_importances_
                    sorted_idx = np.argsort(fi)
                    pos = np.arange(sorted_idx.shape[0]) + .5
                    plt.barh(pos, fi[sorted_idx], align='center')
                    plt.yticks(pos, np.array(Xdf.columns)[sorted_idx])
                    plt.title('Feature Importance (Decision Tree)')
                    plt.tight_layout()
                    plt.show()
            plotPredictionsvsReal(Ytest, predictions)

            if DecisionTreeAdded == False:
                DecisionTreeAdded = True
                #because GRU data is different, if it runs first the dataset will be shorter. to stop a crash, detect and trim the data to fit if this is the case.
                RescaledPredictions = MinMaxScalerY.inverse_transform(predictions.reshape(-1, 1)).flatten()
                diff = len(RescaledPredictions) - len(ensDF)
                if diff == 0:
                    ensDF['DecisionTree'] = RescaledPredictions
                elif diff > 0:
                    ensDF['DecisionTree'] = RescaledPredictions[diff:]

            input("Press Enter to continue...")

        elif choice == '2':
            model, mse, mae, r2, history, YtestOG, PredictionsOG = trainGRU(XtrainSeq, YtrainSeq, XtestSeq, YtestSeq, MinMaxScalerY)

            # Plot predictions vs actual
            plotPredictionsvsReal(YtestOG,PredictionsOG)

            print(f"\nGRU Model Results:\nMSE: {mse:.4f}\nMAE: {mae:.4f}\nR²: {r2:.4f}")

            if GRUAdded == False:
                GRUAdded = True
                #gru's window means the first few values aren't counted so the dataset length doesn't match. trim the data to match.
                CurrentLength = len(ensDF)
                GRULength = len(PredictionsOG)
                if GRULength < CurrentLength:
                    ensDF = ensDF.iloc[-GRULength:].copy()
                    # Keep only the last N rows

                ensDF['GRU'] = PredictionsOG

            TestingMenu(mse, mae, r2)
            input("Press Enter to continue...")

        elif choice == '3':
            PrintModelPerformance()
            input("\nPress Enter to continue...")

        elif choice == '4':
            print(ensDF)
            input("\nPress Enter to continue...")

        elif choice == '5':
            trainMetaLearner(ensDF)
            input("\nPress Enter to continue...")

        elif choice == '6':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()