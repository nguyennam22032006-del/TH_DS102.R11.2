import numpy as np
from Linear_Regression import LinearRegression
import pandas as pd
import seaborn as sns

from matplotlib import pyplot as plt
def organise_data(data: pd.DataFrame):
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]
    
    X = np.array(X)
    y = np.array(y)
    return (X, y)

def convert_month2int(month: str) -> int:
    month_dict= {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12

    }
    return month_dict[month]

def convert_date2int(date: str) -> int:
    date_dict = {
        "sun": 1,
        "mon": 2,
        "tue": 3,
        "wed": 4,
        "thu": 5,
        "fri": 6,
        "sat": 7
    }
    return date_dict[date]

def preprocess_data(df: pd.DataFrame):
    df["month"] = df["month"].map(convert_month2int)
    df["day"] = df["day"].map(convert_date2int)

    return df


if __name__ == "__main__":
    data = pd.read_csv("Buoi_3/forestfires.csv")
    data = preprocess_data(data)
    data = data.sample(frac = 1, ignore_index= True, random_state=42)


    train_data = data.iloc[:414]
    test_data = data.iloc[414:]

    X_train, y_train = organise_data(train_data)
    X_test, y_test = organise_data(test_data)

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    y_predicted = lr_model.predict(X_test)
    rmse = lr_model.evaluate(y_test, y_predicted)

    print("Original data RMSE: ", rmse)

    selected_variables = train_data.columns[:-1].tolist()
    selected_X = train_data[selected_variables].to_numpy()
    corr = np.corrcoef(selected_X.T)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, xticklabels=selected_variables, yticklabels=selected_variables)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("heatmap.png", dpi=300, bbox_inches="tight")
  

    columns_to_drop = []
    for j in range(len(selected_variables)):
        for i in range(j):
            if selected_variables[i] not in columns_to_drop and abs(corr[i, j]) > 0.8:
                columns_to_drop.append(selected_variables[j])
                break

    train_data = train_data.drop(columns=columns_to_drop)
    test_data = test_data.drop(columns=columns_to_drop)

    X_train, y_train = organise_data(train_data)
    X_test, y_test = organise_data(test_data)

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    y_predicted = lr_model.predict(X_test)
    rmse = lr_model.evaluate(y_test, y_predicted)

    print("Removed columns (absolute correlation > 0.8): ", columns_to_drop)
    print("Preprocessed data RMSE: ", rmse)

    
