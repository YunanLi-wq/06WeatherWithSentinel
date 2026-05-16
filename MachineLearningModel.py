import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

PreDir = './PredictionDataset/'
dfresult = pd.read_csv(PreDir+'SentinelStage.csv',index_col=0)
df = dfresult.drop(['DaysAfterSowing'],axis=1)
df = df.dropna().reset_index(drop=True)

target = 'Stage'
X = df.drop(target, axis=1)  # Features
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

##############version 2

# dftrain = pd.read_csv(PreDir+'TrainSentinelStage.csv',index_col=0)
# dftest = pd.read_csv(PreDir+'TestSentinelStage.csv',index_col=0)
#
# dftrain = dftrain.drop(['DaysAfterSowing'],axis=1)
# dftrain = dftrain.dropna().reset_index(drop=True)
# dftest = dftest.drop(['DaysAfterSowing'],axis=1)
# dftest = dftest.dropna().reset_index(drop=True)
#
# X_train = dftrain.drop(target, axis=1)
# y_train = dftrain[target]
#
# X_test = dftest.drop(target, axis=1)
# y_test = dftest[target]




models = {
    "Naive Bayes": GaussianNB(),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=10, learning_rate=1.0,
    max_depth=2, random_state=0)
}



results = {}

for name, model in models.items():
    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    correct_predictions = sum(1 for true, pred in zip(y_test, y_pred) if true == pred)
    total_predictions = len(y_pred)
    accuracy = correct_predictions / total_predictions

    # print(f"Accuracy: {accuracy:.2f}")
    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    # Store results
    results[name] = {
        "accuracy": accuracy,
        "report": report
    }
    print(f"{name} - Accuracy: {accuracy:.2f}")
    print(report)
