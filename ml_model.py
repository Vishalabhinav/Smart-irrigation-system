# ml_model.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train_predict_model(df, threshold):
    """
    Trains a model to predict if next moisture value will be < threshold
    """

    if len(df) < 5:
        return None, "❌ Not enough data to train model."

    # Create target: Will next moisture be below threshold?
    df["Next Moisture"] = df["Moisture"].shift(-1)
    df["Will Be Dry"] = (df["Next Moisture"] < threshold).astype(int)
    df.dropna(inplace=True)

    X = df[["Moisture"]]
    y = df["Will Be Dry"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=0)
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)
    return model, f"✅ Model trained. Accuracy: {score:.2%}"
