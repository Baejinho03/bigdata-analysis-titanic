from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv("titanic.csv")

print("데이터 크기:", df.shape)

print("\n컬럼 정보:")
df.info()

print("\n컬럼별 결측치 비율(%):")
print((df.isna().mean() * 100).sort_values(ascending=False).round(2))

print("\n생존 여부 개수:")
print(df["Survived"].value_counts().sort_index())

print("\n생존 여부 비율:")
print(df["Survived"].value_counts(normalize=True).sort_index().round(3))

# 1. Histogram: 나이와 요금 분포
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(data=df, x="Age", hue="Survived", bins=20, kde=True, ax=axes[0])
axes[0].set_title("Age Distribution by Survival")

sns.histplot(data=df, x="Fare", hue="Survived", bins=30, kde=True, ax=axes[1])
axes[1].set_title("Fare Distribution by Survival")

plt.tight_layout()
plt.savefig("eda_histograms.png")
plt.show()


# 2. Boxplot: 생존 여부별 나이와 요금
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x="Survived", y="Age", ax=axes[0])
axes[0].set_title("Age by Survival")

sns.boxplot(data=df, x="Survived", y="Fare", ax=axes[1])
axes[1].set_title("Fare by Survival")

plt.tight_layout()
plt.savefig("eda_boxplots.png")
plt.show()


# 3. Heatmap: 수치형 변수 상관관계
numeric_df = df.drop(columns=["PassengerId"]).select_dtypes(include="number")

plt.figure(figsize=(9, 7))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_heatmap.png")
plt.show()


# 4. Countplot과 Barplot: 타깃 분포와 성별 생존률
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
sns.countplot(data=df, x="Survived", ax=axes[0])
axes[0].set_title("Survival Count")

sns.barplot(data=df, x="Sex", y="Survived", errorbar=None, ax=axes[1])
axes[1].set_title("Survival Rate by Sex")

plt.tight_layout()
plt.savefig("eda_target_sex.png")
plt.show()

# 파생 변수 생성
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

# 이름에서 호칭 추출
df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
df["Title"] = df["Title"].where(
    df["Title"].isin(["Mr", "Mrs", "Miss", "Master"]),
    "Rare"
)

# 나이 구간 생성
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"],
    include_lowest=True
)

print("\n생성한 파생 변수:")
print(df[["FamilySize", "IsAlone", "FarePerPerson", "Title", "AgeGroup"]].head(10))

# 타깃과 모델 입력 변수 분리
y = df["Survived"]

X = df.drop(
    columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"]
)

numeric_features = [
    "Pclass", "Age", "SibSp", "Parch", "Fare",
    "FamilySize", "IsAlone", "FarePerPerson"
]
categorical_features = ["Sex", "Embarked", "Title", "AgeGroup"]

# 같은 데이터 분할로 모든 실험을 비교
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n학습 데이터 크기:", X_train.shape)
print("평가 데이터 크기:", X_test.shape)
print("학습 데이터 생존 비율:")
print(y_train.value_counts(normalize=True).round(3))

# Exp-1 전처리 파이프라인
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )
}

results = []

for model_name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    results.append({
        "실험": "Exp-1",
        "모델": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

print("\nExp-1 성능 결과:")
print(pd.DataFrame(results).round(3).to_string(index=False))

def make_preprocessor(imputation, encoding, scaling):
    numeric_steps = []
    categorical_steps = []

    if imputation is not None:
        numeric_steps.append(
            ("imputer", SimpleImputer(strategy=imputation))
        )
        categorical_steps.append(
            ("imputer", SimpleImputer(strategy="most_frequent"))
        )

    scalers = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler
    }

    if scaling is not None:
        numeric_steps.append(("scaler", scalers[scaling]()))

    if encoding == "onehot":
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    else:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )

    categorical_steps.append(("encoder", encoder))

    numeric_pipeline = (
        Pipeline(numeric_steps) if numeric_steps else "passthrough"
    )
    categorical_pipeline = Pipeline(categorical_steps)

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


# Base, Exp-2, Exp-3 설정
experiment_settings = [
    ("Base", None, "ordinal", None, False),
    ("Exp-2", "median", "ordinal", "minmax", True),
    ("Exp-3", "most_frequent", "onehot", "robust", True)
]

for experiment, imputation, encoding, scaling, use_selection in experiment_settings:
    train_x = X_train.copy()
    test_x = X_test.copy()
    train_y = y_train.copy()
    test_y = y_test.copy()

    # Base는 대치하지 않고 필요한 입력 변수의 결측 행을 제외
    if experiment == "Base":
        train_mask = train_x.notna().all(axis=1)
        test_mask = test_x.notna().all(axis=1)

        train_x = train_x.loc[train_mask]
        train_y = train_y.loc[train_mask]
        test_x = test_x.loc[test_mask]
        test_y = test_y.loc[test_mask]

    current_preprocessor = make_preprocessor(
        imputation, encoding, scaling
    )

    for model_name in ["Logistic Regression", "Random Forest"]:
        if model_name == "Logistic Regression":
            model = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        else:
            model = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42
            )

        steps = [("preprocessor", current_preprocessor)]

        if use_selection:
            selector = SelectKBest(
                lambda features, target: mutual_info_classif(
                    features, target, random_state=42
                ),
                k=10
            )
            steps.append(("selection", selector))

        steps.append(("model", model))
        pipeline = Pipeline(steps)

        pipeline.fit(train_x, train_y)

        predictions = pipeline.predict(test_x)
        probabilities = pipeline.predict_proba(test_x)[:, 1]

        results.append({
            "실험": experiment,
            "모델": model_name,
            "Accuracy": accuracy_score(test_y, predictions),
            "Precision": precision_score(
                test_y, predictions, zero_division=0
            ),
            "Recall": recall_score(
                test_y, predictions, zero_division=0
            ),
            "F1": f1_score(test_y, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(test_y, probabilities)
        })

print("\n전체 실험 성능 결과:")
print(pd.DataFrame(results).round(3).to_string(index=False))

# Exp-1에서 변수 선택 전후 비교
for model_name in ["Logistic Regression", "Random Forest"]:
    for use_selection in [False, True]:
        current_preprocessor = make_preprocessor(
            "mean", "onehot", "standard"
        )

        steps = [("preprocessor", current_preprocessor)]

        if use_selection:
            selector = SelectKBest(
                lambda features, target: mutual_info_classif(
                    features, target, random_state=42
                ),
                k=10
            )
            steps.append(("selection", selector))

        if model_name == "Logistic Regression":
            model = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        else:
            model = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42
            )

        steps.append(("model", model))
        pipeline = Pipeline(steps)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        selection_name = "Top-10 선택" if use_selection else "전체 특성"

        results.append({
            "실험": "Exp-1 변수 선택 비교",
            "모델": f"{model_name} / {selection_name}",
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        })

# 전체 결과 저장
results_df = pd.DataFrame(results)
results_df.to_csv(
    "experiment_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n변수 선택 전후 및 전체 실험 결과:")
print(results_df.round(3).to_string(index=False))
print("\nexperiment_results.csv로 결과를 저장했어.")

# 같은 Exp-1 조건으로 원본 변수만 사용한 성능 측정
original_numeric = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
original_categorical = ["Sex", "Embarked"]

original_X = df[original_numeric + original_categorical]
original_X_train = original_X.loc[X_train.index]
original_X_test = original_X.loc[X_test.index]

original_preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ]), original_numeric),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ]), original_categorical)
])

for model_name in ["Logistic Regression", "Random Forest"]:
    if model_name == "Logistic Regression":
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    else:
        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42
        )

    pipeline = Pipeline([
        ("preprocessor", original_preprocessor),
        ("model", model)
    ])

    pipeline.fit(original_X_train, y_train)
    predictions = pipeline.predict(original_X_test)
    probabilities = pipeline.predict_proba(original_X_test)[:, 1]

    results.append({
        "실험": "원본 변수만 사용",
        "모델": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

results_df = pd.DataFrame(results)
results_df.to_csv(
    "experiment_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n파생 변수 효과 비교:")
print(
    results_df[
        results_df["실험"].isin(["Exp-1", "원본 변수만 사용"])
    ].round(3).to_string(index=False)
)