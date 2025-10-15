import os
import shutil
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

DATA_DIR = "./nba_data"
KAGGLE_JSON_PATH = "./kaggle.json" 
TEAM_CSV = "TeamStatistics.csv"     

# Load CSV
df = pd.read_csv(os.path.join(DATA_DIR, TEAM_CSV))

# Get regular season games from last 2 seasons
df['gameDate'] = pd.to_datetime(df['gameDate'])

start_2023_24 = datetime(2023, 10, 23)
end_2023_24 = datetime(2024, 4, 16)
start_2024_25 = datetime(2024, 10, 21)
end_2024_25 = datetime(2025, 4, 15)

filtered_df = df[
    ((df['gameDate'] >= start_2023_24) & (df['gameDate'] <= end_2023_24)) |
    ((df['gameDate'] >= start_2024_25) & (df['gameDate'] <= end_2024_25))
].copy()


# Add advanced stats to data frame
filtered_df["poss"] = (filtered_df["fieldGoalsAttempted"] - filtered_df.get("reboundsOffensive", 0) 
                        + filtered_df.get("turnovers", 0) + 0.44 * filtered_df.get("freeThrowsAttempted", 0))
filtered_df["ortg"] = (filtered_df.get("teamScore", filtered_df.get("Points", 0)) / filtered_df["poss"]) * 100
filtered_df["drtg"] = (filtered_df.get("opponentScore", filtered_df.get("OpponentPoints", 0)) / filtered_df["poss"]) * 100
filtered_df["net_rtg"] = filtered_df["ortg"] - filtered_df["drtg"]
filtered_df["efg"] = (filtered_df["fieldGoalsMade"] + 0.5 * filtered_df["threePointersMade"]) / filtered_df["fieldGoalsAttempted"]
filtered_df["tov_pct"] = filtered_df.get("turnovers", 0) / filtered_df["poss"]
filtered_df["ftr"] = filtered_df.get("freeThrowsAttempted", 0) / filtered_df["fieldGoalsAttempted"]
filtered_df["ts%"] = (filtered_df.get("teamScore", 0) / 
                    (2 * (filtered_df["fieldGoalsAttempted"] + 0.44 * filtered_df.get("freeThrowsAttempted", 0)))
                    )
filtered_df['restDays'] = filtered_df.groupby('teamName')['gameDate'].diff().dt.days
# to handle first games of season, set a default value
filtered_df['restDays'] = filtered_df['restDays'].fillna(3)
filtered_df.loc[filtered_df["restDays"] > 30, "restDays"] = 3

filtered_df = filtered_df.sort_values(["teamName", "gameDate"])

rolling_stats = ["efg", "tov_pct", "ftr", "net_rtg", "reboundsOffensive",
            "threePointersMade", "plusMinusPoints", "seasonWins", "seasonLosses", "ts%", "poss"]

for stat in rolling_stats:
    if stat in filtered_df.columns:
        filtered_df[f"{stat}_roll10"] = (
            filtered_df.groupby("teamName")[stat]
                .transform(lambda x: x.shift().rolling(20, min_periods=3).mean())
    )

if "seasonWins_roll10" in filtered_df.columns and "seasonLosses_roll10" in filtered_df.columns:
    filtered_df["win%_roll10"] = filtered_df["seasonWins_roll10"] / filtered_df["seasonLosses_roll10"]

# add opponent stats and merge
opponent_stats = filtered_df[["gameId", "teamName"] + [f"{stat}_roll10" for stat in rolling_stats if f"{stat}_roll10" in filtered_df.columns]]

filtered_df = filtered_df.merge(
    opponent_stats,
    left_on=["gameId", "opponentTeamName"],
    right_on=["gameId", "teamName"],
    suffixes=("", "_opp"),
    how="left"
)

differential_features = ["efg", "net_rtg", "tov_pct", "reboundsOffensive", "threePointersMade"]
for stat in differential_features:
    if f"{stat}_roll10" in filtered_df.columns and f"{stat}_roll10_opp" in filtered_df.columns:
        filtered_df[f"{stat}_diff"] = filtered_df[f"{stat}_roll10"] - filtered_df[f"{stat}_roll10_opp"]

# choose predictors to use
predictors = ["efg_roll10", "tov_pct_roll10", "ftr_roll10", "net_rtg_roll10", "reboundsOffensive_roll10", "home", "ts%_roll10",
             "threePointersMade_roll10", "plusMinusPoints_roll10", "restDays", "efg_roll10_opp", "net_rtg_roll10_opp", "tov_pct_roll10_opp",
             # Differentials
             "efg_diff", "net_rtg_diff", "tov_pct_diff"]

filtered_df = filtered_df.dropna(subset=predictors)

X = filtered_df[predictors]
y = filtered_df["win"]


filtered_df = filtered_df.sort_values("gameDate")

# Use 80% earliest games for training, 20% latest for testing
split_idx = int(len(filtered_df) * 0.8)
train_df = filtered_df.iloc[:split_idx]
test_df = filtered_df.iloc[split_idx:]

X_train, y_train = train_df[predictors], train_df["win"]
X_test, y_test = test_df[predictors], test_df["win"]

rf = RandomForestClassifier(n_estimators=200, random_state=42, min_samples_split=10)
rf.fit(X_train, y_train)

preds = rf.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Random Forest Accuracy: {acc:.8f}")

print("Feature importances:")
importances_df = pd.DataFrame({
    "feature": predictors,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)
print(importances_df)

print("Confusion matrix:")
print(confusion_matrix(y_test, preds))
