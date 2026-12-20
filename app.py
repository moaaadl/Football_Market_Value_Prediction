"""Gradio application for football player market-value estimation.

The app downloads the public Transfermarkt player-scores dataset, prepares the
same features as the notebook, and trains the selected Gradient Boosting model
on startup. The held-out test split is kept for the metrics shown in the UI.
"""

from functools import lru_cache

import gradio as gr
import kagglehub
import numpy as np
import pandas as pd
from kagglehub import KaggleDatasetAdapter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET = "davidcariboo/player-scores"
NUM_FEATURES = [
    "age",
    "height_in_cm",
    "contract_years_left",
    "games",
    "goals",
    "assists",
    "minutes",
]
CAT_FEATURES = ["position", "league"]
TARGET = "market_value_in_eur"


def format_euros(value: float) -> str:
    if value >= 1_000_000:
        return f"€{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"€{value / 1_000:.0f}K"
    return f"€{value:.0f}"


@lru_cache(maxsize=1)
def load_and_train():
    """Load public data and fit the notebook's selected Gradient Boosting model."""
    players = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS, DATASET, "players.csv"
    )
    appearances = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS, DATASET, "appearances.csv"
    )

    df = players.dropna(subset=[TARGET]).copy()
    df = df[df[TARGET] > 0]
    df = df[df["last_season"] >= df["last_season"].max() - 1]
    df = df.drop_duplicates(subset="player_id")

    df.loc[(df["height_in_cm"] < 140) | (df["height_in_cm"] > 220), "height_in_cm"] = np.nan

    today = pd.Timestamp.today().normalize()
    df["age"] = (
        (today - pd.to_datetime(df["date_of_birth"], errors="coerce")).dt.days
        / 365.25
    ).round(1)
    df["contract_years_left"] = (
        (
            pd.to_datetime(df["contract_expiration_date"], errors="coerce") - today
        ).dt.days
        / 365.25
    ).clip(lower=0).round(1)
    df["league"] = df["current_club_domestic_competition_id"]

    stats = (
        appearances.groupby("player_id")
        .agg(
            games=("appearance_id", "count"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            minutes=("minutes_played", "sum"),
        )
        .reset_index()
    )
    df = df.merge(stats, on="player_id", how="left")

    data = (
        df[NUM_FEATURES + CAT_FEATURES + [TARGET]]
        .dropna(subset=["age"])
        .reset_index(drop=True)
    )
    data[["games", "goals", "assists", "minutes", "contract_years_left"]] = (
        data[["games", "goals", "assists", "minutes", "contract_years_left"]]
        .fillna(0)
    )

    X = data[NUM_FEATURES + CAT_FEATURES]
    y = np.log1p(data[TARGET])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_pipe, NUM_FEATURES),
            ("cat", categorical_pipe, CAT_FEATURES),
        ]
    )
    model = Pipeline(
        [
            ("prep", preprocessor),
            (
                "model",
                GradientBoostingRegressor(n_estimators=100, random_state=42),
            ),
        ]
    )
    model.fit(X_train, y_train)

    pred_log = model.predict(X_test)
    pred_eur = np.expm1(np.clip(pred_log, 0, None))
    actual_eur = np.expm1(y_test)
    metrics = {
        "players": len(data),
        "test_r2_log": r2_score(y_test, pred_log),
        "mae_eur": mean_absolute_error(actual_eur, pred_eur),
        "rmse_eur": np.sqrt(mean_squared_error(actual_eur, pred_eur)),
    }

    positions = sorted(data["position"].dropna().unique().tolist())
    leagues = sorted(data["league"].dropna().unique().tolist())
    return model, positions, leagues, metrics


def predict_value(age, height, contract_years, games, goals, assists, minutes, position, league):
    model, _, _, _ = load_and_train()
    row = pd.DataFrame(
        [
            {
                "age": age,
                "height_in_cm": height,
                "contract_years_left": contract_years,
                "games": games,
                "goals": goals,
                "assists": assists,
                "minutes": minutes,
                "position": position,
                "league": league,
            }
        ]
    )
    pred_log = model.predict(row)[0]
    value = float(np.expm1(max(0.0, pred_log)))
    return f"Estimated market value: {format_euros(value)} (about €{value:,.0f})"


def build_app():
    model, positions, leagues, metrics = load_and_train()
    default_position = "Attack" if "Attack" in positions else positions[0]
    default_league = "GB1" if "GB1" in leagues else leagues[0]

    with gr.Blocks(title="Football Player Market Value Predictor") as app:
        gr.Markdown(
            "# ⚽ Football Player Market Value Predictor\n"
            "Estimate a player's market value from age, position, league, contract, "
            "and career statistics. This is an educational ML project—not an "
            "official valuation."
        )
        gr.Markdown(
            f"**Model:** Gradient Boosting · **Players:** {metrics['players']:,} · "
            f"**Test R² (log scale):** {metrics['test_r2_log']:.3f} · "
            f"**Test MAE:** {format_euros(metrics['mae_eur'])} · "
            f"**Test RMSE:** {format_euros(metrics['rmse_eur'])}"
        )
        with gr.Row():
            with gr.Column():
                age = gr.Slider(16, 42, value=23, step=1, label="Age")
                height = gr.Slider(150, 210, value=180, step=1, label="Height (cm)")
                contract_years = gr.Slider(
                    0, 6, value=3, step=0.5, label="Contract years left"
                )
                position = gr.Dropdown(
                    positions, value=default_position, label="Position"
                )
                league = gr.Dropdown(
                    leagues,
                    value=default_league,
                    label="League (e.g. GB1, ES1, L1)",
                )
            with gr.Column():
                games = gr.Number(value=150, minimum=0, label="Career games")
                goals = gr.Number(value=40, minimum=0, label="Career goals")
                assists = gr.Number(value=20, minimum=0, label="Career assists")
                minutes = gr.Number(value=10_000, minimum=0, label="Career minutes")
                predict_button = gr.Button("Estimate market value", variant="primary")
                result = gr.Textbox(label="Estimated value", interactive=False)

        predict_button.click(
            fn=predict_value,
            inputs=[
                age,
                height,
                contract_years,
                games,
                goals,
                assists,
                minutes,
                position,
                league,
            ],
            outputs=result,
        )
        gr.Markdown(
            "**Data:** Transfermarkt player-scores dataset via Kaggle. "
            "Career totals and market values have limitations; predictions are "
            "approximate and should not be used for financial decisions."
        )
    return app


app = build_app()

if __name__ == "__main__":
    app.launch()
