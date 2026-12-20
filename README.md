---
title: Football Player Market Value Predictor
emoji: ⚽
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
python_version: 3.11
---

# Football Player Market Value Prediction

An educational machine-learning project that predicts a football player's estimated market value in euros. The notebook compares Linear Regression, Random Forest, and Gradient Boosting; the web demo uses the Gradient Boosting model selected in the notebook.

- **Group:** Moaad LEBOUY, Yassine TALBI, and Mendoun Ismail
- **Supervisor:** Prof. M'barek Iaousse
- **Module:** Machine Learning — EST Casablanca, Licence DBT-DAIA

## Try the web app

Once deployed to Hugging Face Spaces, add the Space URL here:

**Live app:** _deployment link to be added_

## Project files

- `Football_Market_Value_Prediction.ipynb` — full analysis, preprocessing, model comparison, evaluation, and original Gradio demo.
- `app.py` — standalone Gradio application. It downloads the public dataset and trains the selected model when the app starts.
- `requirements.txt` — Python dependencies.

## Run locally

Python 3.11 is recommended. The first run downloads the public Kaggle dataset and trains the model, so startup may take a few minutes.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio in your browser.

## Deploy to Hugging Face Spaces

GitHub stores the project code; Hugging Face Spaces runs the Gradio app.

1. Create a new **Gradio** Space at [huggingface.co/new-space](https://huggingface.co/new-space).
2. In this repository's directory, install Gradio if needed and run `gradio deploy`.
3. Follow the prompts to sign in and choose the Space you created. Alternatively, push `app.py`, `requirements.txt`, and this README to the Space's Git repository.
4. Add the resulting Space URL to the **Live app** link above.

The app trains on startup using the public `davidcariboo/player-scores` Kaggle dataset. Its first startup can take a few minutes.

## Data and method

- **Dataset:** [Transfermarkt player-scores on Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores)
- **Task:** supervised regression; target is `market_value_in_eur`.
- **Features:** age, height, years remaining on contract, career games/goals/assists/minutes, position, and domestic competition.
- **Preprocessing:** median imputation and standardization for numerical features; imputation and one-hot encoding for categorical features.
- **Target transformation:** `log1p` during training; predictions are converted back to euros.
- **Leakage precaution:** `highest_market_value_in_eur` is excluded because it can reveal the target.

Market values and performance totals may not refer to precisely aligned dates. The estimates are for demonstration only, not official valuations or financial advice. Feature importance indicates how the fitted model uses features; it does not establish causation.

## Project team and supervision

- Moaad LEBOUY
- Yassine TALBI
- Mendoun Ismail
- **Supervisor:** Prof. M'barek Iaousse (GitHub collaborator)
