# CourtValue
2024–25 NBA front office analytics. Run in Python 3.11 or 3.12.

## Local setup
Extract ZIP, open a terminal in CourtValue, run `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`. Open the displayed localhost URL.

## Groq
Sign in at https://console.groq.com/keys and create a key. Create `.streamlit/secrets.toml` locally with `GROQ_API_KEY = "YOUR_KEY"` (replace privately). Never commit it. In GM Assistant click List available models and enter a tool-capable model ID; consult https://console.groq.com/docs/tool-use. Authentication errors: check key; invalid model: choose supported ID; rate limits: wait and retry. The other pages do not require a key.

## Deployment
Create a GitHub repository and upload app.py, core.py, chatbot.py, requirements.txt, data/, .streamlit/config.toml and .gitignore, preserving paths. Do not upload secrets. At https://share.streamlit.io/ connect GitHub, create an app from your repository and select app.py. Add GROQ_API_KEY in advanced settings/secrets. Deploy. Review logs if startup fails, check dependencies and filenames, commit fixes to redeploy. Documentation: https://docs.streamlit.io/deploy/streamlit-community-cloud

## Method
Salary in millions. Fixed model hyperparameters; nested five-fold model selection using inner four-fold MAE, outer predictions for valuation. Individual model scores use common five-fold splits. Log predictions are inverse-transformed and clipped at zero. No salary-derived features. Final-team assignments supplied by user; not independently game-log verified. Represented salaries are not official payroll. Simulator is not a trade machine. Historical performance and salary are contemporaneous, not prospective forecasts.
