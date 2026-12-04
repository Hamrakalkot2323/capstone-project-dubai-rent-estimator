# Dubai Neighborhood & Rent Estimator + Guide

A beginner-friendly Streamlit university capstone combining a Random Forest rent estimator with a retrieval-augmented neighborhood guide.

## Important data notice

`data/rent_dataset.csv` is **labelled synthetic sample data for testing the ML pipeline**. It is not genuine Dubai market data and must not be presented as real rental evidence. Replace it with a properly licensed public dataset using the same required column names.

## Features

- Rental prediction with preprocessing, fixed random seed, MAE/RMSE/R², and Joblib serialization.
- TXT/PDF guide loading, overlapping chunks, local Sentence Transformers embeddings, and ChromaDB retrieval.
- Azure OpenAI generation with an explicit local fallback.
- Source citations and basic prompt-injection filtering.
- Streamlit dashboard and pytest CI.

## Folder structure

```text
app.py
data/rent_dataset.csv
data/neighborhood_guides/
src/
tests/
models/
docs/
.github/workflows/ci.yml
```

## Local setup

Python 3.11 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The app trains the model automatically if `models/rent_model.joblib` is missing.

## Manual model training

```powershell
python src/train_model.py
```

This writes `models/rent_model.joblib` and `models/evaluation_metrics.json`.

## Add a real public rental dataset

1. Obtain a public or institutionally approved dataset with a Dubai rental license that permits this use.
2. Replace `data/rent_dataset.csv`.
3. Keep these exact columns:
   `Neighborhood`, `PropertyType`, `Bedrooms`, `Bathrooms`, `SizeSqFt`, `AnnualRentAED`.
4. Remove or anonymize any sensitive fields.
5. Retrain with `python src/train_model.py`.

Do not add restricted, scraped, or personally identifiable data.

## Add neighborhood guides

Place `.txt` or `.pdf` files in `data/neighborhood_guides/`. PDFs are parsed page by page. Delete or rename `chroma_db/` after changing guide content so the collection is rebuilt.

## Azure OpenAI configuration

The application calls an Azure OpenAI v1 chat endpoint, compatible with GPT-5.2 deployments. An Azure subscription by itself is not enough: create an Azure OpenAI resource, deploy a chat model, and obtain its endpoint, deployment name, and API key from Azure AI Foundry or the Azure portal. Resource and model availability depend on your region and account.

1. Copy `.env.example` to `.env`.
2. Set `AZURE_OPENAI_ENDPOINT` to the endpoint for your Azure OpenAI resource.
3. Set `AZURE_OPENAI_DEPLOYMENT` to the deployment name you chose (not necessarily the model's catalog name; use the name of your GPT-5.2 deployment).
4. Set `AZURE_OPENAI_API_KEY` locally. Keep it private; do not paste it into chat or commit it.
5. Keep the configured API version supported by your Azure resource. Restart Streamlit after editing `.env`.

The `.env` file should look like this, with your own values:

```dotenv
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-local-key
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
```

The v1 endpoint does not use `AZURE_OPENAI_API_VERSION`; an older extra variable in your `.env` is ignored. Never commit `.env`; it is excluded from Git and Docker build context. If Azure endpoint, key, deployment, permissions, or service availability are not correct, the app clearly uses local retrieved guide excerpts instead of implying an Azure response.

## RAG indexing

Indexing happens automatically on the first RAG use. The Sentence Transformer downloads its model when the runtime first initializes; after the local cache is available, subsequent runs are faster.

## Tests

```powershell
pytest -q
```

Tests use mocks and do not require Azure credentials or paid API calls.

## RAG evaluation

The repository includes `data/rag_evaluation.csv` with sample questions and expected source files. Run:

```powershell
python -c "from src.evaluation import evaluate_rag; print(evaluate_rag())"
```

This writes `models/rag_evaluation.json`. Groundedness requires manual review and no score is fabricated.

## Docker

```powershell
docker build -t dubai-rent-estimator .
docker run --rm -p 8501:8501 dubai-rent-estimator
```

For Azure OpenAI from Docker, pass the endpoint, deployment, and key as environment variables. Avoid putting the key directly in shell history; use a secrets manager or a local untracked env file for development:

```powershell
docker run --rm -p 8501:8501 `
  -e AZURE_OPENAI_ENDPOINT `
  -e AZURE_OPENAI_API_KEY `
  -e AZURE_OPENAI_DEPLOYMENT `
  dubai-rent-estimator
```

## Responsible use

The app is a demonstration, not a valuation or legal/real-estate advice system. Predictions and guides require professional and human verification. Retrieved documents are untrusted, no sensitive or PII fields should be used, and UAE PDPL and relevant internal policies should be reviewed before real-world deployment.
