# Architecture

## System overview

```mermaid
flowchart LR
    U[Streamlit User] --> APP[app.py]
    APP --> ML[Rental preprocessing and Random Forest]
    APP --> RAG[RAG pipeline]
    RAG --> LOAD[TXT/PDF loaders]
    LOAD --> CHUNK[Text chunking]
    CHUNK --> EMB[Sentence Transformer embeddings]
    EMB --> CHROMA[ChromaDB]
    U --> RAG
    RAG --> RET[Similarity retrieval]
    RET --> AZURE[Azure OpenAI]
    RET --> LOCAL[Transparent local fallback]
    AZURE --> U
    LOCAL --> U
```

## ML block

```mermaid
flowchart TD
    CSV[Rental CSV] --> VALIDATE[Required-column validation]
    VALIDATE --> CLEAN[Missing and invalid-value cleaning]
    CLEAN --> SPLIT[80/20 split seed 42]
    SPLIT --> TRAIN[Training-only preprocessing]
    TRAIN --> RF[Random Forest Regressor]
    RF --> JOBLIB[Joblib model]
    SPLIT --> TEST[Test split]
    TEST --> METRIC[MAE RMSE R2]
```

## RAG block

```mermaid
flowchart TD
    DOCS[Neighborhood TXT/PDF] --> EXTRACT[Text extraction]
    EXTRACT --> SANITIZE[Prompt-injection pattern removal]
    SANITIZE --> CHUNK[Overlapping chunks]
    CHUNK --> EMBED[Local embeddings]
    EMBED --> VECTOR[ChromaDB]
    QUESTION[User question] --> QEMBED[Question embedding]
    QEMBED --> RETRIEVE[Top-k retrieval]
    VECTOR --> RETRIEVE
    RETRIEVE --> CONTEXT[Retrieved context and citations]
    CONTEXT --> AZURE[Azure OpenAI if configured]
    CONTEXT --> FALLBACK[Local excerpts if unavailable]
```

## Data flow

1. The user enters property details.
2. A pandas DataFrame is passed to the trained Scikit-learn pipeline.
3. The pipeline applies one-hot encoding and median imputation fitted only on training data.
4. The Random Forest produces an annual AED estimate.
5. For neighborhood questions, guide text is retrieved from ChromaDB.
6. Azure OpenAI receives retrieved context and the question, or local fallback mode returns source excerpts.

## Evaluation

ML evaluation uses held-out test data and reports MAE, RMSE, and R². RAG evaluation measures expected-source retrieval, citation availability, and latency on `data/rag_evaluation.csv`. Groundedness remains a manual review label.

## Ethical and risk controls

| Risk | Mitigation |
|---|---|
| Synthetic rent data mistaken for real data | Clear labels and warning in UI/README |
| Dataset bias | Document representativeness, show limitations, require human review |
| PII or sensitive information | No PII fields; approved public or synthetic data only |
| Hallucination | Grounded Azure OpenAI prompt and insufficient-context statement |
| Prompt injection in documents | Treat retrieved content as untrusted; remove common instruction patterns |
| Unsupported citations | Citations are generated only from retrieved chunk metadata |
| Azure OpenAI unavailable | Transparent local retrieval fallback |
| Credential exposure | Keep the Azure API key in an untracked `.env`/secret store |
| Outdated guide facts | Dated source review and human verification |
| Incorrect legal compliance claims | No compliance claim; PDPL and UAE charter principles require professional review |

## Privacy

The application does not intentionally collect PII. Any deployment logs, chat history, Azure OpenAI usage, or analytics should be reviewed against the UAE Personal Data Protection Law and institutional privacy policy. Azure OpenAI requests transmit the question and retrieved context to the configured Azure resource under its account terms.

## Deployment

Run locally with Streamlit or containerize with Docker. In production, use managed secrets for Azure credentials, restrict network access, add authentication, pin approved model deployments, and configure monitoring and retention policies.
