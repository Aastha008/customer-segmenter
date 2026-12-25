# Customer Segmenter

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI Build](https://img.shields.io/badge/build-passing-brightgreen.svg)](https://github.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A production-grade machine learning microservice designed for automated customer behavioral clustering and persona profiling. **Customer Segmenter** ingests raw transactional order histories, computes Recency, Frequency, and Monetary (RFM) value metrics, automatically determines optimal cluster configurations using Silhouette score optimization, and serves low-latency REST endpoints for real-time persona assignment.

---

## Problem Statement & Target Audience

### The Problem
Growth and marketing teams frequently rely on static, rule-based audience segmentation (e.g., manual thresholding for "VIP" vs. "Churn Risk"). These legacy frameworks present several critical flaws:
- **Rule Rigidity:** Incapable of adapting as macro consumer purchasing behaviors shift over time.
- **High Dimensional Blindspots:** Fail to uncover non-obvious, multi-dimensional purchasing patterns across varied product catalog dynamics.
- **Operational Friction:** Require manual SQL scripts and spreadsheet modeling, leading to outdated target segments and slow campaign execution.

### Target Audience
- **E-Commerce & Retail Platforms:** Product and analytics teams seeking automated, real-time user segmenting at checkout or user login.
- **Growth & Performance Marketers:** Dynamic audience targeting for personalized email campaigns, push notifications, and promotional incentives.
- **Data Engineering & ML Teams:** Developers looking for a modular, standalone RFM transformation and clustering microservice ready for containerized deployment.

---

## Key Features

- **Automated RFM Pipeline Engine:** Transforms raw transaction logs into standardized Recency, Frequency, and Monetary (RFM) feature spaces with integrated standard scaling.
- **Unsupervised K-Means Cluster Optimization:** Evaluates candidate cluster parameters ($k_{min}$ to $k_{max}$) via Silhouette score analysis to dynamically select the mathematical optimal number of customer personas.
- **High-Performance FastAPI Server:** Production-ready endpoints supporting dataset ingest, dynamic retrains, asynchronous prediction batches, and real-time single-profile classification.
- **Model Registry & Persistence Management:** Atomic model artifact serialization via `Joblib` with strict data contract enforcement using dynamic `Pydantic` domain schemas.

---

## Architecture & System Design

The microservice follows a clean architecture model separating domain contracts, machine learning computational pipelines, routing, and lifecycle orchestrations.

```
       +-----------------------------------------------------------+
       |                  Client Ingestion Layer                   |
       |     (CSV Upload / JSON Payloads / Event Stream API)       |
       +-----------------------------+-----------------------------+
                                     |
                                     v
       +-----------------------------------------------------------+
       |                FastAPI Router Layer (api.py)              |
       |  - Dataset Processing  - Single/Batch Inferences          |
       |  - Model Retraining    - Registry & Health Inspection     |
       +-----------------------------+-----------------------------+
                                     |
             +-----------------------+-----------------------+
             |                                               |
             v                                               v
+--------------------------+                   +---------------------------+
| Domain Schemas (models.py|                   | Core ML Engine (core.py)  |
| - Raw Transactions       |                   | - RFM Metric Computation  |
| - RFM Vectors            |                   | - StandardScaler Scaling  |
| - Prediction Contracts   |                   | - Candidate K-Means Grid  |
+--------------------------+                   | - Silhouette Scoring      |
                                               +-------------+-------------+
                                                             |
                                                             v
                                               +---------------------------+
                                               | Model Registry (Joblib)   |
                                               | - Artifact Persistence    |
                                               | - Metadata Versioning     |
                                               +---------------------------+
```

### Module Breakdown

| File Module | Operational Purpose |
| :--- | :--- |
| `src/models.py` | Defines Pydantic data domain models for raw transaction ingestion, RFM feature representations, hyperparameter training configurations, evaluation score metrics, and persona output responses. |
| `src/core.py` | Contains the core data engineering and ML pipeline logic: computes RFM aggregations from raw orders, scales data via `StandardScaler`, performs grid search over $k$-clusters using Silhouette score metrics, and manages disk serialization/registry of ML models. |
| `src/api.py` | Implements FastAPI endpoints handling model lifecycle execution (training triggers, inference calls, metric computations, and registry inspect operations). |
| `src/main.py` | Application entrypoint configuring CORS middleware, lifespan events, automated model artifact preloading on server boot, and Uvicorn server execution parameters. |

---

## Technology Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development runtime environment |
| **Framework** | FastAPI | High-performance asynchronous Web framework |
| **ML Framework** | Scikit-Learn | K-Means clustering, Silhouette score metrics, Standard Scaling |
| **Data Processing** | Pandas | Tabular data manipulation and aggregate vector transformations |
| **Validation** | Pydantic v2 | Data serialization and structural schema validation |
| **Persistence** | Joblib | Model artifact binary serialization and state registry |
| **Visualization** | Matplotlib | Silhouette analysis plots & distribution rendering |
| **Server Engine** | Uvicorn | ASGI web server for production runtime |
| **Testing** | Pytest | Unit and API integration test suite execution |

---

## Installation & Virtual Environment Setup

### Prerequisites
- Python 3.10 or higher installed on your local environment.
- `git` version control tool.

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/daily-project-factory/customer-segmenter.git
   cd customer-segmenter
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate

   # On Windows
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Environment Variables Configuration

Create a `.env` configuration file in the project root based on `.env.example`:

```bash
cp .env.example .env
```

### Supported Configuration Key Settings

```env
# Application Host Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG_MODE=False

# Model Artifact Storage Directory
MODEL_STORE_DIR=models/registry

# K-Means Cluster Search Hyperparameters
DEFAULT_K_MIN=2
DEFAULT_K_MAX=10

# Security Settings
CORS_ORIGINS=["*"]
```

---

## Usage: CLI Commands & API Endpoints

### 1. Running the Microservice Engine

Launch the Uvicorn application server directly using `main.py`:

```bash
python -m src.main
```

Alternatively, run via direct Uvicorn CLI command:

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

Once running, interactive API documentation is accessible at:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc UI:** `http://localhost:8000/redoc`

---

### 2. Microservice REST Endpoints

#### A. Service Health Check
- **Endpoint:** `GET /health`
- **Description:** Verifies service operational status and loaded model availability.
- **Request Example:**
  ```bash
  curl -X GET "http://localhost:8000/health"
  ```
- **Response `200 OK`:**
  ```json
  {
    "status": "healthy",
    "model_loaded": true,
    "active_model_version": "v1.0.0"
  }
  ```

---

#### B. Compute RFM Features
- **Endpoint:** `POST /api/v1/rfm/extract`
- **Description:** Transforms raw transactional records into calculated RFM metric aggregates.
- **Request Example:**
  ```bash
  curl -X POST "http://localhost:8000/api/v1/rfm/extract" \
       -H "Content-Type: application/json" \
       -d '[
             {
               "customer_id": "CUST_101",
               "transaction_date": "2023-10-01T14:20:00",
               "amount": 150.50
             },
             {
               "customer_id": "CUST_101",
               "transaction_date": "2023-10-15T09:10:00",
               "amount": 89.99
             }
           ]'
  ```
- **Response `200 OK`:**
  ```json
  [
    {
      "customer_id": "CUST_101",
      "recency": 12,
      "frequency": 2,
      "monetary": 240.49
    }
  ]
  ```

---

#### C. Train Clustering Model
- **Endpoint:** `POST /api/v1/model/train`
- **Description:** Initiates dynamic model training using tabular RFM data vectors. Evaluates $k$-clusters between `k_min` and `k_max` using Silhouette scoring.
- **Request Example:**
  ```bash
  curl -X POST "http://localhost:8000/api/v1/model/train" \
       -H "Content-Type: application/json" \
       -d '{
             "k_min": 2,
             "k_max": 6,
             "rfm_data": [
               {"customer_id": "CUST_101", "recency": 5, "frequency": 12, "monetary": 1250.00},
               {"customer_id": "CUST_102", "recency": 180, "frequency": 1, "monetary": 25.00},
               {"customer_id": "CUST_103", "recency": 12, "frequency": 8, "monetary": 780.50},
               {"customer_id": "CUST_104", "recency": 210, "frequency": 1, "monetary": 15.00}
             ]
           }'
  ```
- **Response `200 OK`:**
  ```json
  {
    "status": "success",
    "selected_clusters_k": 2,
    "silhouette_score": 0.7421,
    "artifact_filename": "kmeans_k2_v1698000000.joblib"
  }
  ```

---

#### D. Classify Real-time Customer Persona Profile
- **Endpoint:** `POST /api/v1/predict`
- **Description:** Classifies input user metrics against the currently loaded active model.
- **Request Example:**
  ```bash
  curl -X POST "http://localhost:8000/api/v1/predict" \
       -H "Content-Type: application/json" \
       -d '{
             "customer_id": "CUST_999",
             "recency": 3,
             "frequency": 15,
             "monetary": 1890.00
           }'
  ```
- **Response `200 OK`:**
  ```json
  {
    "customer_id": "CUST_999",
    "cluster_id": 0,
    "persona_label": "High-Value Frequent Buyer",
    "confidence_distance": 0.1245
  }
  ```

---

## Automated Testing Instructions

The microservice includes automated unit and API integration suites built with `pytest`.

### Execute Complete Test Suite

```bash
# Execute standard test suite
pytest

# Execute tests with detailed output logging
pytest -v

# Execute specific integration or core module tests
pytest tests/test_core.py -v
pytest tests/test_api.py -v
```

### Coverage Reports Generation

```bash
pip install pytest-cov
pytest --cov=src --cov-report=term-missing
```

---

## Project Structure

```
customer-segmenter/
├── .env.example
├── .gitignore
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── core.py
│   ├── main.py
│   └── models.py
└── tests/
    ├── __init__.py
    ├── test_api.py
    └── test_core.py
```

---

## Roadmap / Future Enhancements

- [ ] **Advanced Validation Indices:** Integrate Davies-Bouldin Index and Calinski-Harabasz Index into cluster optimizer decision trees.
- [ ] **Density-Based Clustering Engine:** Add alternate clustering models (e.g., HDBSCAN) to support non-globular customer segment structures.
- [ ] **Real-time Event Streaming:** Implement Kafka and AWS Kinesis event consumers for continuous real-time online learning and aggregation updating.
- [ ] **MLflow Artifact Registry:** Replace local Joblib file storage with automated remote MLflow artifact tracking and model deployment staging.

---

## License

Distributed under the MIT License. See `LICENSE` file for more details.