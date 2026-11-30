#  AI Credit Decisioning Agent

An autonomous **FinTech AI Agent** that automates retail credit decisioning by combining a pre-trained **AdaBoost Credit Scoring Pipeline** with a local **Qwen 2.5 LLM** via native **Tool Calling**.

Instead of simply rejecting high-risk applications, the agent runs **What-If risk simulations** to calculate a safe counter-offer limit and matches the client with an eligible banking product.

---

##  How It Works

1. **Risk Scoring (`score_client`):** Evaluates applicant parameters using a `scikit-learn` pipeline (`ColumnTransformer` + `StandardScaler` + `OneHotEncoder` + `AdaBoostClassifier`).
2. **What-If Simulation (`simulate_what_if`):** If the initial request exceeds the default risk threshold (`0.35`), the agent iteratively finds the maximum loan amount that passes risk criteria.
3. **Deterministic Tariff Matching (`get_tariffs`):** Matches the approved loan amount and client income against banking rules and interest rates in Python to prevent LLM math hallucinations.

---

##  Setup & Usage

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com/SamvelGalstyan15/AI-Credit-Decisioning-Agent
cd AI-Credit-Decisioning-Agent
pip install -r requirements.txt
```

### 2. Download pre-trained model weights
Download `best_model.joblib` from **https://drive.google.com/file/d/1yMqdS_siM78NBDKUowkoRHSoB4VAiz6V/view?usp=sharing** and place it in the root directory alongside `agent.py`.

### 3. Run via FastAPI (Local Server)
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```
Interactive Swagger API docs will be available at `http://localhost:8000/docs`.

### 4. Or run via Docker
```bash
docker build -t ai-credit-agent .
docker run -p 8000:8000 ai-credit-agent
```

---

## 💻 Example Output

**Query:**
> *"Client is 28 years old, with an income of 400,000 AMD, and is requesting a loan of 3,000,000 AMD. Should we approve it?"*

**Execution Trace:**
```text
The agent invokes a tool: score_client({'person_income': 400000, 'loan_amnt': 3000000})
The agent invokes a tool: simulate_what_if({'person_income': 400000, 'requested_loan_amnt': 3000000, ...})
The agent invokes a tool: get_tariffs({'income': 400000, 'loan_amnt': 2400000})
```

**Final Decision:**
> *"Based on the simulation, the client should be offered a loan of **2,400,000 AMD** at an interest rate of **17.5%** over a term of **60 months**. This is the approved amount as per the simulation results."*

---

## 🛠️ Tech Stack
* **LLM & Tool Calling:** `Qwen/Qwen2.5-3B-Instruct`, Hugging Face `transformers`, `PyTorch`
* **Machine Learning:** `scikit-learn`, `AdaBoost`, `pandas`, `joblib`
* **API & Deployment:** `FastAPI`, `Pydantic`, `Uvicorn`, `Docker`

