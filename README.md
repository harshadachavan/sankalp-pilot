# Project Sankalp pilot

One **LangGraph** workflow for Pfizer's channel team, with four branches that share one finish:

| Branch | Screen button | Who uses it | What it does |
|---|---|---|---|
| **claim** | Check a claim | Neha Bansal's claims team | Reads a stockist email (or a register row), checks every claim line against the policy, recommends approve / reject / needs a person / separate route |
| **track** | Track claims | Neha's team, Kavita, the CFO | Shows how late credit notes are (3,115 of 4,112 credited claims, 75.75%, took over 30 days) |
| **stock** | Review stock | Vaishali, Subhajit, Kavita | Stock position, allocation draft, CDC return requests, expiry warning (60% / 70% shelf life), dispatch checks, "possible FEFO skip" |
| **scheme** | Scheme checks | The RSMs and Arjun Sethi | Minimum-order, stockist-cover and 3% free-goods checks. **Warns only, never blocks** |

**The model only reads messy emails and explains results. Code does every rule, number, join and route.** A named person decides.
The pilot is **read only**: it never writes to SAP or any client system.

---

## Run it, step by step

### 0. What you need
- **Python 3.10 or newer** (3.12 recommended). Check with `python3 --version`. (The supplied test suite uses 3.10+ syntax.)
- **git** (to put the code in a private GitHub repo) and, only for deploying, **Node.js 18+** (for the Vercel command-line tool).
- An **OpenRouter API key** is *optional*. Without one the pilot runs in **offline mode** (a built-in reader and a template explainer) so you can test everything free.

### 1. Open the project folder
```bash
cd sankalp-pilot
```

### 2. Create a virtual environment and install
```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 3. Run the tests (offline, free, about 10 seconds)
```bash
python -m pytest -q
```
You should see `76 passed`. This includes the supplied test pack (`tests/test_sankalp_suite.py`) and the whole workflow end to end.

### 4. Run the check set (the accuracy proof)
```bash
python checks/run_checks.py
```
It runs the pilot on 36 real records (register rows, emails, stock, scheme, tracking) and prints `36 / 36 check-set records right`.
Add `--verbose` to see why each case got its answer. The cases and their expected answers are in `checks/check_set.csv`.

### 5. Start the app on your machine
```bash
uvicorn api.index:app --port 8765
```
Open **http://127.0.0.1:8765** . (Use 8765, not 8000: many machines already use 8000.)
Click a sample chip (for example `C21: approve`), press **Check**, and read the result: **the decision first**, then the evidence table
(every fact with its file and row), the rule results and the decision log. Stop the server with `Ctrl+C`.

Quick API checks while it runs:
```bash
curl http://127.0.0.1:8765/api/health
curl -X POST http://127.0.0.1:8765/api/run -H "content-type: application/json" -d '{"task":"claim","input":"CLM-2607-02627"}'
```

### 6. (Optional) Turn the model on
```bash
cp .env.example .env                 # then open .env and paste your OpenRouter key after OPENROUTER_API_KEY=
```
Restart the server. `/api/health` now says `"llm_mode": "model"` and shows the model name. The default model is `openai/gpt-4o-mini`; to use another, set `SANKALP_MODEL` (or `MODEL`, the name the deploy guide uses) in `.env` or on Vercel to any id from https://openrouter.ai/models. The model reads emails and writes the explanations; its text is checked by
`verify_numbers` and replaced by a code template if it mentions any fact that is not in the evidence. To force offline mode again: `SANKALP_LLM_MODE=offline`.

### 7. (Optional) Measure cost per request
```bash
python scripts/measure_cost.py --estimate      # no key needed: a clearly labelled estimate (characters / 4)
python scripts/measure_cost.py                 # with a key: real token counts from the API
```
For rupees, also set `SANKALP_IN_PRICE`, `SANKALP_OUT_PRICE` (USD per million tokens) and `SANKALP_USD_INR` in `.env`. They are not hard coded because prices change.

### 8. Deploy to Vercel (this gives the live URL the panel will open)
1. **Put the code in a PRIVATE GitHub repository**
   ```bash
   git init && git add . && git commit -m "Sankalp pilot"
   # create an empty PRIVATE repo on github.com, then:
   git remote add origin https://github.com/<you>/sankalp-pilot.git
   git branch -M main && git push -u origin main
   ```
2. **Install the Vercel tool and log in** (opens your browser)
   ```bash
   npm install -g vercel
   vercel login
   ```
3. **Link and set the key** (the key is stored on Vercel, never in the code)
   ```bash
   vercel link                          # answer the prompts; choose to create a new project
   vercel env add OPENROUTER_API_KEY production      # paste the key when asked (skip this to stay offline)
   ```
4. **Deploy**
   ```bash
   vercel --prod
   ```
   Vercel prints the live URL (for example `https://sankalp-pilot.vercel.app`).
5. **Make the URL open without a log-in** (the panel needs this): in the Vercel dashboard open the project, then
   *Settings, Deployment Protection*, and turn **Vercel Authentication** off for production.
6. **Check it works**
   ```bash
   curl https://<your-url>/api/health          # {"ok": true, "model_key_set": true, ...}
   ```
   Then open `https://<your-url>/` on a phone, press a sample chip and **Check**.

`vercel.json` already tells Vercel to run `api/index.py`, to include the `cleaned_data`, `sankalp` and `checks` folders, and to allow 90 seconds per request.
`maxDuration` is 90 s (the Hobby plan allows up to 300 s): one request makes at most `MAX_MODEL_CALLS` (3) model calls, and each is cut off after `MODEL_TIMEOUT_SECONDS` (25 s) of wall-clock time. Keep calls x timeout below `maxDuration` (tests check both the numbers and the real call count).

### Troubleshooting
| Problem | Fix |
|---|---|
| `TypeError ... unsupported operand type(s) for \|` | Your Python is older than 3.10. Install 3.12 and recreate the virtual environment |
| The page shows a different app | Port 8000 is taken. Use `--port 8765` |
| `/api/health` says `"llm_mode": "offline"` but you set a key | The key must be in `.env` (local) or a Vercel environment variable (deployed), and the server restarted/redeployed |
| First request is slow (about 1 to 3 seconds) | The CSVs load once per server start; later requests take under a second |
| Vercel says the bundle is too large | Check `.vercelignore` is present (it leaves out the `*_with_flags.csv` copies and the tests) |

---

## How the graph works

```
START --route_task--> claim:  intake -> route_input -> extract_fields(model) | clean_and_lookup | status_lookup | not_a_claim
                                clean_and_lookup -> select_line -> eligibility_checks --stop?--> finish_line
                                                               \-> proof_checks --stop?--> finish_line
                                                                       \-> value_claim -> attach_supply -> finish_line
                                finish_line -> more_lines -> select_line (next claim line) | draft_explanation
                      track:  load_register -> age_days -> verification_age ---------------------------\
                      stock:  prepare_data -> stock_position -> allocation_review -> expiry_checks ->     \
                              dispatch_checks -> save_stock_results ------------------------------------->  draft_explanation (model)
                      scheme: load_scheme_lines -> minimum_order -> scheme_checks ---------------------/        -> verify_numbers
                                                                                                                  -> compose_output -> named owner decides
```
`docs/graph.mmd` has the exact compiled graph (paste it into https://mermaid.live). Regenerate it with `python scripts/export_graph.py`.

- **Nodes** are plain functions in `sankalp/nodes_*.py`. **Edges** that always go to the same next step are `add_edge`. **Conditional edges** (`route_task`, `route_input`, `route_after_eligibility`, `route_after_proof`, `more_lines`, `route_after_verify`) read the shared state and pick the next node.
- **State** is one record (`sankalp/state.py`). Per-line fields are cleared after each claim line; `line_results` and `decision_log` only ever grow.
- **Stop vs flag**: a *stop* ends that line's checks but still goes to `finish_line`; a *flag* lets checks continue and `finish_line` then sends the line to a person.

## What each file does

| File | What it does |
|---|---|
| `sankalp/config.py` | Every policy number with its source (windows, 60%/70% shelf life, 2.0 months cover, 1.5x minimum, 3% cap ...), paths, model name. Reads a local `.env` |
| `sankalp/state.py` | The shared state record and the list of per-line fields that are cleared after each claim line |
| `sankalp/data.py` | Loads the cleaned CSVs once; lookups for batch, invoice, supply, earlier claims, PTS; turns "Panto 40" into a SKU code without guessing |
| `sankalp/rules.py` | Pure rule functions (claim number format, windows, no-invoice route, earlier claim, shelf life, CDC return, scheme minimum and 3% cap). Each has a test |
| `sankalp/llm.py` | The only model code: read an email into claim lines, explain a result. Offline fallbacks. Counts tokens per request |
| `sankalp/verify.py` | The accuracy guardrail: a model text may only contain facts that are in that item's evidence; else the code template is used |
| `sankalp/nodes_claims.py` | The claims branch: intake, route_input, extract_fields, clean_and_lookup, select_line, eligibility_checks, proof_checks, value_claim, attach_supply, finish_line, more_lines |
| `sankalp/nodes_tracking.py` | Tracking branch: credit-note age, late rate, pending claims, data-gap label |
| `sankalp/nodes_stock.py` | Stock branch (pandas tables): stock position, allocation draft, CDC return requests, expiry warning, dispatch checks, Hooghly pick list |
| `sankalp/nodes_scheme.py` | Scheme branch: scheme lines, minimum order (K3), stockist cover estimate (K5), 3% free-goods cap (K6) |
| `sankalp/nodes_finish.py` | The shared finish: draft_explanation, verify_numbers (redraft once, then template), compose_output |
| `sankalp/graph.py` | Builds the LangGraph and `run(task, input, params)` |
| `api/index.py` | FastAPI app: `/api/health`, `/api/samples`, `/api/run` (this is what Vercel runs) |
| `public/index.html` | The one screen: four buttons, one input, decision first, evidence, states (loading, not found, needs a person, error) |
| `checks/check_set.csv`, `checks/run_checks.py` | The 36-record check set and the runner |
| `tests/` | `test_rules.py`, `test_config.py`, `test_verify.py`, `test_graph.py`, `test_api.py` and the supplied `test_sankalp_suite.py` |
| `scripts/measure_cost.py`, `scripts/export_graph.py` | Tokens and rupees per request; the Mermaid graph |
| `cleaned_data/` | The cleaned extracts (from the test pack). The pilot only reads them |
| `docs/decision_log.md` | Every assumption, every place the design was silent, and the known gaps |
| `AGENTS.md` | Rules for any AI coding agent or new developer |
| `vercel.json`, `.vercelignore`, `requirements.txt` | Deployment settings |
# sankalp-pilot
