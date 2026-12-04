# AB Store AI Assistant

Bilingual (English / Kiswahili) customer-support chatbot for **AB Store China Agency**.
It answers from AB Store's own knowledge base, calculates shipping costs with
fixed rules, remembers each conversation, and hands difficult cases to a person.

**Stack:** FastAPI · LangChain / LangGraph · ChromaDB + BM25 hybrid search · EURI API (OpenAI-compatible) · SQLite

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # then put your EURI_API_KEY in .env
python scripts/index_knowledge_base.py
```

> Put secrets in `.env` only. `.env.example` is committed to git and must stay blank.

## Run

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try the API.
In production, run behind a proxy with `--proxy-headers` so rate limiting sees real customer IPs.

## Test and evaluate

```powershell
python -m pytest                          # unit tests (no API key needed)
python evaluation/retrieval_eval.py       # retrieval quality on 56 EN/SW questions (needs key)
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/support/chat` | Ask a question. Send `session_id` from the first reply to continue the conversation. Leave out `language` to detect English/Kiswahili automatically. |
| `POST /api/support/handoff` | Pass a customer to the AB Store team (saved to SQLite, emailed if SMTP is set). |
| `POST /api/shipping/quote` | Product subtotal + shipping estimate. |
| `POST /api/shipping/estimate` | Check a shipping estimate against the standard air/sea rate. |
| `GET /health` | Health check. |

Chat replies include `human_support_required: true` when the bot could not answer; show a "talk to a person" option then.

## Staff dashboard

Open `https://<your-domain>/admin` and log in with `ADMIN_PASSWORD` (one shared staff password, at least 12 characters; without it the dashboard is switched off and `/admin` returns 404).

| Page | What staff do there |
|---|---|
| Overview | Counts of cases to handle (priority first), new sourcing requests, open email handoffs, unhelpful answers this week |
| Sourcing requests | Search by reference, phone, name or product; change the status (the customer's status lookup shows it at once, in their language); internal staff notes |
| Support cases | Phone handoffs: payment, refund and complaint cases at the top; read the chat before the handoff; set the status and notes |
| Email handoffs | Handoffs that left only an email address; mark them resolved |
| Feedback | Answers customers rated unhelpful, with the question, to improve the knowledge base |

### Staff API for the OrderDesk admin panel

The same data is available as JSON at `/api/admin/*` so the OrderDesk PHP admin panel can show it (one place for staff). Every request needs `X-Admin-Key: <ADMIN_API_KEY>`; without the setting every route returns 404.

| Endpoint | Purpose |
|---|---|
| `GET /api/admin/summary` | Counts and the newest cases and requests |
| `GET /api/admin/sourcing?status=active&q=&page=1` | Sourcing requests (status: `active`, `all` or one status) |
| `GET /api/admin/sourcing/{reference}` | One request with links, notes, the customer's other requests and status options |
| `POST /api/admin/sourcing/{reference}` | `{"status": "...", "staff_notes": "..."}` |
| `GET /api/admin/cases?status=active&q=&page=1` | Support cases, open and priority first |
| `GET /api/admin/cases/{reference}` | One case with the chat transcript |
| `POST /api/admin/cases/{reference}` | `{"status": "open|in_progress|resolved", "staff_notes": "..."}` |
| `GET /api/admin/handoffs?status=open` / `POST /api/admin/handoffs/{id}` | Email handoffs; `{"status": "open|resolved"}` |
| `GET /api/admin/feedback?helpful=no&page=1` | Answer ratings |

Security: signed HttpOnly/SameSite=Strict session cookie (12 hours; changing the password logs everyone out), 5 login attempts per minute per IP, CSRF tokens on every form, no JavaScript (the Content-Security-Policy blocks scripts), pages never cached or indexed. Staff notes are never returned by the customer API.

## Deploy on Railway

The repo includes a `Dockerfile`; Railway builds it automatically.

1. **New project** → *Deploy from GitHub repo* → `benardkahayi/ab-store-ai`.
2. **Volume:** right-click the service → *Attach volume* → mount path `/data`.
3. **Variables** (service → *Variables*):

   | Variable | Value |
   |---|---|
   | `EURI_API_KEY` | your EURI key |
   | `EURI_MODEL` | `gemini-2.5-flash` |
   | `API_KEY` | long random secret, same as `api_key` in OrderDesk's `ai_config.php` |
   | `VECTOR_STORE_DIR` | `/data/vector_store` |
   | `CHAT_DB_PATH` | `/data/chat_memory.db` |
   | `HANDOFF_DB_PATH` | `/data/handoffs.db` |
   | `DATABASE_URL` | `sqlite:////data/business.db` (four slashes; without it customers and requests are lost on every redeploy) |
   | `CHAT_RETENTION_DAYS` | `90` |
   | `ADMIN_PASSWORD` | staff dashboard password (at least 12 characters); leave unset to switch `/admin` off |
   | `ADMIN_API_KEY` | key for the OrderDesk admin panel (at least 32 characters, different from `API_KEY`); leave unset to switch `/api/admin` off |
   | `SMTP_*`, `SUPPORT_EMAIL` | optional: email the team about handoffs and sourcing requests |

4. **Settings → Deploy:** healthcheck path `/health`. **Settings → Networking:** *Generate Domain*.
5. Check `https://<your-domain>/health` returns `{"status":"healthy"}`, then put that URL in OrderDesk's `ai_config.php`.

On start the container re-indexes only if `knowledge_base/` changed, so restarts cost no EURI calls.
Every `git push` to `main` redeploys.

## Updating business information

1. Edit or add Markdown files in `knowledge_base/` (English and Kiswahili sections, `##` headings).
2. If a **rate** changed, also change it in `app/tools/shipping.py` (exchange rate: `EXCHANGE_RATE_TZS_PER_USD` in `.env`).
   `python -m pytest` lists every file that still has the old number.
3. Re-index and restart the API:
   ```powershell
   python scripts/index_knowledge_base.py
   ```

## Project layout

```
app/
  main.py              API routes, sessions, CORS, fallback answers
  config.py            settings read from .env
  security.py          rate limit and optional API key
  handoff.py           human-support requests (SQLite + email)
  rag/                 retrieval, prompt, LLM, chat memory, language detection
  tools/               shipping calculations used by the chatbot
knowledge_base/        business facts the bot answers from (EN + SW)
evaluation/            retrieval test questions and results
scripts/               indexing and EURI connection checks
tests/                 unit tests
data/                  runtime databases (git-ignored)
```
