# payment-email-screener
Extracts payment details from client emails into a payment table.

## What it does
`extract.py` reads `client_emails.csv` (columns: `email_id, received_at, client_id, client_name, sender_email, subject, email_body, is_forwarded_thread`) and sends each email body, one per call, to an LLM through OpenRouter (temperature 0, JSON only). Every answer is validated with Pydantic, and each payment found becomes one row of `payment_table.csv`:

| field | notes |
|---|---|
| `email_id, received_at, client_id, client_name, sender_email, is_forwarded_thread` | copied from the input |
| `payment_index` | 1, 2, … within an email (some emails hold more than one payment) |
| `payee_name` | |
| `amount` | decimal, 2 places, no symbols or commas |
| `currency` | GBP, USD, EUR or CHF |
| `account_number` | text, spaces removed (IBAN, US-style `3301-556-0098`, UK account number) |
| `sort_code` | UK only, `20-45-11`, else empty |
| `payment_date` | ISO date, empty if the email gives none (never guessed, never copied to another payment) |
| `reference` | Ref / Invoice / Fattura / Rechnung / PO … from the body; if the body has none, an invoice/PO number from the subject or a forwarded subject; else empty. One reference given for a whole multi-payment email goes on every payment |
| `bank_change_requested` | true if the email says the account changed, whatever the wording |
| `old_account_number`, `old_sort_code` | the superseded account, if stated |
| `needs_review` | `true` if any of review rules 1–4 below applies, else `false` |
| `review_note` | the notes of every rule that applies (information notes included), joined by `" \| "` |

The account to pay is always the **latest** instruction in the email, not an older account quoted in a forwarded part.

### Review flags
`needs_review` / `review_note` are set by plain Python rules after extraction (no model call). Rules 1–4 set `needs_review`. Rule 5 is information only: its note goes in `review_note`, but on its own it leaves `needs_review` false.

| # | rule | note |
|---|---|---|
| 1 | `payment_date` is empty | No value date in the email; confirm before paying |
| 2 | `bank_change_requested` is true | Bank details changed; confirm by calling the client on a number already on file |
| 3 | sender domain is not the most common domain in the same client's *other* emails | Sender domain differs from client's usual domain |
| 4 | the email has more than one payment row and two or more share the same reference | Reference may be shared between payments |
| 5 | forwarded email whose reference is not in the new message (the subject line plus the body above `-----Original Message-----`) but is in the quoted part below it — *information only* | Reference taken from the quoted earlier email |

### Reliability
- The model copies account numbers and sort codes exactly as written in the email, spaces included. Python then removes the spaces and normalises sort codes to `20-45-11`, before the check that the account appears in the email. The model is not asked to strip spaces itself, because doing that caused it to drop digits.
- Invalid model output (bad JSON, schema failure, or an account number/amount that does not appear in the email) is retried up to 3 times.
- HTTP 429 / rate limits, 5xx and network errors are retried with exponential backoff.
- **Daily free limit:** if OpenRouter answers with its daily free-model limit (`429 … free-models-per-day`), the run stops at once with no retries. The email it was on, and every email after it, stays *not yet done*, not failed, so the next run (tomorrow, or after adding credits) carries on from that email.
- Progress is saved to `progress.jsonl` after every email; a rerun skips emails already done and retries any that failed.
- Emails that still fail go to `failed_emails.csv` with `email_id` and `reason`. None are dropped silently. Emails not attempted yet are not listed there.
- At the end it prints emails read / done / failed / not yet done / rows written, plus `STOPPED EARLY: <reason>` if the daily limit was hit. It warns if done + failed + not yet done ≠ 300.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env            # then fill in OPENROUTER_API_KEY and OPENROUTER_MODEL
```
`.env` is git-ignored. Never commit it.

### Input data
Put the email file in the project folder as **`client_emails.csv`**, next to `extract.py`. Or point to it anywhere with `--input PATH`.
It is client scenario data, so it is git-ignored and not in this repo. Get it from the project owner and never commit it.

## Run
```bash
python extract.py --limit 5     # test on the first 5 emails
python extract.py               # all emails (resumes from progress.jsonl)
```
Options: `--input`, `--output`, `--failed`, `--progress`, `--limit N`, `--redo IDS`, `--rebuild`.

### Rebuilding the table without the model
```bash
python extract.py --rebuild
```
Rewrites `payment_table.csv` and `failed_emails.csv` from `progress.jsonl` with the review flags, without calling the model and without needing `.env`.

### Re-extracting specific emails
```bash
python extract.py --redo "EM-00008,EM-00021"
```
`--redo` re-runs only the listed email IDs, even if they are already done (for example after a prompt change), and leaves every other email alone. If a redo fails, the email keeps its previous good result. The daily-limit stop works the same way. `--redo` cannot be combined with `--limit`.

To start from scratch, delete `progress.jsonl`.

## Results
The full run over `client_emails.csv` is in [`payment_table.csv`](payment_table.csv):

- **300 / 300** emails done, **0** failed, **302** payment rows (some emails hold more than one payment).
- **17** payments flagged with `bank_change_requested = true`, one per email.
- **22** of 302 rows have `needs_review = true`. By rule: 17 bank change, 4 shared reference, 3 no value date, 1 sender domain (EM-00300, `briarwood-furniture.co.uk` instead of `briarwoodfurniture.co.uk`). A row can match more than one rule.
- **22** rows also carry the information note *Reference taken from the quoted earlier email*. For 17 of them it is the only note, so they stay `needs_review = false`.
- The run was done in daily batches, because OpenRouter's free-model daily limit stopped it each day. Each new run resumed from `progress.jsonl`.
- **The safety check worked:** for EM-00262 the model dropped a digit from the IBAN when it removed the spaces itself (`FR7630006000011234567890189` came back as `FR763000600011234567890189`). The account-number check rejected it on all 3 attempts, so the email was marked failed instead of writing a wrong account. The model now copies account numbers exactly as written and Python strips the spaces. After that change EM-00262 extracted correctly.
