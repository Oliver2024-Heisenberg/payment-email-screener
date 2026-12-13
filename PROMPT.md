# Prompts used to build extract.py

`extract.py` was built with Claude Code over several sessions. This file records the build prompts, plus where the prompt the script sends to the model lives.

> Steps 1–5 are **summaries** rebuilt from the commit messages, because the original prompt text from those sessions was not saved. Step 6 is the prompt as given. To keep the record exact, replace each summary with the original wording if you still have it.

## Build prompts

### 1. First version (commit `adfb146`) — summary
Build a script that reads the client emails CSV and sends each email body to an LLM through OpenRouter (key and model in `.env`). Validate each answer with Pydantic and write `payment_table.csv` (one row per payment) and `failed_emails.csv` (`email_id`, `reason`). Check that each account number and amount actually appear in the email. Retry invalid output. Back off on rate limits and 5xx errors. Save progress after every email so a rerun resumes. Never drop an email silently.

### 2. Input file and daily limit (commit `df9a8f5`) — summary
Read the input from `client_emails.csv` and keep it out of git, since it is client scenario data. Stop cleanly when OpenRouter's daily free-model limit is hit, leaving the rest of the emails as *not yet done* so the next run carries on. Document this in the README.

### 3. References and `--redo` (commit `3b40506`) — summary
If the body gives no reference, use an invoice or PO number from the subject or from a forwarded subject, but never a date, amount or account number. When one reference is given for a whole multi-payment email, put it on every payment. Never copy or guess dates. Add `--redo IDS` to re-extract only the listed emails, keeping the earlier result if a redo fails.

### 4. Account numbers copied as written (commit `dc47b35`) — summary
The model dropped a digit from EM-00262's IBAN while removing the spaces itself. Have the model copy account numbers and sort codes exactly as written, spaces included, and strip the spaces in Python before the account-number check.

### 5. Publish results (commit `5d231c7`) — summary
Stop ignoring `payment_table.csv` and add a Results section to the README. Keep `.env`, `progress.jsonl`, `failed_emails.csv` and `client_emails.csv` ignored.

### 6. Review flags (this commit) — as given
```text
Add two columns to payment_table.csv without calling the model again: needs_review (true/false) and review_note. Set needs_review to true, with short notes joined by "; ", when:
1. payment_date is blank: "No value date in the email; confirm before paying".
2. bank_change_requested is true: "Bank details changed; confirm by calling the client on a number already on file".
3. the sender_email domain differs from the domain this client used in its other emails: "Sender domain differs from client's usual domain".
4. an email has more than one payment row and they share one reference: "Reference may be shared between payments".
5. a forwarded email's reference appears only in the quoted original message, not in the new message: "Reference taken from the quoted earlier email".
Put this logic in extract.py so a full run produces the same columns, and print how many rows need review. Don't change any other values, and don't open or print .env.
Then add a PROMPT.md recording the prompts used to build extract.py, check that .env, client_emails.csv, progress.jsonl and failed_emails.csv are not tracked by git, and commit and push to main.
```

## The model prompt inside extract.py
The system prompt sent to the model for each email is `SYSTEM_PROMPT` in [`extract.py`](extract.py). The user message is built by `build_user_prompt()`: `Email subject: <subject>` followed by `Email body:` and the body. It is not copied here, so it cannot drift out of date.
