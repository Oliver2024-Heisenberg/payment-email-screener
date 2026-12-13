"""Extract payment instructions from client emails into one clean payment table.

Reads client_emails.csv, sends each email body to an LLM via OpenRouter,
validates the answer with Pydantic and writes payment_table.csv
(one row per payment) plus failed_emails.csv.

Progress is saved after every email to progress.jsonl, so a rerun resumes
and skips emails that are already done.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

EXPECTED_EMAILS = 300
MAX_VALIDATION_ATTEMPTS = 3      # retries on invalid model output
MAX_TRANSIENT_RETRIES = 8        # retries on 429 / rate limit / 5xx / network
BACKOFF_BASE_SECONDS = 2.0
BACKOFF_MAX_SECONDS = 120.0

ALLOWED_CURRENCIES = {"GBP", "USD", "EUR", "CHF"}

META_COLUMNS = [
    "email_id", "received_at", "client_id", "client_name",
    "sender_email", "is_forwarded_thread",
]
PAYMENT_FIELDS = [
    "payee_name", "amount", "currency", "account_number", "sort_code",
    "payment_date", "reference", "bank_change_requested",
    "old_account_number", "old_sort_code",
]
REVIEW_COLUMNS = ["needs_review", "review_note"]
OUTPUT_COLUMNS = META_COLUMNS + ["payment_index"] + PAYMENT_FIELDS + REVIEW_COLUMNS

FORWARD_MARKER = "-----Original Message-----"

NOTE_NO_DATE = "No value date in the email; confirm before paying"
NOTE_BANK_CHANGE = "Bank details changed; confirm by calling the client on a number already on file"
NOTE_DOMAIN = "Sender domain differs from client's usual domain"
NOTE_SHARED_REF = "Reference may be shared between payments"
NOTE_QUOTED_REF = "Reference taken from the quoted earlier email"
# Information only: written to review_note, but on its own does not set needs_review.
INFO_NOTES = {NOTE_QUOTED_REF}
REVIEW_NOTE_JOINER = " | "
ALL_NOTES = [NOTE_NO_DATE, NOTE_BANK_CHANGE, NOTE_DOMAIN, NOTE_SHARED_REF, NOTE_QUOTED_REF]


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

_SORT_CODE_RE = re.compile(r"^\d{2}-\d{2}-\d{2}$")


def _strip_spaces(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    v = re.sub(r"\s+", "", str(v))
    return v or None


def _norm_sort_code(v: Optional[str]) -> Optional[str]:
    if v is None or str(v).strip() == "":
        return None
    digits = re.sub(r"\D", "", str(v))
    if len(digits) != 6:
        raise ValueError(f"sort code must have 6 digits, got {v!r}")
    return f"{digits[0:2]}-{digits[2:4]}-{digits[4:6]}"


class Payment(BaseModel):
    payee_name: str = Field(min_length=1)
    amount: Decimal
    currency: str
    account_number: str = Field(min_length=1)
    sort_code: Optional[str] = None
    payment_date: Optional[date] = None
    reference: Optional[str] = None
    bank_change_requested: bool
    old_account_number: Optional[str] = None
    old_sort_code: Optional[str] = None

    @field_validator("payee_name")
    @classmethod
    def _payee(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("payee_name is empty")
        return v

    @field_validator("amount", mode="before")
    @classmethod
    def _amount_before(cls, v):
        if isinstance(v, str):
            v = v.replace(",", "").replace(" ", "")
            if not re.fullmatch(r"-?\d+(\.\d+)?", v):
                raise ValueError(f"amount must be a plain number, got {v!r}")
        if isinstance(v, float):
            v = repr(v)
        return v

    @field_validator("amount")
    @classmethod
    def _amount(cls, v: Decimal) -> Decimal:
        if v <= 0:
            raise ValueError("amount must be positive")
        try:
            return v.quantize(Decimal("0.01"))
        except InvalidOperation as e:
            raise ValueError(f"bad amount {v}") from e

    @field_validator("currency")
    @classmethod
    def _currency(cls, v: str) -> str:
        v = v.strip().upper()
        if v not in ALLOWED_CURRENCIES:
            raise ValueError(f"currency must be one of {sorted(ALLOWED_CURRENCIES)}, got {v!r}")
        return v

    # The model copies account numbers and sort codes as written (spaces included);
    # spaces are removed / sort codes normalised here, before grounding_errors() runs.
    @field_validator("account_number", "old_account_number", mode="before")
    @classmethod
    def _acct(cls, v):
        return _strip_spaces(v)

    @field_validator("sort_code", "old_sort_code", mode="before")
    @classmethod
    def _sort(cls, v):
        return _norm_sort_code(v)

    @field_validator("reference", mode="before")
    @classmethod
    def _ref(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return v or None

    @model_validator(mode="after")
    def _consistency(self) -> "Payment":
        if self.old_account_number and self.old_account_number == self.account_number \
                and (self.old_sort_code or None) == (self.sort_code or None):
            raise ValueError("old_account_number equals the account to pay")
        if self.sort_code and not _SORT_CODE_RE.match(self.sort_code):
            raise ValueError("sort_code must look like 12-34-56")
        return self


class Extraction(BaseModel):
    payments: list[Payment] = Field(min_length=1)


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You extract payment instructions from a single client email for a payments team.
Respond with JSON ONLY. No prose, no markdown, no code fences.

Return exactly this shape:
{"payments": [ {
  "payee_name": string,                 // who receives the money
  "amount": string,                     // plain decimal with 2 places, no currency symbols, no thousands separators, e.g. "184250.00"
  "currency": string,                   // 3-letter ISO code: GBP, USD, EUR or CHF
  "account_number": string,             // account to pay, copied EXACTLY as written in the email, spaces included (IBAN, US-style like 3301-556-0098, or UK account number)
  "sort_code": string or null,          // UK sort code only, copied exactly as written (e.g. "20-45-11" or "20 45 11"); null otherwise
  "payment_date": string or null,       // ISO date YYYY-MM-DD only if the email states one for this payment; null if none (e.g. "send when cleared"). NEVER guess or infer a date.
  "reference": string or null,          // payment reference / invoice / PO number (Ref, Invoice, INV, Fattura, Rechnung, Facture, PO, ...). Return just the identifier, e.g. "PAY-SEP26". See rule 7.
  "bank_change_requested": boolean,
  "old_account_number": string or null, // the old / previous / superseded account, copied exactly as written, if a change is mentioned
  "old_sort_code": string or null       // old UK sort code if given, copied exactly as written
} ]}

Rules:
1. One object per payment. An email can ask for more than one payment (e.g. "Also send ..."); list each one separately, in the order they appear.
   If ONE reference is given for the whole email (e.g. a single "Ref ..." after several payments), put that same reference
   on EVERY payment in the email. If different payments have their own references, keep each with its own payment.
   Dates are different: a date applies only to the payment(s) the text clearly ties it to; never copy or guess a date.
2. The account to pay is the LATEST instruction in the email. Emails may contain a forwarded / quoted older message
   (e.g. after "-----Original Message-----"). The top (newest) part is the current instruction. Never take an
   older account quoted in a forwarded part as the account to pay if the newer instruction gives a different one.
3. UK accounts written like "7731 2208 sort 20-45-11" -> account_number "7731 2208", sort_code "20-45-11".
4. bank_change_requested is about MEANING, not exact wording. Set it to true whenever ANY part of the email
   (forwarded or not) says the payee's bank account has changed or that a previously used/saved account must not be used,
   whatever the wording or language: e.g. "new account", "use X instead of Y", "has closed", "no longer active",
   "no longer used", "should no longer be used", "superseded", "has been replaced by", "disregard old account",
   "replaces our saved account", "remittance account is now", "do not use the account in the earlier note",
   "updated bank details", "neue Bankverbindung", "nuovo conto", etc.
   Set it to false when the email confirms the account is unchanged (e.g. "our account remains ...") or says nothing about a change.
   When true, fill old_account_number (and old_sort_code) if the old account is stated; otherwise null.
   When false, old_account_number and old_sort_code are null.
5. Copy account numbers and sort codes character-for-character, keeping the spaces exactly as they appear in the email
   (e.g. "FR76 3000 6000 0112 3456 7890 189"). Do not remove spaces, correct, complete or reformat them; that is done afterwards.
6. Use null for anything the email does not state. Do not guess.
7. Reference fallback: if the email body itself gives no reference for a payment, use an invoice or PO number that
   appears in the email subject line (e.g. "Paper invoice 8841" -> "8841") or in the subject of a forwarded / quoted
   message inside the body (e.g. "Subject: Fixture invoice AF-5192" -> "AF-5192"). Use only an identifier that is
   clearly an invoice / PO / reference number. Never use a date, an amount or an account number as a reference.
   If there is none anywhere, use null."""


def build_user_prompt(subject: str, body: str) -> str:
    return f"Email subject: {subject}\n\nEmail body:\n{body}"


# --------------------------------------------------------------------------
# Model call with backoff
# --------------------------------------------------------------------------

class TransientExhausted(Exception):
    pass


class DailyLimitReached(Exception):
    """OpenRouter's daily free-model quota is used up; retrying today is pointless."""


_DAILY_LIMIT_RE = re.compile(r"free-models-per-day|per[- ]day|daily", re.I)


def _is_daily_limit(*parts) -> bool:
    return any(p and _DAILY_LIMIT_RE.search(str(p)) for p in parts)


def _error_text(err: APIStatusError) -> str:
    try:
        return f"{err.message} {err.response.text}"
    except Exception:
        return str(err)


def _sleep_backoff(attempt: int, retry_after: Optional[float] = None) -> float:
    delay = min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * (2 ** attempt))
    delay = delay * (0.5 + random.random())  # jitter
    if retry_after:
        delay = max(delay, retry_after)
    time.sleep(delay)
    return delay


def _retry_after(err: APIStatusError) -> Optional[float]:
    try:
        val = err.response.headers.get("retry-after")
        return float(val) if val else None
    except Exception:
        return None


def call_model(client: OpenAI, model: str, subject: str, body: str) -> str:
    """One chat completion. Retries rate limits / transient errors with exponential backoff."""
    last_err = "unknown"
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(subject, body)},
                ],
            )
            # OpenRouter can return HTTP 200 with an error payload (e.g. upstream rate limit).
            err = getattr(resp, "error", None)
            if err:
                code = err.get("code") if isinstance(err, dict) else None
                if code == 429 and _is_daily_limit(json.dumps(err, default=str)):
                    raise DailyLimitReached(str(err.get("message", err)))
                last_err = f"provider error {code}"
                if code in (429, 500, 502, 503, 504, None):
                    d = _sleep_backoff(attempt)
                    print(f"    provider error {code}; backing off {d:.1f}s", flush=True)
                    continue
                raise RuntimeError(last_err)
            if not resp.choices:
                last_err = "empty response (no choices)"
                d = _sleep_backoff(attempt)
                print(f"    empty response; backing off {d:.1f}s", flush=True)
                continue
            return resp.choices[0].message.content or ""
        except RateLimitError as e:
            if _is_daily_limit(_error_text(e)):
                raise DailyLimitReached(e.message) from None
            last_err = "HTTP 429 rate limit"
            d = _sleep_backoff(attempt, _retry_after(e))
            print(f"    rate limited (429); backing off {d:.1f}s", flush=True)
        except APIStatusError as e:
            if e.status_code == 429 and _is_daily_limit(_error_text(e)):
                raise DailyLimitReached(e.message) from None
            if e.status_code == 429 or e.status_code >= 500:
                last_err = f"HTTP {e.status_code}"
                d = _sleep_backoff(attempt, _retry_after(e))
                print(f"    HTTP {e.status_code}; backing off {d:.1f}s", flush=True)
            else:
                raise RuntimeError(f"HTTP {e.status_code}: {type(e).__name__}") from None
        except (APIConnectionError, APITimeoutError) as e:
            last_err = type(e).__name__
            d = _sleep_backoff(attempt)
            print(f"    {last_err}; backing off {d:.1f}s", flush=True)
    raise TransientExhausted(f"gave up after {MAX_TRANSIENT_RETRIES + 1} attempts: {last_err}")


def parse_json(text: str) -> dict:
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fall back to the outermost {...} block.
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def grounding_errors(ext: Extraction, body: str) -> list[str]:
    """Cheap hallucination guard: account numbers and amounts must appear in the email."""
    errs = []
    flat = re.sub(r"\s+", "", body).upper()
    amounts_in_body = set()
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", body):
        try:
            amounts_in_body.add(Decimal(m.replace(",", "")).quantize(Decimal("0.01")))
        except InvalidOperation:
            pass
    for i, p in enumerate(ext.payments, 1):
        if p.account_number.upper() not in flat:
            errs.append(f"payment {i}: account_number {p.account_number!r} not found in email")
        if p.old_account_number and p.old_account_number.upper() not in flat:
            errs.append(f"payment {i}: old_account_number {p.old_account_number!r} not found in email")
        if p.amount not in amounts_in_body:
            errs.append(f"payment {i}: amount {p.amount} not found in email")
    return errs


def extract_email(client: OpenAI, model: str, subject: str, body: str) -> Extraction:
    """Call the model, validate, retry up to MAX_VALIDATION_ATTEMPTS on invalid output."""
    problems = []
    for attempt in range(1, MAX_VALIDATION_ATTEMPTS + 1):
        raw = call_model(client, model, subject, body)
        try:
            ext = Extraction.model_validate(parse_json(raw))
        except json.JSONDecodeError as e:
            problems.append(f"attempt {attempt}: invalid JSON ({e.msg})")
            continue
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(map(str, er['loc']))}: {er['msg']}" for er in e.errors()[:5])
            problems.append(f"attempt {attempt}: schema validation failed ({msgs})")
            continue
        g = grounding_errors(ext, body)
        if g:
            problems.append(f"attempt {attempt}: " + "; ".join(g))
            continue
        return ext
    raise ValueError(" | ".join(problems))


# --------------------------------------------------------------------------
# Progress (resume)
# --------------------------------------------------------------------------

def load_progress(path: Path) -> dict[str, dict]:
    state: dict[str, dict] = {}
    if not path.exists():
        return state
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a half-written last line after a crash
            state[rec["email_id"]] = rec  # last record per email wins
    return state


def append_progress(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------
# Review flags (rule-based, no model call)
# --------------------------------------------------------------------------

def _domain(email: str) -> str:
    return email.rpartition("@")[2].strip().lower()


def _usual_domains(emails: pd.DataFrame) -> dict[str, set[str]]:
    """email_id -> the most common sender domain(s) in the same client's OTHER emails."""
    by_client: dict[str, list[tuple[str, str]]] = {}
    for row in emails.itertuples(index=False):
        by_client.setdefault(row.client_id, []).append((row.email_id, _domain(row.sender_email)))
    usual: dict[str, set[str]] = {}
    for items in by_client.values():
        for eid, _ in items:
            counts: dict[str, int] = {}
            for other_id, d in items:
                if other_id != eid:
                    counts[d] = counts.get(d, 0) + 1
            top = max(counts.values(), default=0)
            usual[eid] = {d for d, c in counts.items() if c == top}  # empty if no other emails
    return usual


def review_notes(rows: list[dict], emails: pd.DataFrame) -> list[list[str]]:
    """Review notes for each payment row. `emails` must be the full input, so the
    client's usual sender domain is judged from all of its emails."""
    usual = _usual_domains(emails)
    bodies = dict(zip(emails["email_id"], emails["email_body"]))
    subjects = dict(zip(emails["email_id"], emails["subject"]))
    refs_per_email: dict[str, list[str]] = {}
    for r in rows:
        refs_per_email.setdefault(r["email_id"], []).append(r.get("reference") or "")

    out = []
    for r in rows:
        notes = []
        if not r.get("payment_date"):
            notes.append(NOTE_NO_DATE)
        if r.get("bank_change_requested") in (True, "True", "true"):
            notes.append(NOTE_BANK_CHANGE)
        dom_ok = usual.get(r["email_id"])
        if dom_ok and _domain(r["sender_email"]) not in dom_ok:
            notes.append(NOTE_DOMAIN)
        ref = r.get("reference") or ""
        refs = refs_per_email[r["email_id"]]
        if ref and len(refs) > 1 and refs.count(ref) > 1:
            notes.append(NOTE_SHARED_REF)
        if ref and str(r.get("is_forwarded_thread", "")).lower() == "true":
            new, marker, quoted = bodies.get(r["email_id"], "").partition(FORWARD_MARKER)
            new = subjects.get(r["email_id"], "") + "\n" + new  # the subject is part of the new message
            if marker and ref.lower() not in new.lower() and ref.lower() in quoted.lower():
                notes.append(NOTE_QUOTED_REF)
        out.append(notes)
    return out


def add_review_columns(rows: list[dict], emails: pd.DataFrame) -> None:
    for r, notes in zip(rows, review_notes(rows, emails)):
        r["needs_review"] = "true" if any(n not in INFO_NOTES for n in notes) else "false"
        r["review_note"] = REVIEW_NOTE_JOINER.join(notes)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def resolve_input(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    sys.exit(f"Input file not found: {p} (put client_emails.csv in the project folder, "
             "or pass --input PATH)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="client_emails.csv")
    ap.add_argument("--output", default="payment_table.csv")
    ap.add_argument("--failed", default="failed_emails.csv")
    ap.add_argument("--progress", default="progress.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N emails (for testing)")
    ap.add_argument("--redo", default=None, metavar="IDS",
                    help="re-extract only these email IDs (comma or space separated), even if already done; "
                         "all other emails are left as they are")
    ap.add_argument("--rebuild", action="store_true",
                    help="no model calls: rebuild the output files (with review flags) from progress.jsonl")
    args = ap.parse_args()
    redo = {x for x in re.split(r"[,\s]+", args.redo or "") if x}
    if args.redo is not None and not redo:
        sys.exit("--redo needs at least one email ID")
    if redo and args.limit is not None:
        sys.exit("--redo and --limit cannot be used together")
    if args.rebuild and redo:
        sys.exit("--rebuild and --redo cannot be used together")

    if not args.rebuild:
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        model = os.getenv("OPENROUTER_MODEL")
        if not api_key or not model:
            sys.exit("OPENROUTER_API_KEY and OPENROUTER_MODEL must be set in .env (see .env.example)")
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key, timeout=120, max_retries=0)

    emails = pd.read_csv(resolve_input(args.input), dtype=str, keep_default_na=False)
    missing = [c for c in META_COLUMNS + ["subject", "email_body"] if c not in emails.columns]
    if missing:
        sys.exit(f"Input is missing columns: {missing}")
    all_emails = emails
    emails_read = len(emails)
    if args.limit is not None:
        emails = emails.head(args.limit)
    scope = len(emails)
    unknown = sorted(redo - set(emails["email_id"]))
    if unknown:
        sys.exit(f"--redo: email IDs not in the input: {unknown}")

    progress_path = Path(args.progress)
    state = load_progress(progress_path)

    print(("Rebuild from progress, no model calls" if args.rebuild else f"Model: {model}")
          + f" | emails in scope: {scope} | already recorded: "
          f"{sum(1 for e in emails['email_id'] if state.get(e, {}).get('status') == 'done')} done"
          + (f" | redo: {len(redo)} email(s)" if redo else ""))

    stopped_reason = None
    redo_kept: list[str] = []
    for n, row in enumerate(emails.itertuples(index=False), 1):
        eid = row.email_id
        prev = state.get(eid)
        if args.rebuild:
            break
        if redo:
            if eid not in redo:
                continue  # --redo touches only the listed emails
        elif prev and prev["status"] == "done":
            continue  # resume: skip finished emails; previously failed ones are retried
        print(f"[{n}/{scope}] {eid} ...", flush=True)
        try:
            ext = extract_email(client, model, row.subject, row.email_body)
            rec = {"email_id": eid, "status": "done",
                   "payments": [p.model_dump(mode="json") for p in ext.payments]}
            print(f"    ok: {len(ext.payments)} payment(s)")
        except DailyLimitReached as e:
            # Not this email's fault: leave it (and everything after it) unrecorded
            # so the next run picks up here.
            stopped_reason = f"OpenRouter daily free limit reached ({e})"
            print(f"    STOPPING: {stopped_reason}", flush=True)
            break
        except Exception as e:  # never drop an email silently
            reason = str(e) or type(e).__name__
            if redo and prev and prev["status"] == "done":
                # A failed redo must not throw away a good earlier result.
                print(f"    REDO FAILED, keeping previous result: {reason}")
                redo_kept.append(eid)
                continue
            rec = {"email_id": eid, "status": "failed", "reason": reason}
            print(f"    FAILED: {reason}")
        append_progress(progress_path, rec)
        state[eid] = rec

    # Build outputs from progress for every email in scope.
    out_rows, failed_rows, pending = [], [], 0
    for row in emails.itertuples(index=False):
        rec = state.get(row.email_id)
        meta = {c: getattr(row, c) for c in META_COLUMNS}
        if rec is None:
            pending += 1  # not attempted yet (run stopped early); next run continues
        elif rec["status"] == "done":
            for i, p in enumerate(rec["payments"], 1):
                out_rows.append({**meta, "payment_index": i, **p})
        else:
            failed_rows.append({"email_id": row.email_id, "reason": rec.get("reason", "unknown")})

    add_review_columns(out_rows, all_emails)
    pd.DataFrame(out_rows, columns=OUTPUT_COLUMNS).to_csv(args.output, index=False)
    pd.DataFrame(failed_rows, columns=["email_id", "reason"]).to_csv(args.failed, index=False)

    done = sum(1 for e in emails["email_id"] if state.get(e, {}).get("status") == "done")
    failed = len(failed_rows)
    print()
    print("Summary")
    print(f"  emails read:   {emails_read}" + (f" (limited to first {scope})" if args.limit is not None else ""))
    print(f"  emails done:   {done}")
    print(f"  emails failed: {failed}")
    print(f"  not yet done:  {pending}" + ("  (rerun to continue)" if pending else ""))
    print(f"  rows written:  {len(out_rows)}  -> {args.output}")
    print(f"  need review:   {sum(r['needs_review'] == 'true' for r in out_rows)} of {len(out_rows)} rows")
    for note in ALL_NOTES:
        hits = sum(note in r["review_note"].split(REVIEW_NOTE_JOINER) for r in out_rows)
        print(f"    {hits:4d}  {note}" + ("  (information only)" if note in INFO_NOTES else ""))
    if failed:
        print(f"  failures listed in {args.failed}")
    if redo_kept:
        print(f"  redo failed (previous result kept): {', '.join(redo_kept)}")
    if stopped_reason:
        print(f"  STOPPED EARLY: {stopped_reason}")
    if done + failed + pending != EXPECTED_EMAILS:
        print(f"  WARNING: done + failed + not yet done = {done + failed + pending}, expected {EXPECTED_EMAILS}"
              + (" (expected while --limit is used)" if args.limit is not None else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
