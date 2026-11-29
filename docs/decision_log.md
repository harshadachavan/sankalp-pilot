# Decision log

Every place where the design was silent, two sources disagreed, or the data could not answer. Each entry says what the pilot does
now, why, and what would change it. The numbers live in `sankalp/config.py`. Source names: Doc 1 to 6 are the pack documents,
"ruling" is a stakeholder decision in GitHub Discussion #58, "Final Design" is `Project Sankalp - Final Agent Design`.

## Open questions from the design (handled by a working assumption)

| # | Question | What the pilot does | What would change it |
|---|---|---|---|
| Q2 | Which PTS applies to a claim | PTS on the latest invoice line for that SKU dated on or before the claim date (Doc 2 5.7). No price found: flag `PRICE_UNCLEAR`, a person decides | Client confirms the rule |
| Q6 | Where total shelf life comes from | Batch manufacture date to expiry date (not the SKU master months) | Client confirms |
| Q7 | The expiry day fits both windows | It passes both and is never a type mismatch | Client confirms |
| Q9 | Working days, no holiday calendar | Tracking shows weekdays open (Mon to Fri) and labels the gap. The register has no verification date, so the 10-day rule and the 95% C&F target are shown for information only | A verification date and a holiday calendar |
| Q10 | Short threshold and `TOP_N_EXPLAINED` | "Short" = zero stock. `TOP_N_EXPLAINED = 10` | Kavita gives the numbers |

## Choices I made where the design was silent

1. **Decision values beyond approve, reject, needs a person, separate route.**
   `not_found` (a claim number that is not in the register, or a stock/scheme query with no matching record), `info` (a status question
   about an existing claim, looked up and not checked), and the stock flags `flag_short`, `flag_excess`, `flag_at_risk`,
   `flag_blocked`, `flag_early_warning`, `flag_possible_fefo_skip`, `flag_unmet_order`. Reason: the Build Guide asks for a "not found" screen state,
   and a status email is not a claim to be approved or rejected.
2. **Non-claims and status emails never reach the model.** Code decides the email's intent (claim, status question, not a claim) first.
   Reason: no cost, and no chance of a model "approving" something that is not a claim.
3. **Same line twice in one email: the second is held** (`DUPLICATE_LINE_IN_EMAIL`). Reason: the Q&A ruling says never credit the same goods twice.
4. **A "resend" with no earlier claim in the register** gets the flag `RESEND_ORIGINAL_NOT_FOUND` (a stop, needs a person, if the window also fails).
   Reason: the window must be judged on the ORIGINAL claim's date (Neha ruling), which is unknown, so neither a reject nor an approve is safe.
5. **A mistyped batch is never auto-corrected** (`K23O0830` is not turned into `K2300830`). It stops at C1.4: needs a person. Reason: nothing is guessed (G6).
6. **A personal or unknown sender cannot be tied to a stockist**, so the line stops at C1.5. The mailbox rule code is only a hint (M5).
7. **Same batch on two snapshot rows is added up** before the expiry checks, so one batch is judged once.
8. **K3 "whole window"** = every invoice of that stockist and SKU from the 22nd to month-end in a quarter's last month (the calendar month otherwise),
   scheme-coded or not. If the single invoice is below 1.5 x the average but the window is above it, a person decides (the policy does not say which count applies).
   The average uses the previous non-scheme months only (up to 3, looking back up to 7 months).
9. **K5 is an estimate**: packs bought in the 3 months to the scheme invoice (paid + free), minus 3 months of normal buying, in months of normal buying.
   Secondary sales are not visible, so it only warns.
10. **Stock outward** = non-scheme paid packs from `primary_sales` over the 3 months to the as-of date, divided by 3. A repeated unmet order
    (same stockist, SKU and quantity) counts once.
11. **Allocation shares are labelled "inferred"** (FY25 dispatch shares, and shares reset from the 6 months before the current quarter). The allocation tab is not in the extracts.
12. **Possible FEFO skip**: a dispatched batch expires more than 60 days after the earliest batch held at the prior month-end, and that older batch had enough stock.
    Only monthly snapshots (from Apr 2026) are used. It is only ever "possible".
13. **Dispatch checks look at the last 3 months of invoices.** `AS_OF_DATE = 2026-09-30` (the extracts end there) is "today" for ages and cover.
14. **PTS for a claim's value** is the PTS on the latest invoice line for that SKU on or before the claim date. The claimed value in the register is shown, not enforced.

## Where I followed the Final Design over an older document

- `intake` keeps the raw email text and hands it to the model as data only. It does NOT strip commands (Final Design, "Prompt injection").
- Batches missing from `batch_master` escalate ("batch predates the data"); there is no date cutoff (Final Design, "Archived batches").
- The no-invoice route needs a supply match, a quantity within it, a date on or after 1 Apr 2025 and a written approval that names the claim (Final Design, C4.3).
- A type mismatch (labelled near expiry, dates fit Expired) goes to a person; it is not silently corrected (Change 8).
- A quantity above supply is a flag, so the line goes to a person (it is not a reject).

## Known gaps (said plainly)

- Deployed on Vercel at https://sankalp-pilot-peach.vercel.app by the project owner. Vercel passes the function the rewrite target, so `vercel.json` carries the original path as `?__p=` and `api/index.py` restores it (see the comment in `normalise_path`).
- Token cost was **measured on 10 claim emails** through OpenRouter: average 520 input + 156 output tokens per request, 2.0 model calls (sample of 10, not a full month). Rupees per request are **not stated**: set `SANKALP_IN_PRICE`, `SANKALP_OUT_PRICE`, `SANKALP_USD_INR` from the model's current price and re-run `scripts/measure_cost.py`.
- The check set (36 records) was written by hand from the policy and the data, and its expected answers are not yet signed off by a second person (`hand_verified`).
- Tracking cannot compute the 10-working-day rule or the 95% C&F target (no verification date in the register).
- Voice-note transcripts were supplied, not produced here, and should be checked by a native speaker before they are quoted.
- Unchecked figures from the Final Design review list: "44 to 48% snapshot under-reporting", "INR 3.91 Cr / 640 lines / INR 3.29 Cr". INR 3.91 Cr is reproduced as Hooghly's total stock value on 30 Sep 2026; the other two are not.

## Changes after the code review (Nov 2026)

- **An unknown email id is `not_found`.** `EML-999` used to come back as "a status question with no claim number". It now says the email is not in `claim_emails.csv` (G6: nothing is guessed).
- **The explanation may not contradict the decision.** `verify.py` also rejects a model text that states a verdict other than the item's DECISION (approve -> approve; reject -> reject; anything else -> no verdict). Verdict words: approve, accept, "eligible for credit" / reject, decline, deny, refuse, "not eligible" (with -s/-ed/-ing). The reason is NOT used to allow a verdict: C09 is needs-a-person and its reason says "cannot be checked or rejected". Words quoted from the item's own code-written reason or facts are ignored, so the fixed template always passes. "approval" and `NO_INVOICE_NOT_APPROVED` are not verdicts. A redraft, then the template, as for an invented fact. Strict on purpose: "do not approve yet" in a needs-a-person text also falls back to the template.
- **New config entries (no value changed):** `PRICE_DROP_DAYS = 30` (R21), `ALLOCATION_BASE_FROM/TO` (FY25), `MONTHLY_SNAPSHOTS_FROM = 2026-04-30` (data fact), `HOOGHLY_CNF = "CF-E01"`, `MODEL_TIMEOUT_SECONDS = 25`.
- **The stock branch reads `DISPATCH_LOOKBACK_MONTHS`.** It read `SCHEME_LOOKBACK_MONTHS` by mistake; both are 3, so no number changed.
- **Model timeout 25 s of wall-clock time per call, Vercel `maxDuration` 90 s.** A request makes at most `MAX_MODEL_CALLS = 3` (read, explain, one redraft; a test counts them on a real run). The urllib timeout only limits each wait for data, so the call runs in a worker thread and is abandoned after 25 s; a slow model falls back to the offline reader/template instead of a 504.
- **The two `tests/test_cases_catalog` files stay.** Nothing reads them, but they are supplied course material.

## Input gate (Nov 2026)
- **Pasted claim text is checked in code before any model call** (`rules.check_pasted_text`, called first in `intake`). Under `MIN_TEXT_CHARS = 15` characters ("hi", "test") or over `MAX_TEXT_CHARS = 5000` is a plain error and ends at `error_end`: no model call, no token cost. Assumption: the 30 real emails are 38 to 368 characters, and a test checks every one of them still passes. An email id, a claim number and a JSON row are exact formats and skip the gate.
- **A result code alone settled is not sent to the model to explain.** `NOT_A_CLAIM`, `EMAIL_NOT_FOUND` and `CLAIM_NOT_FOUND` (`NO_MODEL_REASONS`) use the fixed template; nothing was checked, so the model has nothing to add. Before, a non-claim message skipped the reading call but still paid for the explaining call.
- **No link check.** Unlike a public chat desk, the pilot never opens a link and the text is data (hard rule 5). No real email contains a link; if one did, blocking the claim would hide it from the claims team. Revisit if links start to appear.
- **Not a topic-word check either.** `classify_email_intent` already decides in code (batch, quantity or claim number) whether text is a claim; text with none goes to `not_a_claim`, now free.

## C&F codes in the stock snapshot (Nov 2026)
- **165 rows of `cnf_stock_snapshot.csv` write the C&F code without its hyphen** (`CFE01` for `CF-E01`, and the same for all six C&Fs). The `cnf_city` column on those rows agrees (CFE01 = Kolkata = CF-E01). Every other extract uses the hyphen. The course's own cleaned set (`attach/data_clean.zip`, `cleaning_log.csv`, rule "C&F code format") already rewrites exactly these 165 rows; the `cleaned_data/` copy used here missed them.
- Read as written, they made a 7th "C&F" whose stock matched no sales: 227 C&F-SKU pairs instead of 216, 11 "zero outward" pairs (all of them this bug), and 12 batches called at risk only because their sales were not found.
- **Fixed on load** in `data.py` with `rules.normalise_cnf_code`: only the exact shape `CF` + region letter + 2 digits is rewritten; anything else is left as written. The supplied CSV is not edited.
- Stock figures that change: pairs 227 -> 216; zero-outward 11 -> 0; batches at risk 87 -> 75; value at risk INR 2,33,47,783 -> 2,08,28,982; excess pairs 23 -> 24; CDC return requests 33 -> 35; early warnings 40 -> 42; dispatch lines flagged 2,357 -> 2,393. Tracking, scheme and all 36 check-set answers are unchanged.
