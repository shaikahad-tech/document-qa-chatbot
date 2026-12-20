# Meridian Analytics Platform — Product Handbook

**Version 4.2 · Effective 1 March 2026 · Owner: Platform Product Group**

This handbook is the single source of truth for how the Meridian analytics
platform behaves in production. It is written for support engineers, solutions
architects and customer success managers. It is a fictional document created
for demonstration purposes.

## 1. Plans and entitlements

Meridian is sold in three plans: **Starter**, **Growth** and **Enterprise**.

| Plan | Seats included | Monthly event quota | Data retention | Support SLA |
|---|---|---|---|---|
| Starter | 5 | 2 million events | 6 months | 2 business days |
| Growth | 25 | 25 million events | 24 months | 8 business hours |
| Enterprise | Unlimited | Custom (default 250 million) | 60 months | 1 hour, 24x7 |

Overage is billed at INR 0.42 per thousand events on Starter, INR 0.31 per
thousand on Growth, and is included up to the contractual ceiling on
Enterprise. Quotas reset on the first day of each calendar month at 00:00 UTC,
not on the billing anniversary.

Seats are counted by *distinct user identity that has logged in during the
billing period*. Service accounts do not consume a seat. A seat that is unused
for 45 consecutive days is automatically released and can be reassigned.

## 2. Data ingestion

The ingestion API accepts JSON batches over HTTPS at
`https://ingest.meridian.example/v2/events`. A single request may contain at
most 5,000 events and 8 MB of compressed payload. Larger volumes must use the
bulk upload endpoint, which accepts NDJSON files up to 2 GB and returns a
job identifier.

Ingestion is at-least-once. Clients must send an `idempotency_key` per event
to make retries safe; the platform deduplicates on that key for 72 hours.
Events that fail schema validation are written to the dead-letter queue and
retained for 14 days, after which they are purged without further notice.

The platform assigns a server timestamp if `client_ts` is missing or more than
10 minutes in the future. Events with a `client_ts` older than the plan's
retention window are rejected with HTTP 422.

## 3. Query engine and dashboards

The query engine supports three modes: **realtime** (last 6 hours, sub-second),
**standard** (up to 24 months, 2 to 20 seconds) and **archive** (beyond the
standard window, up to 15 minutes, Enterprise only).

A dashboard may contain at most 40 tiles. Tiles refresh automatically every
60 seconds in realtime mode; scheduled refresh is available in 15-minute,
hourly and daily cadences. Results are cached for 5 minutes by default, keyed
on the query hash and the caller's row-level permission set.

Row-level security is configured per dataset with attribute-based rules. A user
with no matching rule sees zero rows rather than an error — this is intentional
and is the most common cause of "empty dashboard" support tickets.

## 4. Reliability and incidents

The published availability target is **99.9% monthly** for the ingestion API
and **99.5% monthly** for the query engine. Planned maintenance happens in a
weekly window on Sunday 02:00 to 04:00 IST and is excluded from the
availability calculation.

Incident severities:

- **SEV-1** — ingestion or login unavailable for any customer. Response: 15
  minutes, updates every 30 minutes, post-incident review within 5 business days.
- **SEV-2** — degraded query performance or one region affected. Response: 1
  hour, updates every 2 hours, review within 10 business days.
- **SEV-3** — single-feature failure or a workaround exists. Response: 1
  business day, no formal review required.

Every SEV-1 and SEV-2 receives a written post-incident review shared with
affected customers within 5 business days of resolution.

## 5. Security and compliance

Data is encrypted in transit with TLS 1.3 and at rest with AES-256. Encryption
keys are rotated every 90 days. Customer data is stored in the region selected
at provisioning time and is never replicated across regions without a written
request.

Meridian holds SOC 2 Type II, ISO 27001 and is GDPR-ready with a signed data
processing addendum. Penetration tests are performed twice a year by an
external firm; the summary letter is available under NDA.

Personal data deletion requests are honoured within 30 days across primary
storage, backups and derived aggregates. Deletion is irreversible.

## 6. Billing, refunds and cancellation

Invoices are issued on the 1st of each month in INR and are payable within 15
days. Late payment suspends ingestion after a 7-day grace period; dashboards
remain readable for 30 days after suspension.

Annual plans may be cancelled within 30 days of purchase for a full refund. After
30 days, cancellation is effective at the end of the term and unused months are
not refunded. Monthly plans require 30 days' notice and are not pro-rated.

## 7. Support channels

Support is available by in-app chat, email at `support@meridian.example` and a
24x7 phone line for Enterprise customers. The status page at
`status.meridian.example` is the authoritative source during an incident;
support agents must not speculate beyond the status page entry.

Escalation path: Support Engineer → Support Lead → On-call Platform Engineer →
Engineering Manager. A customer may request escalation to a manager at any time
and the request must be honoured immediately, without justification.
