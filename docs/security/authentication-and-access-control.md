# Authentication and access control

This document describes how AegisRAG authenticates users and decides what
they may do, as implemented today, and the limitations of that design. It
covers user accounts, sessions, role-based access control (RBAC), document
access control (ACL) and security events.

Documents consist of metadata (an owner and a title), their permissions
and, when uploaded, a file with its extracted text chunks (see
[document-ingestion.md](document-ingestion.md)). Embeddings, retrieval and
generation are **not implemented yet**. The access rules below apply
unchanged to uploaded content, and were built so that the retrieval
pipeline can reuse them (see
[Use by the future retrieval pipeline](#use-by-the-future-retrieval-pipeline)).

## Principles

* **PostgreSQL is the only source of truth** for identities, roles,
  permissions, document ownership and document grants. Access tokens carry
  no roles or permissions, and ChromaDB will never be consulted for an
  access decision.
* **Every request re-reads the caller's account, roles and permissions**
  from PostgreSQL. Disabling an account, removing a role, changing a role's
  permissions or revoking a document grant takes effect on the next request.
* **Endpoints check permissions, never role names.** Roles are data that
  administrators can change; code depends only on the permission catalogue.
* **Deny by default.** Missing or invalid credentials give `401`; a missing
  permission gives `403`; a document the caller cannot see gives `404`,
  identical to a document that does not exist.
* **No secrets in responses or logs**: no password hashes, access or refresh
  tokens, signing keys, e-mail addresses in security events, or database
  error messages.

## Accounts and passwords

* Passwords are hashed with **Argon2id** (`argon2-cffi`). Defaults: 3
  iterations, 64 MiB, parallelism 4. Production refuses to start with less
  than 19 MiB (19456 KiB) and 2 iterations (OWASP minimum). Hashes are
  upgraded transparently at login when the cost settings increase
  (`password_rehashed` event).
* Password policy: 12 to 128 characters after Unicode NFKC normalisation;
  no composition rules. A per-process semaphore
  (`AEGIS_PASSWORD_HASH_MAX_CONCURRENCY`) bounds the memory used by
  simultaneous hashes; when it is exhausted the request gets `503`
  instead of queueing.
* E-mail addresses are trimmed, lower-cased, restricted to ASCII and
  unique.
* **Self-registration** creates accounts with the `user` role only; the
  request cannot choose roles. It is on by default in development and off
  in production (`AEGIS_ALLOW_SELF_REGISTRATION` overrides). Registration
  answers `202` whether or not the address is already taken, and hashes the
  password in both cases, so it cannot be used to discover accounts.
* **Administrators are created only by `python -m scripts.create_admin`**,
  never through the API. The script prompts for the password (or reads it
  from standard input with `--password-stdin`); it never takes it as an
  argument or environment variable.

## Login, lockout and rate limiting

* A failed login always returns the same `401` "Invalid email or password.",
  whether the account is unknown, locked or disabled, or the password is
  wrong. For unknown and locked accounts a dummy hash is verified, so their
  response time matches a real password check.
* After `AEGIS_LOGIN_MAX_FAILED_ATTEMPTS` consecutive failures (default 5)
  the account is locked for `AEGIS_LOGIN_LOCKOUT_MINUTES` (default 15). The
  failure counter is updated atomically in SQL, so parallel guesses cannot
  exceed the limit. An administrator can clear a lockout
  (`POST /users/{id}/unlock`).
* Login, registration, token refresh and password change are rate-limited
  per client IP address (`AEGIS_AUTH_RATE_LIMIT_PER_MINUTE`, default 20,
  separate budget per operation) and answer `429` with `Retry-After`.

## Tokens and sessions

**Access tokens** are JWTs signed with HS256 using `AEGIS_JWT_SECRET_KEY`
(at least 32 bytes; required in production; without it, authentication
endpoints answer `503` and protected endpoints are unavailable). They
expire after 15 minutes and contain only standard claims (`iss`, `aud`,
`sub`, `jti`, `iat`, `nbf`, `exp`) and `typ=access`. Verification pins the
algorithm, issuer, audience and token type.

**Refresh tokens** are random opaque strings (256 bits). Only their SHA-256
hash is stored. Each login starts a *session family*:

* Every refresh **rotates** the token: the presented token is marked used
  and a new one is issued. The row is locked (`SELECT ... FOR UPDATE`), so
  two concurrent refreshes cannot both succeed with the same token.
* **Reuse detection**: presenting an already-used token revokes the whole
  family (`refresh_token_reuse_detected`), because either the client or an
  attacker holds a stolen copy.
* A refresh token expires after 7 days without use, and a family after 30
  days in total, whatever its activity.

**Revocation**:

| Action | Effect |
|---|---|
| `POST /auth/logout` | Revokes that refresh-token family. The current access token stays valid until it expires (at most 15 minutes). |
| `POST /auth/logout-all` | Revokes all families and every access token issued before now (`users.tokens_valid_after`). |
| Password change | Same as logout-all; the caller receives a new token pair. |
| Account disabled by an administrator | Refresh tokens are revoked; access tokens stop working immediately because the account status is checked on every request. |

## Role-based access control

The permission catalogue (`app/security/permissions.py`, seeded by migration):

| Permission | Allows |
|---|---|
| `users:read` | List and view user accounts |
| `users:manage` | Disable or enable accounts, change display names, clear lockouts |
| `roles:read` | List roles and the permission catalogue |
| `roles:manage` | Create, change and delete custom roles |
| `roles:assign` | Assign and remove roles |
| `documents:create` | Create documents |
| `documents:query` | Search and ask questions, over documents the caller can read only (added with the RAG pipeline; see `rag-pipeline.md`) |
| `documents:manage_any` | Manage the permissions and ownership of any document, **without reading it** |
| `documents:read_any` | Read any document. **Granted to no role by default** |
| `audit:read` | Reserved for the future audit-log API; currently unused |

Built-in roles: `admin` (every permission except `documents:read_any`) and
`user` (`documents:create`, `documents:query`). Further roles (for example Manager, Employee,
Viewer) are created as data through `/roles`; no code change is needed.

Rules that prevent privilege escalation:

* **No self-modification**: nobody can change their own status, roles or
  document grants.
* **Delegation ceiling**: a caller can only create roles with, add to a
  role, or assign a role containing, permissions they hold themselves.
* **Target ceiling**: a caller cannot manage an account that holds
  permissions they do not hold.
* **Last administrator**: the last active administrator cannot be disabled
  or lose the `admin` role. Concurrent attempts are serialised with a row
  lock on the `admin` role.
* The `admin` role's permissions cannot be changed; system roles cannot be
  deleted; roles cannot be renamed; a role still assigned to users cannot
  be deleted.

## Document access control

Each document has exactly one **owner** and any number of **grants**, each
to one user or one role, at one of four ordered levels:

| Level | Allows |
|---|---|
| `read` | See the document |
| `write` | `read`, and change it (currently: rename) |
| `delete` | `write`, and delete it |
| `admin` | `delete`, and manage its grants |

A caller's **effective level** is:

* `admin` for the owner; otherwise
* the highest of their own user grant and the grants of the roles they
  currently hold; and
* at least `read` if they hold `documents:read_any`.

`documents:manage_any` adds the right to manage grants and ownership, but
**no content access** (decision D3: administrators manage documents but do
not read them). To stop management rights from turning into read access, a
caller acting only through `documents:manage_any` cannot grant access to
themselves, grant access to a role they hold, or transfer ownership to
themselves.

Other rules:

* No access at all → `404 document_not_found`, indistinguishable from a
  missing document, so document IDs cannot be probed. Some access but too
  little → `403 document_access_denied`.
* Only managers (the owner, `admin` grantees, `documents:manage_any`) can
  view or change grants. Nobody can grant themselves access, and the owner
  cannot be given a grant.
* Ownership can be transferred by the owner or by `documents:manage_any`
  holders, only to an active account. The previous owner can optionally
  keep access at a chosen level. `admin` grantees cannot transfer ownership.
* Any grantee can remove their own user grant (`DELETE /permissions/me`).
* The ACL listing shows grantees' user IDs and display names, never their
  e-mail addresses.
* Database constraints enforce one grantee per grant, the level range and
  one grant per document and grantee. Deleting a role deletes its grants.
  There is no API to delete users (accounts are disabled instead); at the
  database level a user who owns documents cannot be deleted until
  ownership is transferred.

### Use by the future retrieval pipeline

`app/services/document_access.py` provides the two functions retrieval must
use:

1. `accessible_document_ids(principal, min_level)`: a SQL subquery of the
   document IDs the caller may read, to restrict the vector search **before**
   it runs (as a ChromaDB metadata filter built from PostgreSQL).
2. `authorized_subset(session, principal, document_ids)`: a re-check, in
   PostgreSQL, of the documents behind the retrieved chunks, **immediately
   before** they are placed in the model's context. Chunks of any document
   not returned are dropped.

The second check is what guarantees that unauthorised chunks never enter the
LLM context, even if the vector store's metadata is stale or wrong.

## Security events

Security events are JSON log lines on the `aegisrag.security` logger. Each
carries the request ID (`request_id`), so it can be matched with the request
log. They identify people by user ID only: never by e-mail address, display
name, IP address, password or token. Document events contain IDs, never
titles.

| Event | Level | Fields |
|---|---|---|
| `user_registered` | INFO | `user_id` |
| `registration_duplicate_email` | INFO | none |
| `login_succeeded` | INFO | `user_id` |
| `login_failed` | INFO / WARNING | `reason` (`unknown_account`, `bad_password`, `locked`, `disabled`, `state_changed`), `user_id` when known |
| `account_locked` | WARNING | `user_id`, `lockout_minutes` |
| `password_rehashed` | INFO | `user_id` |
| `password_changed` | WARNING | `user_id`, `sessions_revoked` |
| `logout` | INFO | `user_id` |
| `logout_all` | WARNING | `user_id`, `sessions_revoked` |
| `refresh_token_reuse_detected` | WARNING | `user_id`, `family_id` |
| `access_token_rejected` | INFO (expired) / WARNING | `reason` (`expired`, `invalid`, `account_inactive_or_revoked`), `user_id` when known |
| `rate_limit_exceeded` | WARNING | `scope` |
| `permission_denied` | WARNING | `actor_id`, `missing_permissions` |
| `operation_denied` | WARNING | `actor_id`, `code` (for example `self_modification`, `insufficient_privileges`, `last_admin`) |
| `user_status_changed` | WARNING | `actor_id`, `user_id`, `status` |
| `user_unlocked` | INFO | `actor_id`, `user_id` |
| `role_assigned`, `role_removed` | WARNING | `actor_id`, `user_id`, `role` |
| `role_created` | WARNING | `actor_id`, `role`, `permissions` |
| `role_permissions_changed` | WARNING | `actor_id`, `role`, `added`, `removed` |
| `role_deleted` | WARNING | `actor_id`, `role` |
| `document_created` | INFO | `actor_id`, `document_id` |
| `document_deleted` | WARNING | `actor_id`, `document_id` |
| `document_uploaded` | INFO | `actor_id`, `document_id`, `file_format`, `size_bytes` |
| `document_upload_rejected` | WARNING | `actor_id`, `code` |
| `document_content_read` | INFO | `actor_id`, `document_id` |
| `document_processing_requested` | INFO | `actor_id`, `document_id` |
| `document_access_denied` | WARNING | `actor_id`, `document_id`, `required` (`none` when the caller has no access at all) |
| `document_access_granted` | WARNING | `actor_id`, `document_id`, `access_level`, `grantee_user_id` or `grantee_role` |
| `document_access_revoked` | WARNING | `actor_id`, `document_id`, `grantee_user_id` or `grantee_role` |
| `document_owner_changed` | WARNING | `actor_id`, `document_id`, `previous_owner_id`, `new_owner_id` |

`actor_id` is the user who performed or attempted the action; `user_id` is
the account the event is about (for authentication events, both are the
same person).

## Known limitations

These are accepted for now and should be revisited before production use.

1. **Security events are log lines, not an audit trail.** They are not
   stored in the database, cannot be queried through the API, and are only
   as durable and tamper-resistant as the log pipeline they are shipped to.
   A persistent `audit_events` table was deferred (decision D5);
   `audit:read` is reserved for it.
2. **Rate limiting is in memory and per process.** Each Uvicorn worker or
   replica keeps its own counters, and they reset on restart. Behind a
   reverse proxy, every request appears to come from the proxy unless
   Uvicorn runs with `--proxy-headers` and `--forwarded-allow-ips` set to
   the proxy's address. Production should also rate-limit at the proxy.
3. **Account lockout can be used for denial of service**: anyone who knows
   an e-mail address can lock that account for the lockout period. The
   lockout is temporary and administrators can clear it.
4. **Logout does not end the current access token**, which stays valid for
   up to 15 minutes. `logout-all`, a password change or disabling the
   account end it immediately.
5. **One symmetric signing key.** Anyone holding `AEGIS_JWT_SECRET_KEY` can
   create valid tokens. Changing the key signs everyone out; there is no
   key ID or gradual key rotation.
6. **Administrators acting together can read documents.** One
   administrator can grant another access to a document, or transfer its
   ownership to them. Each step is logged (`document_access_granted`,
   `document_owner_changed`), but nothing prevents it. Database
   administrators can, of course, bypass every application control.
7. **A stolen refresh token works until reuse is detected**: if an attacker
   uses it before the legitimate client does, the attacker holds the
   session until the client's next refresh, which then revokes the family.
8. **Expired refresh-token rows are not cleaned up automatically.**
   `app.services.sessions.delete_expired` exists but nothing calls it yet;
   it should run as a scheduled job.
9. **Not implemented**: e-mail verification, password reset ("forgot
   password"), multi-factor authentication, and administrator-initiated
   password resets. A user who forgets their password currently needs an
   operator with database access.
10. **Retrieval does not exist yet.** The rules are tested on document
    metadata, uploaded files and their chunks; retrieval must call the
    functions described above, and its own tests must cover cross-user
    leakage.
