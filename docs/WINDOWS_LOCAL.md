# Run Claire on Windows, next to the Ultravox Claire

All commands are for Windows PowerShell. This stack uses its own ports, its own Redis and its own
Docker project name (`claire-pipecat`), so the other Claire keeps running.

| | Ultravox Claire | This project |
| --- | --- | --- |
| App on your computer | 8000 | 8010 |
| Redis on your computer | 6379 (WSL) | 6380 (container, own volume) |
| ngrok inspector | 4040 | 4041 |
| Public address | its own ngrok domain | **a different** ngrok domain |

## 1. Check the tools

```powershell
Set-Location "C:\Users\adity\OneDrive - CONTACTPOINT360\CP360\Caller-NO frontend\Pipecat\Claire-pipelcat-pipeline-main\Claire-pipelcat-pipeline-main"
uv --version
docker --version
docker compose version
docker info --format "{{.ServerVersion}}"
```

The last command fails when Docker Desktop is not running. Start it and wait for "Engine running":

```powershell
Start-Process "$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe"
```

uv installs Python 3.12 itself (`pyproject.toml` needs 3.12 or 3.13); the system Python does not
matter. Redis and ngrok run as containers: nothing to install.

## 2. Create `.env`

```powershell
if (-not (Test-Path .env) -or (Get-Item .env).Length -eq 0) { Copy-Item .env.example .env -Force }
notepad .env
```

| Setting | Where it comes from |
| --- | --- |
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` | Twilio Console, the account that owns the test number |
| `TPV360_BASE_URL`, `TPV360_API_KEY`, `TPV360_SECRET` | CP360 / TPV360 **test** environment (`https://newdev.tpv360.com`) |
| `DEEPGRAM_API_KEY`, `GOOGLE_API_KEY`, `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID` | your provider accounts; use the voice ID already used in the demo |
| `NGROK_AUTHTOKEN`, `NGROK_DOMAIN` | ngrok dashboard |
| `PUBLIC_HOST` | the same value as `NGROK_DOMAIN` |

`PUBLIC_HOST` and `NGROK_DOMAIN` are host names only: `something.ngrok-free.dev`, no `https://`
and no path. Then set these for Windows:

```text
CLAIRE_HOST_PORT=8010
REDIS_HOST_PORT=6380
NGROK_INSPECTOR_PORT=4041
REDIS_URL=redis://localhost:6380/0
LOG_FORMAT=pretty
COMMIT_MODE=dry_run
```

`REDIS_URL` matters: the example value points at port 6379, which is the other Claire's Redis. It
is used by scripts you run on your computer; the container always uses its own Redis.

**Dry run or real.** With `COMMIT_MODE=dry_run` the whole call runs, but edit-tag, save-answers and
verification are not sent. The three validations and the created / disconnected call events still
reach TPV360. With `COMMIT_MODE=finalize` the result is written, and the test lead is used up. A
decline is written only when these are set too (unquoted JSON):

```text
TPV360_DISPOSITION_POLICY_APPROVED=true
TPV360_DISPOSITION_POLICY={"decline": "Declined by customer"}
```

## 3. Install and test

The virtual environment goes outside OneDrive, which would try to sync it:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\claire-pipecat-venv"
uv sync
uv run python -c "import claire.server.main; print('imports ok')"
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Set `UV_PROJECT_ENVIRONMENT` again in every new PowerShell window that uses `uv`.

## 4. Start

```powershell
docker compose -p claire-pipecat --profile dev up -d --build
docker compose -p claire-pipecat --profile dev ps
Invoke-RestMethod http://localhost:8010/health
```

Success: three services up, `claire` healthy, and `status: ok`, `active_calls: 0`.

`claire` stops at once when a required setting is missing, and names it (never its value):
`docker compose -p claire-pipecat logs --tail 30 claire`.

## 5. The public address

One ngrok domain can be online in one place only. The Ultravox Claire's tunnel is running, so give
this project another domain (a second reserved domain, or a separate ngrok account). To see which
domain the other one uses: `(Invoke-RestMethod http://localhost:4040/api/tunnels).tunnels.public_url`.

```powershell
docker compose -p claire-pipecat logs --tail 20 ngrok
Invoke-RestMethod https://YOUR-DOMAIN.ngrok-free.dev/health -Headers @{"ngrok-skip-browser-warning"="1"}
```

The inspector is at <http://localhost:4041>. It shows request bodies, which hold phone numbers.

## 6. Twilio

Console > Phone Numbers > Manage > Active numbers > your **test** number > Voice configuration.
**Write down the current values first**: they are what brings the other Claire back.

| Field | Value |
| --- | --- |
| A call comes in | Webhook, `https://YOUR-DOMAIN.ngrok-free.dev/twilio/voice`, HTTP POST |
| Call status changes | `https://YOUR-DOMAIN.ngrok-free.dev/twilio/status`, HTTP POST |

Do not enter `wss://.../twilio/media` anywhere. Claire answers the voice webhook with TwiML that
contains it, with a one-time token, and Twilio connects by itself.

## 7. A fresh lead

A lead that was finalized, or hung up on, may no longer be valid. Get a new test lead from the
TPV360 test environment and check it with the stack running (this creates no call):

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$env:LOCALAPPDATA\claire-pipecat-venv"
uv run python scripts/capture_lead.py --client CLIENT_ID --agent AGENT_ID --lead LEAD_REFERENCE
```

`validate-lead: valid` is what you want. It also saves a copy with personal data removed under
`tests/fixtures/captured/`.

## 8. Logs

```powershell
$p = "claire-pipecat"
# Follow a call
docker compose -p $p logs -f --tail 0 claire
# What happened on the last call: steps, TPV360 results, errors
docker compose -p $p logs --since 15m claire | Select-String "claire\.(runtime|tpv|observability)|ERROR|Traceback"
# TPV360 only
docker compose -p $p logs --since 15m claire | Select-String "tpv (validate|edit|save|verification|call-events)"
# How the call ended
docker compose -p $p logs --since 15m claire | Select-String "customer settle"
# Speed, per answer
docker compose -p $p logs --since 15m claire | Select-String "to_first_audio_ms"
# Errors only
docker compose -p $p logs --since 15m claire | Select-String "ERROR|Traceback|uncertain|watchdog"
```

`stt_to_decision_ms` is recognition, `llm_ms` the model (0 when code handled the answer), `tpv_ms`
TPV360, `decision_to_audio_ms` from the decision to Claire's voice, `to_first_audio_ms` the whole
wait. Transcripts, IDs and customer details are not logged. `DEBUG_LOG_REP_IDS=true` with
`LOG_LEVEL=DEBUG` shows the rep's IDs: test data only, and turn it off again.

## 9. Restart, rebuild, stop

```powershell
docker compose -p claire-pipecat --profile dev up -d --build claire      # after a code change
docker compose -p claire-pipecat --profile dev up -d --force-recreate    # after a .env change
docker compose -p claire-pipecat --profile dev stop                      # stop, keep everything
docker compose -p claire-pipecat --profile dev up -d                     # start again
docker compose -p claire-pipecat --profile dev down                      # remove containers, keep data
```

The code is copied into the image, so a change needs `--build`; `restart` alone runs the old code.
Never add `-v` to `down`: it deletes the call records and the Redis data. Always pass
`-p claire-pipecat`, so no other project is touched.

## 10. When something is wrong

| What you see | Look at |
| --- | --- |
| `port is already allocated` | `Get-NetTCPConnection -LocalPort 8010 -State Listen`; choose other ports in `.env` |
| `failed to connect to the docker API` | Docker Desktop is not running (step 1) |
| `missing required settings: ...` | fill in the named settings, then recreate |
| Twilio plays "an application error has occurred" | Twilio Console > Monitor > Errors; then the public health check in step 5 |
| Webhook answers 403, log says `twilio signature rejected` | `PUBLIC_HOST` is not exactly the domain Twilio calls, or the auth token is not this account's. Do not turn the check off |
| 403 with `twilio account mismatch` | `TWILIO_ACCOUNT_SID` is of another account |
| ngrok log `ERR_NGROK_334` or "already online" | that domain is in use by the other Claire: use another one |
| "We're unable to take this call right now" | `created` was not acknowledged: TPV360 URL, key, secret, `TPV360_CALL_EVENTS_PATH` |
| The call connects and Claire is silent | log lines with `pipecat` and `ERROR`: Cartesia key or voice ID |
| Claire speaks and never reacts | Deepgram key; `nova open failed` is the second recognizer only |
| Clear answers work, free answers are asked again after some seconds | Gemini: `GOOGLE_API_KEY`, `GOOGLE_MODEL`; the log says `no model reply` |
| `redis unavailable` | `docker compose -p claire-pipecat ps`: redis must be healthy |
| "I'm having trouble reaching the verification system" | TPV360 did not answer clearly. It is never sent again; check TPV360 before you retry |
| Lead Reference "not found" | check the lead (step 7). If digits were cut, raise `LEAD_SHORT_READY_SECONDS`; reps can end with "that's it" |
| "I'm unable to load this enrollment" | the script or the record address cannot be used: flag `script_preflight_failed` |
| The customer stage does not start | the customer must speak ("Hello") within `CUSTOMER_HANDOVER_WAIT_SECONDS` |
| Declined although the name was right | names must match the record exactly: spelling is asked. `TPV360_NAME_MATCH_POLICY=relaxed` accepts similar sounding names |
| `disposition_unresolved` | no approved disposition for that ending: nothing was written, on purpose |
| Old behaviour after a change | the image was not rebuilt: `up -d --build claire` |

## 11. Back to the Ultravox Claire

In the Twilio Console put back the two values you wrote down in step 6. For that project they are
`<its public address>/api/v1/inbound/tpv` and `<its public address>/api/v1/inbound/rep/status`, both
POST. Then stop this stack: `docker compose -p claire-pipecat --profile dev stop`. Nothing in the
other project was changed.
