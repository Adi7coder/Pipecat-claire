# Open items (confirm before production)

| # | Item | Owner | Blocks | Default until answered |
| --- | --- | --- | --- | --- |
| 1 | Exact URL of the vendor's "call-events" request (Postman) vs. today's `/api/ai-agent/save-call-event` | TPV360 team | Phase 2 live calls | `TPV360_CALL_EVENTS_PATH=/api/ai-agent/save-call-event` |
| 2 | Real validate-lead captured (client 161) and the core updated to it. Still unseen: `question_conditions` (no conditional question in that script). Capture one script that has conditions | You + TPV360 team | Conditional scripts | assumed shape `[{leadId, questionId, answer}]` |
| 3 | Disposition policy. Decline = `Declined by customer` (281), never `Lead declined by Agent` (263). Customer hang-up: is `Call Disconnected by Agent` (262) the one to use? | TPV360 / ops | Hang-ups being finalised | decline approved; hang-up not finalised (flagged) |
| 4 | Which answer literal to save after a successful correction (we save `positive_ans`) | TPV360 team | none | `positive_ans` |
| 5 | `metaKey` for edit-tag when meta_key is "value" (we send the label slug: `email`, `account_number`, as the current backend does for email) | TPV360 team | Account number edits | label slug (account updates off by default: `TPV360_EDITABLE_IDENTITIES=email`) |
| 6 | Unclear answers after 3 tries: negative (current), or end without writing? | Compliance | none | negative + flag |
| 7 | Caller says they refuse to continue: decline disposition, or incomplete? | Compliance | none | incomplete + flag |
| 8 | Lead Reference format (letters, digits, dashes, case) for normalisation | TPV360 team | none | uppercase letters, digits, dashes |
| 9 | Where callers are (country), to choose the AWS region | You | Production | `us-east-1` |
| 10 | `COMMIT_MODE=progressive` (save answers during the call, faster finish) acceptable? | TPV360 team | none | `finalize` |
| 11 | Rotate the Twilio auth token and Deepgram / Ultravox keys that were in the handover PDF | You | Production | rotate before go-live |
| 12 | Saved question text: we save the rendered spoken text with the agent hint removed. Does TPV360 want the hint kept? | TPV360 team | none | hint removed |
| 13 | Address field 2027 ("Service and Billing address") exposes only `service_*` metas for editing. When the service address changes, should billing change too? | TPV360 team | Address edits | **Decided 15 Dec (Nauman): Claire does not update addresses**; a wrong address after 3 tries declines (`TPV360_EDITABLE_IDENTITIES=email`). Question stays open only if address updates are switched on later |
| 14 | Nicknames (Chris / Christopher, Kate / Katherine): we ask to spell. Accept known nicknames? | Compliance | none | spell |
| 15 | Is Agent ID case-sensitive? Test the capture with `--agent A1309` | You | none | sent as given, uppercase in read-back |
| 16 | Transcripts: should we keep call transcripts, where, and for how long? Default: off | Compliance | none | off |
| 17 | Can validate-client return the client's agent list, so Claire can match spoken Agent IDs against known IDs? No fixed ID formats. | TPV360 | none | confidence-guided swaps; no fixed format |
| 18 | A date of birth said as eight digits is read as MM DD YYYY (US). Any callers outside the US? | You | none | MM DD YYYY |
| 19 | Account number still wrong after 3 tries: decline (current default) or offer an update like email? Turn on with `TPV360_EDITABLE_IDENTITIES=email,account_number` | You | none | decline |
| 20 | Names: this build accepts only the record's own name and asks to spell one that merely sounds alike (`TPV360_NAME_MATCH_POLICY=strict`, asked for on 21 Dec). Until then similar sounding names passed. Confirm with Nauman / compliance; `relaxed` brings the old rule back | Compliance | none | strict |
| 21 | Address updates are built and tested, and off. Turn on in a TPV360 test environment with `TPV360_EDITABLE_IDENTITIES=email,address` after item 13 is answered | TPV360 team | Address edits | off |
| 22 | After one edit-tag of several was accepted and the next was not: how should the lead be reconciled? Claire flags what was accepted and writes nothing more | TPV360 team | none | flag, end incomplete |
| 23 | A voice in the background can answer yes. The phone audio does not identify the speaker. Is the extra question of `BACKGROUND_SPEECH_GUARD` wanted, and from which confidence? | Compliance | none | off |
| 24 | Rule 1/0 when edit-tag fails or is uncertain: the handover says "refusal or failure declines"; the code (since before 21 Dec) ends the call incomplete and writes nothing, because the change may have gone through. Which one? | TPV360 team | none | incomplete, nothing written |
