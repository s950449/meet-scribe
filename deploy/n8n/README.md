# meetscribe → n8n → Slack

Use this when you cannot get a Slack bot token. With a token, `[publish] kind = "slack"`
posts directly without n8n (see `docs/local-setup.md`).

`meetscribe run` (or `meetscribe publish NOTE.md`) POSTs the finished note to
an n8n webhook. The flow posts the summary, decisions, and action items as a
Slack message and attaches the full Markdown note to it.

```
laptop: meetscribe ──POST JSON + X-Meetscribe-Token──▶ n8n webhook
                                                        ├─ Format for Slack (Code)
                                                        └─ Upload note to Slack (summary as the comment)
```

Files:

- `meetscribe-slack.workflow.json`: import into n8n.
- `format-slack.js`: the Code node's source, for review. Same code as in the workflow.

## Where the data goes

The summary and the full transcript leave the laptop. They pass through n8n
and end up in Slack. On n8n.cloud they are also stored in n8n's cloud. The
workflow turns off saving executions, both successful and failed
(`saveDataSuccessExecution` and `saveDataErrorExecution` are `none`), because a
saved execution contains the complete transcript. Confirm that your team's policy
allows meeting transcripts on n8n.cloud.

An import does not change a workflow you imported earlier. In that one, open
*Workflow settings*, set *Save failed production executions* to *Do not save*,
replace the Code node's source with the current `format-slack.js`, and delete the
failed runs under *Executions*.

### Debugging a failed run

A failed run leaves nothing under *Executions*, and meetscribe reports only the
HTTP status. To see the error:

1. In *Workflow settings*, set *Save failed production executions* to *Save*.
2. Publish a note without confidential content.
3. Read the error under *Executions*, delete that execution, and set the option
   back to *Do not save*.

## Set up on the team n8n.cloud

1. **Import**: in n8n, open *Workflows → Import from file* and pick
   `meetscribe-slack.workflow.json`.
2. **Webhook auth**: on the *meetscribe webhook* node, create a *Header Auth*
   credential:
   - Name: `X-Meetscribe-Token`
   - Value: a random secret, e.g. `openssl rand -hex 32`

   Without it the public webhook URL accepts posts from anyone.
3. **Slack**: on *Upload note to Slack*, pick the team's existing Slack
   credential. The bot needs `files:write` and `chat:write`, and it must be a
   member of the channel (`/invite @<bot>`). Replace `SET_CHANNEL_ID` with the
   channel ID: *channel details → bottom of the About tab*.

   The Slack node's fields differ between n8n versions. After the import, open
   the node and check that it is set to *File → Upload*, the binary field is
   `note`, and the channel, file name, title, and initial comment are filled in.
4. **Activate** the workflow and copy the webhook node's **Production URL**.
5. **On the laptop**:

   ```bash
   # ~/.config/meetscribe/config.toml
   [publish]
   url = "https://<team>.app.n8n.cloud/webhook/meetscribe"
   auto = true
   ```

   Keep the token out of the config file and out of the repo. Run this in bash, zsh
   or fish, paste the secret, and press Enter. The input is hidden and stays out of
   the shell history. An existing file is not overwritten; delete it first to change
   the token:

   ```bash
   bash -c '
     set -eu -o noclobber
     umask 077
     mkdir -p ~/.config/meetscribe
     read -rsp "Token: " token; echo
     printf "%s\n" "${token:?}" > ~/.config/meetscribe/"$1"
   ' _ publish-token
   ```

   Do not export it from `~/.bashrc`: every program started from the shell would
   inherit it. Set it for the meetscribe command only, as in the next step.
   "Token 與金鑰" in `docs/local-setup.md` has a shell function that does this. If
   you followed an earlier version of this page, remove the `export` line and run
   `chmod 600` on the token file.

6. **Test** with an existing note:

   ```bash
   MEETSCRIBE_PUBLISH_TOKEN="$(cat ~/.config/meetscribe/publish-token)" \
     uv run --no-sync meetscribe publish ~/Meetings/meeting.md
   ```

## Self-hosted n8n instead

Import the same workflow into n8n on the home Linux host. Bind n8n to the
WireGuard address only, and set `url = "http://WIREGUARD_HOST:5678/webhook/meetscribe"`.
Slack is only called outbound, so the home host needs no public ingress.

## When the webhook is down

A note that cannot be delivered is saved in `~/.local/state/meetscribe/outbox/`
(mode 0600; override with `MEETSCRIBE_OUTBOX`). `run` only warns; it does not
fail. To resend:

```bash
uv run --no-sync meetscribe publish --flush
```

Add `-c PATH` before `publish` if the note was sent with another config file.
A flush sends only the notes queued for the current `url`. Notes for another
URL or for Slack, and notes queued by versions that did not record a
destination, are skipped and listed. After checking that a listed note may go to
the current webhook, send it with:

```bash
uv run --no-sync meetscribe publish --flush --send-here FILE.json
```

You need this after changing `url`, for example from a test URL to the production
URL. `FILE.json` is a name in the outbox or a path to a file there.
`publish --flush` exits with 1 while any note is still queued, including skipped
ones, or if another flush is running.

A redirect (3xx) from the webhook counts as a failed delivery, and the note is
queued. Set `url` to the final address, such as the `https://` one.

The webhook answers only after Slack accepts the upload. A Slack error therefore
also leaves the note queued instead of losing it.
