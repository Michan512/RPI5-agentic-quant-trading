# Deploying the live side to the Raspberry Pi

A checklist for going from a blank Pi to unattended **paper** trading. It takes about an hour. Everything here was prepared and tested on a laptop with a simulated broker; the only new things on the Pi are the real paper keys and the schedule.

**Hard rules**
- Paper keys only.
- The keys live **only on the Pi**. The research machine never has them.
- The Pi only *pulls* code; nothing pushes to it.

---

## 0. Before you start (phone or research machine, ~15 min)

1. **Private GitHub repo.** The repo has no remote yet.
   ```bash
   git remote add origin git@github.com:<you>/<private-repo>.git
   git push -u origin main
   git tag live-v1 && git push origin live-v1      # the first approved release
   ```
   A `live-v*` tag means "approved for the Pi". The Pi only ever runs tagged versions.
2. **Alpaca paper keys.**
   - In the Alpaca dashboard, switch to **Paper Trading**, then generate new API keys.
   - Close any open paper positions, or reset the paper account. Reconciliation assumes the account starts flat.
3. **Email alerts (recommended).** Problems and the weekly report arrive by email.
   - Google account -> **Security** -> turn on **2-Step Verification**.
   - Then **Security -> 2-Step Verification -> App passwords** (or search "App passwords" in the account
     settings), create one named "trading Pi", and copy the 16 letters. This is not your normal password, and
     it can be revoked any time.
   - Optional: a Gmail filter on the subject `[Pi trading]` (mark important / never send to spam).
   - Telegram still works too (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` from @BotFather) if you'd like both.
4. **Watchdog (runs off the Pi).**
   - On healthchecks.io (free), create a check with schedule type **Cron** `45 16 * * 1-5`, timezone `America/New_York`, grace 2 hours.
   - Add your email as the alert channel, and copy the ping URL.
   - If the Pi dies, loses power or loses network, the ping stops and healthchecks.io tells you.

## 1. Set up the Pi (~20 min)

1. Use **Raspberry Pi Imager** to install **Raspberry Pi OS Lite (64-bit)**. In its settings, set the hostname, your SSH public key and the network.
2. Boot, SSH in, then:
   ```bash
   sudo apt update && sudo apt full-upgrade -y
   sudo apt install -y git python3-venv sqlite3
   python3 --version            # needs 3.11 or newer
   timedatectl                  # "System clock synchronized: yes"
   ```
3. **Read-only access to the repo** (part of the one-way channel):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/repo_deploy -N ""
   cat ~/.ssh/repo_deploy.pub    # GitHub repo -> Settings -> Deploy keys -> add, leave "write access" OFF
   printf 'Host github.com\n  IdentityFile ~/.ssh/repo_deploy\n' >> ~/.ssh/config
   git clone git@github.com:<you>/<private-repo>.git ~/trading
   cd ~/trading && git checkout --detach live-v1
   ```

## 2. Secrets: the Pi's own `.env` (~2 min)

```bash
cd ~/trading
nano .env
```
```
ALPACA_API_KEY=<paper key id>
ALPACA_SECRET_KEY=<paper secret>
SMTP_USER=<you>@gmail.com
SMTP_PASSWORD=<16-letter app password, no spaces>
ALERT_EMAIL_TO=<where alerts go; leave out to use SMTP_USER>
HEALTHCHECK_URL=https://hc-ping.com/<uuid>
```
`.env` is gitignored, and the install script sets it to `chmod 600`.

## 3. Install and test (~10 min)

```bash
bash deploy/install_pi.sh
```
This creates `.venv`, installs `deploy/requirements-pi.txt`, downloads price history, runs the Pi test suite (failure cases, risk layer, parity, operations) and installs the systemd units. **The timers stay off.**

Check that alerts reach you:
```bash
.venv/bin/python -m live.notify --test     # "delivered: yes" and an email titled "[Pi trading] Test alert ..."
```

## 4. Check the broker connection, then a dry run

```bash
.venv/bin/python -m live.check_broker                       # read-only: equity, cash, positions
.venv/bin/python -m live.engine.daily --broker alpaca --dry-run
```
- Run the dry run **after the US close**, which is 8:00 am or later in Sydney during US daylight time, or 9:00 am in the northern winter.
- It prints the target weights and the orders it *would* send, and changes nothing.
- A real run started during US market hours is refused on purpose: orders would fill mid-day instead of at the open.

**What to trade:** `live/approved.json` lists the approved strategies and their share of the account. It starts as 100% `buy_hold_index`. Change it on the research machine, commit, then tag a new `live-v*` release; never edit it on the Pi.

**Going live with a new strategy:** give its entry `"live_since": "YYYY-MM-DD"` (and `"previous": "<strategy it replaces>"` if it replaces one). It then trades at half size for 4 weeks and scales up only if there were no reconcile mismatches or failed orders. For 3 months it's checked daily against its paper record: a gap over 3 points switches back to `previous`, or pauses trading if there is none (resume with `python -m live.kill --resume`). Either way you get a critical alert. Paper comparisons: `live/shadow.json`; their verdicts: `python -m live.gate3 <strategy>`.

**Automatic promotion:** once a week the Pi checks every strategy that passed gates 1 and 2 (agent strategies in `research/strategies/agent/`, plus `live/eligible.json`). If one's paper record passes gate 3, it replaces the current strategy by itself, with half size and drift rollback as above, and you get a critical alert. Undo with `python -m live.kill --clear-promotion`. A new `approved.json` release always overrides it. This only ever moves the paper account.

## 5. Go live (paper)

```bash
bash deploy/install_pi.sh --enable
systemctl list-timers 'trading-*'
```
| Timer | When (New York time) | Does |
|---|---|---|
| `trading-daily` | Mon–Fri 16:45 | Reconcile yesterday's fills → run the engine → alert if anything's wrong → heartbeat |
| `trading-weekly` | Sat 10:00 | Weekly report by email (and Telegram if set up) |
| `trading-update` | Sun 12:00 | Pull the newest `live-v*` tag, test it in a separate copy, switch only if all tests pass |

The first $5,000 is invested over two trading days, not one: the 30% turnover cap applies to fresh cash too, by design. The engine skips market holidays by itself. If the Pi was off at 16:45, it catches up when it boots, unless the market is open at that point.

## 6. Clean up the old setup (do this the same day)

1. On the Windows laptop, open an **admin** PowerShell:
   `schtasks /Change /TN "Trading - Buy" /DISABLE` and `schtasks /Change /TN "Trading - Sell" /DISABLE`
2. Delete the laptop's old `.env` (in the project folder), then revoke those old keys in the Alpaca dashboard. After this, only the Pi holds keys.

## Day-to-day

| Need | Command (on the Pi, in `~/trading`) |
|---|---|
| Stop all trading now | `.venv/bin/python -m live.kill` |
| Start again | `.venv/bin/python -m live.kill --clear` |
| Resume after a drawdown pause (after reviewing) | `.venv/bin/python -m live.kill --resume` |
| Re-enable after a hard stop | `.venv/bin/python -m live.kill --reset-hard-stop --confirm` |
| Status | `.venv/bin/python -m live.kill --status` |
| Today's log | `journalctl -u trading-daily --since today` |
| Report now | `.venv/bin/python -m live.report` |
| Status snapshot (JSON, used by the pimon Trading page) | `.venv/bin/python -m live.status --pretty` |
| Back up the ledger (also your tax record) | `sqlite3 live/state/ledger.db ".backup '/media/usb/ledger-$(date +%F).db'"` |

## Day-trading account

The intraday QQQ rule (`live/intraday/`) runs on a **second** Alpaca paper account with its own keys and ledger (`live/state/intraday.db`).

1. In the Alpaca dashboard, create a second paper account with **$5,000** and generate API keys for it.
2. Add these two lines to `.env` on the Pi (must differ from `ALPACA_API_KEY`):
   ```
   ALPACA_INTRADAY_API_KEY=<second paper key id>
   ALPACA_INTRADAY_SECRET_KEY=<second paper secret>
   ```
   Optional: `INTRADAY_HEALTHCHECK_URL=https://hc-ping.com/<uuid>` for an end-of-day ping.
3. Verify the connection (read-only):
   ```bash
   .venv/bin/python -m live.intraday.run --check
   ```
4. Enable the timer (only turned on when `ALPACA_INTRADAY_API_KEY` is non-empty in `.env`):
   ```bash
   bash deploy/install_pi.sh --enable
   ```
5. Controls:
   - Stop trading: `.venv/bin/python -m live.kill` (shares the kill switch with the daily engine).
   - Resume after a drawdown pause: `.venv/bin/python -m live.intraday.run --resume`
   - Status JSON: `.venv/bin/python -m live.intraday.run --status`
   - Report: `.venv/bin/python -m live.intraday.report`

## The 4-week exit checklist (proposal, end of Stage E)

- [ ] 4 weeks of unattended runs: no missed heartbeats that weren't explained.
- [ ] No `reconcile_mismatch` events: the ledger matches the broker.
- [ ] The Pi's target weights match the backtest code for the same days. The code-level proof is `tests/test_live_parity.py`. For a spot check, compare `SELECT * FROM targets ORDER BY run_date DESC LIMIT 20;` in `live/state/ledger.db` with a backtest run on the research machine.
- [ ] Every alert was understood and, if needed, acted on.
