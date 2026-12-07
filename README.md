# Maruti Suzuki voice assistant (demo)

A voice assistant in a web page: book test drives and services, troubleshoot car problems and
answer questions. All data is sample data, and it is not affiliated with Maruti Suzuki. See
[DEMO_SCOPE.txt](DEMO_SCOPE.txt) for what it can do and how it works.

## Run
Needs Python 3.11 or newer.
```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env        # then add your GROQ_API_KEY and GEMINI_API_KEY
.venv/bin/uvicorn app.main:app
```
Open http://localhost:8000. The first start downloads about 140 MB of models.

## Test
```bash
.venv/bin/python -m pytest tests
```

## Evaluate
Ten typed conversations with the real AI. Takes about 20 minutes and most of a day's free Groq quota.
```bash
caffeinate -i .venv/bin/python tests/eval/run_eval.py
```

## Share from your own computer
Free and full speed. With the app running:
```bash
cloudflared tunnel --url http://127.0.0.1:8000
```
Open the `https://` link it prints.

## Deploy to Render
1. Create an empty **private** repository on GitHub, then:
   ```bash
   git remote add origin https://github.com/YOUR-NAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```
2. On [Render](https://dashboard.render.com), choose **New > Blueprint** and pick the repository.
3. Type in `GROQ_API_KEY` and `GEMINI_API_KEY` when asked.
4. When it's live, look for `Server ready, using ... of memory` in the log.

Limits of the free plan:
- **Slow speech:** it has a tenth of a CPU. A plan with 1 CPU and 2 GB is much better.
- **Sleeps after 15 idle minutes**, and takes a minute or more to wake. Open it before a demo.
- **Bookings are erased** whenever it restarts or sleeps.

## Limits that protect your API quota
Set these as environment variables to change them.

| Variable | Default | Meaning |
|---|---|---|
| `MAX_CALL_SECONDS` | 300 | Longest call |
| `MAX_CONCURRENT_CALLS` | 2 | Calls at the same time |
| `CALLS_PER_IP_PER_HOUR` | 5 | Calls from one address |
| `CALLS_PER_HOUR` | 20 | Calls from everyone together |

Calls from the computer running the app have no hourly limit.
