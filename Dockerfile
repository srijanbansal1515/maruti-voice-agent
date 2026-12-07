FROM python:3.11-slim

# An ordinary user, not root: a break-in could do less damage.
RUN useradd --create-home app && mkdir /srv/app && chown app /srv/app
WORKDIR /srv/app

# Packages first. Docker reuses this slow step unless requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER app
COPY --chown=app app app
COPY --chown=app data data
# Download the models and precompute embeddings now, so startup is quick.
RUN python -m app.prepare
COPY --chown=app web web

# No Ollama in the cloud. One speech thread, as small servers have one CPU or less.
# HF_HUB_OFFLINE: the models are already here, so don't go looking.
ENV LLM_CHAIN=groq,gemini PIPER_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

# Render says which port to use in $PORT. ws-max-size blocks absurdly large messages.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --ws-max-size 65536"]
