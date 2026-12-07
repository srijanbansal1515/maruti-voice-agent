# ---- Stage 1: install packages and download models. This stage is thrown away. ----
FROM python:3.11-slim AS build
WORKDIR /srv/app
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH

# Packages first. Docker reuses this slow step unless requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY data data
# Download the models and precompute embeddings. Compiling makes startup faster.
RUN python -m app.prepare && python -m compileall -q app

# ---- Stage 2: the final image. Only what's needed to run. ----
FROM python:3.11-slim
# An ordinary user, not root: a break-in could do less damage.
RUN useradd --create-home app
WORKDIR /srv/app
COPY --from=build /venv /venv
COPY --from=build --chown=app /srv/app .
COPY --chown=app web web
RUN chown app /srv/app
USER app

# PIPER_THREADS=1: for the backup voice, as small servers have one CPU or less.
# HF_HUB_OFFLINE: the models are already here, so don't go looking.
ENV PATH=/venv/bin:$PATH APP_ENV=production PIPER_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

# Render says which port to use in $PORT. One worker: call limits are counted in its memory.
# ws-max-size blocks absurdly large messages.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --ws-max-size 65536"]
