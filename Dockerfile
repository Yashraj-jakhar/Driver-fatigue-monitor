FROM python:3.12-slim

# system libraries needed by OpenCV / MediaPipe on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PORT=7860 DB_PATH=/tmp/driver.db
WORKDIR /home/user/app

COPY --chown=user requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY --chown=user backend ./backend
COPY --chown=user frontend ./frontend
COPY --chown=user ml ./ml
COPY --chown=user models ./models

EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT}"]
