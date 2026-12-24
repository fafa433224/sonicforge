FROM python:3.12-slim

# ffmpeg is optional but enables MP3/FLAC/OGG export.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY sonicforge ./sonicforge
RUN pip install --no-cache-dir .

EXPOSE 8080
ENTRYPOINT ["sonicforge", "serve", "--host", "0.0.0.0", "--port", "8080"]
