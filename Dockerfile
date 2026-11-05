# Not built in the authoring environment: build and test it before relying on it.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 tini \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY vertical_live ./vertical_live

RUN useradd --create-home --uid 10001 app && mkdir /data && chown app /data
USER app
ENV VL_HOST=0.0.0.0 VL_PORT=8080 VL_DATA_DIR=/data VL_LOG_FORMAT=json PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4).status==200 else 1)"
# tini reaps ffmpeg children; the app refuses to start without VL_API_KEYS on 0.0.0.0
ENTRYPOINT ["tini", "--"]
CMD ["python", "-m", "vertical_live", "serve"]
