FROM python:3.12-slim
RUN groupadd --system runner && useradd --system --gid runner --home-dir /workspace runner \
    && mkdir -p /app /workspace && chown -R runner:runner /app /workspace
WORKDIR /app
COPY runner/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm -f /tmp/requirements.txt
COPY runner/server.py /app/server.py
COPY app/sdk /app/app/sdk
USER runner
EXPOSE 8900
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8900", "--workers", "1"]
