FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN pip install --upgrade pip && pip install \
    "streamlit>=1.39.0" \
    "httpx>=0.27.2" \
    "pandas>=2.2.3" \
    "plotly>=5.24.0"

COPY src/dashboard /app/src/dashboard

EXPOSE 8501

CMD ["streamlit", "run", "src/dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
