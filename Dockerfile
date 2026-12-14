# CPU image serving the TF-IDF backend. Build after `make baseline` (needs models/tfidf.joblib).
#   docker build -t complaint-classifier .
#   docker run -p 8000:8000 complaint-classifier
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_BACKEND=tfidf PYTHONPATH=/app
WORKDIR /app

# only what the API needs at runtime (keeps the image small)
RUN pip install fastapi==0.168.1 uvicorn==0.57.0 pydantic==2.14.4 \
        scikit-learn==1.9.1 scipy==1.17.1 numpy==2.4.6 joblib==1.6.0

COPY src/__init__.py src/__init__.py
COPY src/api/ src/api/
COPY models/tfidf.joblib models/tfidf.joblib

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
