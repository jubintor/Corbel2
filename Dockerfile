FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt requirements-prod.txt ./
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY . .
EXPOSE 8000
CMD ["python", "-m", "api"]
