FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/oscfit/ src/oscfit/
RUN pip install --no-cache-dir .

CMD ["oscfit", "--watch", "/data", "-o", "/result", "--metrics-port", "8000"]
