FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY minivec ./minivec
RUN pip install --no-cache-dir .
ENV MINIVEC_DATA=/data
VOLUME /data
EXPOSE 8030
CMD ["uvicorn", "minivec.server:create_app", "--factory", "--host", "0.0.0.0", "--port", "8030"]
