FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
COPY LICENSE CONTRACT.md graph.py reranker.py smoke.py /workspace/
COPY graph.py reranker.py /opt/clinical/
ENV PYTHONDONTWRITEBYTECODE=1
