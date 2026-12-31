FROM bmebench-base-neuro-signal:arm64
WORKDIR /workspace
ENV PYTHONDONTWRITEBYTECODE=1
COPY build.py ./
COPY arraycore/*.pyx arraycore/__init__.py arraycore/
RUN python3 build.py build_ext --inplace && rm -rf build arraycore/*.c
COPY arraycore/*.py arraycore/
COPY CONTRACT.md smoke.py ./
RUN cp -r arraycore /opt/arraycore
