FROM bmebench-base-physics-robotics:arm64
ENV GOMAXPROCS=2 GOPROXY=off GOTOOLCHAIN=local CGO_ENABLED=0
RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Timeout=15 update && apt-get install -y --no-install-recommends golang-go && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY . .
RUN go build -o /tmp/check . && rm /tmp/check && cp -r /workspace /opt/stock
