FROM bmebench-base-physics-robotics:arm64
WORKDIR /workspace
COPY . .
RUN mkdir /opt/engine && cp *.hpp run.cpp /opt/engine/ && g++ -std=c++17 -O2 -I/usr/include/eigen3 -c model.cpp reward.cpp sensor.cpp history.cpp && mv *.o /opt/engine/
