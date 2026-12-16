# The agent's workspace: a small Debian userland the model can drive with shell
# commands. Add tools the model should have here (and rebuild), not at run time:
# the container's filesystem is read-only apart from /work and /tmp.
FROM debian:trixie-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates coreutils curl findutils git grep less procps python3 sed \
 && rm -rf /var/lib/apt/lists/*
COPY agent.py /opt/agent/agent.py
USER 1000:1000
WORKDIR /work
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python3", "/opt/agent/agent.py"]
