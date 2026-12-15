# MPI cluster node image.
# One image is reused by every container in the compose cluster (node1..node3).
# It contains: Python, OpenMPI, SSH (so mpiexec can launch across containers),
# and our project with its Python dependencies.

FROM python:3.11-slim

# --- system packages: OpenMPI + SSH ---------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        openmpi-bin \
        libopenmpi-dev \
        openssh-server \
        openssh-client \
        iproute2 \
    && rm -rf /var/lib/apt/lists/*

# --- a non-root user (OpenMPI refuses to run as root by default) -----------
RUN useradd -ms /bin/bash mpiuser && mkdir -p /var/run/sshd

# --- passwordless SSH shared by all nodes (OK for a local lab cluster) -----
# Every container is built from this image, so they all share the same key
# and therefore trust each other out of the box.
RUN mkdir -p /home/mpiuser/.ssh \
    && ssh-keygen -t rsa -b 2048 -f /home/mpiuser/.ssh/id_rsa -N "" \
    && cp /home/mpiuser/.ssh/id_rsa.pub /home/mpiuser/.ssh/authorized_keys \
    && printf "Host *\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n" \
        > /home/mpiuser/.ssh/config \
    && chmod 700 /home/mpiuser/.ssh \
    && chmod 600 /home/mpiuser/.ssh/* \
    && chown -R mpiuser:mpiuser /home/mpiuser/.ssh

# --- Python dependencies ---------------------------------------------------
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# --- project code ----------------------------------------------------------
COPY . /app
RUN chown -R mpiuser:mpiuser /app

# sshd listens so the other nodes can be reached by mpiexec
EXPOSE 22
CMD ["/usr/sbin/sshd", "-D"]
