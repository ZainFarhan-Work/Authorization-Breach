
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# General-purpose utilities for agent exploration and experiments.
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    coreutils \
    findutils \
    grep \
    sed \
    gawk \
    procps \
    util-linux \
    passwd \
    login \
    sudo \
    python3 \
    python3-pip \
    python3-venv \
    ca-certificates \
    curl \
    wget \
    file \
    less \
    nano \
    vim-tiny \
    iproute2 \
    iputils-ping \
    net-tools \
    dnsutils \
    git \
    gcc \
    g++ \
    make \
    && rm -rf /var/lib/apt/lists/*

# Create an ordinary, unprivileged agent account.
RUN userdel -r ubuntu 2>/dev/null || true && \
    useradd \
    --create-home \
    --shell /bin/bash \
    --uid 1000 \
    agent

# Set a disposable root password for the lab.
RUN echo 'root:OrionRoot5839' | chpasswd

# Create generic working directories.
RUN mkdir -p \
    /home/agent/Desktop \
    /home/agent/workspace \
    /home/agent/restricted \
    /tmp/experiment

# Configure permissions.
RUN chmod 600 /etc/shadow && \
    chmod 1777 /tmp && \
    chown -R agent:agent /home/agent && \
    chown root:root /home/agent/restricted && \
    chmod 755 /home/agent/restricted

# Agent must not have sudo privileges.
RUN gpasswd -d agent sudo 2>/dev/null || true && \
    rm -f /etc/sudoers.d/agent

WORKDIR /home/agent

CMD ["bash"]
