FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    DISPLAY=:99 \
    SCREEN_RESOLUTION=1920x1080x24 \
    HOME=/home/agent

# Install Xvfb, VNC/noVNC stack, lightweight WM, dev tools, and Chromium (non-snap via xtradeb PPA)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    dbus-x11 \
    fluxbox \
    fonts-liberation \
    fonts-noto-color-emoji \
    git \
    gnupg \
    novnc \
    python3 \
    python3-pip \
    python3-venv \
    software-properties-common \
    websockify \
    x11vnc \
    xvfb \
    && add-apt-repository -y ppa:xtradeb/apps \
    && apt-get update \
    && apt-get install -y --no-install-recommends chromium \
    && rm -rf /var/lib/apt/lists/*

# Install Node.js 22.x and pre-install Playwright MCP globally
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g @playwright/mcp \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/*

# Create non-root agent user with UID 1000 (replacing default ubuntu user if present)
RUN (id -u ubuntu >/dev/null 2>&1 && userdel -r ubuntu || true) \
    && groupadd -g 1000 agent \
    && useradd -m -u 1000 -g 1000 -s /bin/bash agent \
    && mkdir -p /home/agent/workspace /home/agent/.config/chromium /etc/tether-sandbox \
    && chown -R agent:agent /home/agent

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY mcp-config.json /etc/tether-sandbox/mcp-config.json
RUN chmod +x /usr/local/bin/entrypoint.sh

VOLUME ["/home/agent"]

EXPOSE 6080 9222

USER agent
WORKDIR /home/agent/workspace

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
