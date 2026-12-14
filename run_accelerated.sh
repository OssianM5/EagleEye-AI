#!/bin/bash
set -e

# Auto-detect active X11 display (:0 or :1)
if [ -z "$DISPLAY" ]; then
    if [ -S /tmp/.X11-unix/X0 ]; then
        export DISPLAY=:0
    elif [ -S /tmp/.X11-unix/X1 ]; then
        export DISPLAY=:1
    else
        export DISPLAY=:0
    fi
fi

# Grant root access to the desktop display as ubuntu, then elevate to root
if [ "$EUID" -ne 0 ]; then
    xhost +SI:localuser:root >/dev/null 2>&1 || true
    exec sudo DISPLAY="$DISPLAY" "$0" "$@"
fi

# Ensure display permission if invoked directly with sudo
sudo -u ubuntu DISPLAY="$DISPLAY" xhost +SI:localuser:root >/dev/null 2>&1 || true

unset XAUTHORITY
export DISPLAY
export XILINX_XRT=/usr
source /usr/local/share/pynq-venv/bin/activate

# Load USB webcam driver if /dev/video* is not present yet
if ! ls /dev/video* >/dev/null 2>&1; then
    modprobe uvcvideo || true
    sleep 1
fi

cd /home/ubuntu/EagleEye-AI
python3 eagleeye_async.py
