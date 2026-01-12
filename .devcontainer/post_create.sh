echo "magnendo:*:$(id -u):$(id -g):Magnendo User:/home/ubuntu:/bin/bash" >> /etc/passwd
echo "magnendo:*:$(id -u):$(id -g):Magnendo User:/home/ubuntu:/bin/tmux" >> /etc/passwd
git config --local core.fileMode false  # Otherwise this script will be detected as a git change (becuase its permissions have been changed)
