#!/bin/bash
# Run bundle7 on the EXISTING (stopped) machine. Installs into ~/aeolus7/aeolus_cfd; ~/aeolus_cfd (bundle2) and
# ~/aeolus5 (bundle5) are not touched. From Cloud Shell, in the folder holding aeolus_cfd_bundle7.tar.gz:
#   rm -rf aeolus_cfd && tar xzf aeolus_cfd_bundle7.tar.gz && bash aeolus_cfd/gcp/launch7.sh
ZONE=${ZONE:-asia-south1-a}; VM=${VM:-aeolus-cfd}; BUNDLE=${BUNDLE:-aeolus_cfd_bundle7.tar.gz}
[ -f "$BUNDLE" ] || { echo "$BUNDLE not found in $(pwd)"; exit 1; }
echo "md5 of the bundle: $(md5sum < $BUNDLE | cut -c1-32)  (compare with the recorded md5)"
ST=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format='value(status)') || { echo "machine $VM not found"; exit 1; }
echo "machine: $ST"
[ "$ST" = TERMINATED ] && { gcloud compute instances start "$VM" --zone "$ZONE" || exit 1; }
SSH="gcloud compute ssh $VM --zone $ZONE --tunnel-through-iap"
for i in $(seq 1 30); do $SSH --command true --quiet 2>/dev/null && break; sleep 10; done
$SSH --command true --quiet || { echo "SSH did not come up. Check the output above."; exit 1; }
gcloud compute scp "$BUNDLE" "$VM":~/bundle7.tar.gz --zone "$ZONE" --tunnel-through-iap || exit 1
$SSH --command '
  set -e
  sudo shutdown -c 2>/dev/null || true
  echo "solver processes already running: $(pgrep -c -x pimpleFoam || true)"
  [ "$(pgrep -c -x pimpleFoam || true)" = 0 ] || { echo "STOP: a solver is already running"; exit 1; }
  df -h ~ | tail -1
  [ -d ~/aeolus7 ] && mv ~/aeolus7 ~/aeolus7_prev_$(date +%H%M%S)
  mkdir -p ~/aeolus7 && tar xzf ~/bundle7.tar.gz -C ~/aeolus7
  cd ~/aeolus7 && nohup setsid bash aeolus_cfd/run_batch.sh > aeolus_cfd/run_batch.out 2>&1 < /dev/null &
  echo "waiting for the preflight (1-2 min)"
  for i in $(seq 1 60); do grep -qE "preflight passed|PREFLIGHT FAILED" ~/aeolus7/aeolus_cfd/progress.log 2>/dev/null && break; sleep 5; done
  sleep 30; cat ~/aeolus7/aeolus_cfd/progress.log
  echo "--- CPU binding of the solver processes (should list 0-31, not 0 or 1):"
  for p in $(pgrep -x pimpleFoam | head -4); do taskset -cp $p; done'
echo
echo "If the log says 'preflight passed', lists 2 'start' lines and the CPU list is 0-31, everything is running."
echo "Progress: bash aeolus_cfd/gcp/status7.sh   (the machine powers itself off when done, at the latest after 10 h)"
