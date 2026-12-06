#!/bin/bash
ZONE=${ZONE:-asia-south1-a}; VM=${VM:-aeolus-cfd}
ST=$(gcloud compute instances describe "$VM" --zone "$ZONE" --format='value(status)'); echo "machine: $ST"
[ "$ST" = RUNNING ] && gcloud compute ssh "$VM" --zone "$ZONE" --tunnel-through-iap --command '
  cd ~/aeolus7/aeolus_cfd && tail -25 progress.log
  for d in runs/*; do printf "%-28s " $(basename $d); if [ -s $d/log.run2 ]; then grep "^Time = " $d/log.run2 | tail -1; else grep "^Time = " $d/log.run1 | tail -1; fi; done
  df -h ~ | tail -1' 2>/dev/null
