#!/bin/bash
# After the machine has powered off: start it, check and download the results, power it off again. Deletes nothing.
ZONE=${ZONE:-asia-south1-a}; VM=${VM:-aeolus-cfd}
SSH="gcloud compute ssh $VM --zone $ZONE --tunnel-through-iap"
gcloud compute instances start "$VM" --zone "$ZONE"
for i in $(seq 1 30); do $SSH --command true --quiet 2>/dev/null && break; sleep 10; done
$SSH --command 'sudo shutdown -c 2>/dev/null; cd ~/aeolus7/aeolus_cfd; tail -4 progress.log; for d in runs/*; do
  printf "%-28s L:%s late:%s means:%s\n" $(basename $d) $([ -f $d/post_L/summary.json ] && echo ok || echo MISSING) $([ -f $d/post_late/summary.json ] && echo ok || echo MISSING) $([ -f $d/means.npz ] && echo ok || echo MISSING); done; ls -la results.tar.gz' || exit 1
gcloud compute scp "$VM":~/aeolus7/aeolus_cfd/results.tar.gz ./aeolus_cfd_results7.tar.gz --zone "$ZONE" --tunnel-through-iap || exit 1
gcloud compute instances stop "$VM" --zone "$ZONE" --quiet
echo "saved aeolus_cfd_results7.tar.gz. Download it from the VM output folder, or copy it with gcloud compute scp."
echo "The machine is stopped (disk only). Do NOT delete it until the results are confirmed."
