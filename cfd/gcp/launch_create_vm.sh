#!/bin/bash
# From Cloud Shell, in the folder holding aeolus_cfd_bundle2.tar.gz:
#   rm -rf aeolus_cfd && tar xzf aeolus_cfd_bundle2.tar.gz && bash aeolus_cfd/gcp/launch.sh
# The VM gets no external IP (project policy): SSH via IAP, internet via Cloud NAT.
ZONE=${ZONE:-asia-south1-a}; REGION=${ZONE%-*}; VM=${VM:-aeolus-cfd}; BUNDLE=${BUNDLE:-aeolus_cfd_bundle2.tar.gz}
[ -f "$BUNDLE" ] || { echo "$BUNDLE not found in $(pwd)"; exit 1; }
echo "project: $(gcloud config get-value project 2>/dev/null), zone: $ZONE"
gcloud services enable compute.googleapis.com iap.googleapis.com || exit 1
echo "== network (messages saying 'already exists' are fine)"
gcloud compute firewall-rules create aeolus-allow-iap-ssh --network default --direction INGRESS \
  --allow tcp:22 --source-ranges 35.235.240.0/20 2>&1 | tail -1
gcloud compute routers create aeolus-router --network default --region "$REGION" 2>&1 | tail -1
gcloud compute routers nats create aeolus-nat --router aeolus-router --region "$REGION" \
  --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges 2>&1 | tail -1
echo "== machine"
if gcloud compute instances describe "$VM" --zone "$ZONE" >/dev/null 2>&1; then
  echo "$VM already exists. Run cleanup.sh first if it is from an old batch."; exit 1; fi
gcloud compute instances create "$VM" --zone "$ZONE" --machine-type e2-highcpu-32 --no-address \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
  --boot-disk-size 100GB --boot-disk-type pd-balanced || { echo "Could not create the machine. Check the error above."; exit 1; }
SSH="gcloud compute ssh $VM --zone $ZONE --tunnel-through-iap"
echo "== waiting for SSH"
for i in $(seq 1 30); do $SSH --command true --quiet 2>/dev/null && break; sleep 10; done
$SSH --command true --quiet || { echo "SSH did not come up. Check the output above."; exit 1; }
gcloud compute scp "$BUNDLE" "$VM":~/bundle.tar.gz --zone "$ZONE" --tunnel-through-iap || exit 1
$SSH --command '
  set -e
  echo "installing OpenFOAM and Python packages (a few minutes)"
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openfoam python3-numpy python3-scipy python3-matplotlib > /dev/null
  dpkg -l openfoam python3-numpy python3-scipy python3-matplotlib | tail -4 | awk "{print \$2, \$3}"
  tar xzf bundle.tar.gz
  nohup setsid bash aeolus_cfd/run_batch.sh > aeolus_cfd/run_batch.out 2>&1 < /dev/null &
  echo "waiting for the preflight (1-2 min)"
  for i in $(seq 1 60); do grep -qE "preflight passed|PREFLIGHT FAILED" aeolus_cfd/progress.log 2>/dev/null && break; sleep 5; done
  sleep 20; cat aeolus_cfd/progress.log'
echo
echo "If the log says 'preflight passed' and lists 8 'start' lines, everything is running."
echo "Progress: bash aeolus_cfd/gcp/status.sh   (the machine powers itself off when done)"
