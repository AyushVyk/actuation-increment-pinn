#!/bin/bash
# Deletes the machine (and its disk), the NAT and the router. Run only after the results have been confirmed.
ZONE=${ZONE:-asia-south1-a}; REGION=${ZONE%-*}; VM=${VM:-aeolus-cfd}
gcloud compute instances delete "$VM" --zone "$ZONE" --quiet
gcloud compute routers nats delete aeolus-nat --router aeolus-router --region "$REGION" --quiet
gcloud compute routers delete aeolus-router --region "$REGION" --quiet
