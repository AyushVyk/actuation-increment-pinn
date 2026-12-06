#!/bin/bash
# bundle5: long runs at 450k, 5 deg (coarse mesh, laminar pimpleFoam, maxCo 8), all restarted from t = T_RS (14).
#   phase 1: T_RS -> T_MID (20), write every 0.5, then a phase-1 check (forces averaged over [T_MID-4, T_MID]);
#   phase 2: T_MID -> T_END (40), write every 0.05, with a pruner that reconstructs U and p only and deletes the
#            decomposed copies (disk), keeping the newest 3 times untouched while the solver runs;
#   post:    forces/wake averaged over [avg_start, T_END] and [30, T_END]; 2-unit block means; mean fields and
#            Reynolds stresses (compute_means.py) over [avg_start, T_END].
# Preflight must pass before any solver starts. Raw U/p and the full final time stay on the disk; nothing is deleted
# except decomposed copies that have been reconstructed. The machine powers off at the end (or at MAXH) but is NOT deleted.
B=$(cd "$(dirname "$0")" && pwd); cd "$B"
JOBS=${JOBS:-jobs_long.txt}; MAXH=${MAXH:-10}; SMOKE=${SMOKE:-0}; PY=${PY:-python3}
T_RS=${T_RS:-14}; T_MID=${T_MID:-20}; T_END=${T_END:-40}; T_LATE=${T_LATE:-30}; MINDISK=${MINDISK:-25}
WRITE1=${WRITE1:-0.5}; WRITE2=${WRITE2:-0.05}; PRUNE_SLEEP=${PRUNE_SLEEP:-240}
SRC_PREV=${SRC_PREV:-$HOME/aeolus_cfd/runs}           # bundle2 run folder on the VM (source of the DC 0.10 restart)
START=$(date +%s); DEADLINE=$(( START + MAXH*3600 - 2700 ))
log(){ echo "$(date '+%F %T') $*" | tee -a "$B/progress.log"; }
fail(){ log "PREFLIGHT FAILED: $*"; log "nothing was run; powering off"; [ "$SMOKE" = 1 ] || sudo shutdown -h now; exit 1; }
[ "$SMOKE" = 1 ] || sudo shutdown -h +$((MAXH*60)) "aeolus safety stop" 2>/dev/null
source /usr/share/openfoam/etc/bashrc >/dev/null 2>&1
LIB="$B/lib/libplasmaBurstForce.so"
mapfile -t JL < <(grep -v '^\s*#' "$JOBS" | grep -v '^\s*$')
NJ=${#JL[@]}; NCORE=$(( $(nproc) / ${HT:-2} )); NP=${NP:-$(( NCORE / NJ ))}; [ "$NP" -lt 2 ] && NP=2

# ------------------------------------------------------------------ preflight
log "preflight: $(nproc) vCPU, $NJ jobs, np $NP each, restart $T_RS -> $T_MID -> $T_END, deadline in $(( (DEADLINE-START)/60 )) min"
log "versions: $($PY -c 'import sys,numpy,scipy,matplotlib;print(sys.version.split()[0],numpy.__version__,scipy.__version__,matplotlib.__version__)' 2>&1)"
command -v pimpleFoam >/dev/null || fail "pimpleFoam not found"
command -v reconstructPar >/dev/null || fail "reconstructPar not found"
[ "$(pgrep -c -x pimpleFoam)" = 0 ] || fail "pimpleFoam processes are already running"
AVAIL=$(df -BG --output=avail "$B" | tail -1 | tr -dc 0-9); log "disk available: ${AVAIL} GB (need $MINDISK)"
[ "$AVAIL" -ge "$MINDISK" ] || fail "only ${AVAIL} GB free"
(cd "$B/restart" && md5sum --quiet -c ../restart_md5.txt) >> "$B/progress.log" 2>&1 || fail "restart snapshot checksums differ"
log "restart snapshots: checksums OK"
for j in "${JL[@]}"; do
  set -- $j; rs=$7
  case "$rs" in
    prev:*) src="$SRC_PREV/${rs#prev:}"; d="$src/$T_RS"
      for f in U U_0 p phi phi_0 uniform/time; do [ -s "$d/$f" ] || fail "$1: restart $d/$f missing"; done
      grep -qE "^\s*value\s+$T_RS;" "$d/uniform/time" || fail "$1: $d/uniform/time is not t = $T_RS"
      grep -qE "^\s*DC\s+$5;" "$src/system/fvOptions" || grep -qE "^\s*DC\s+$(python3 -c "print(float('$5'))");" "$src/system/fvOptions" || fail "$1: source case DC differs from $5"
      grep -qE "^\s*Fplus\s+$4;" "$src/system/fvOptions" || fail "$1: source case F+ differs from $4"
      log "$1: restart from $d (DC $(grep -E '^\s*DC ' $src/system/fvOptions | tr -s ' '), md5 U $(md5sum < $d/U | cut -c1-12))";;
    *) [ -d "$B/restart/$rs" ] || fail "$1: no restart $rs"
      grep -qE "^\s*value\s+$T_RS;" "$B/restart/$rs/uniform/time" || fail "$1: restart $rs is not t = $T_RS";;
  esac
done
PF="$B/preflight"; rm -rf "$PF"
$PY make_case.py "$PF" --re 450000 --aoa 5 --fplus 1 --dc 0 --and 2.634 --tend 5.5 --np 2 \
   --polymesh "$B/meshes/coarse/polyMesh" --lib "$LIB" --geom "$B/sd7080_geom.json" >/dev/null || fail "make_case"
cp -r "$B/restart/base" "$PF/5.5"
$PY postproc.py "$PF" --avg-start 5.5 --out "$PF/post" > "$PF/log.post" 2>&1 || fail "postproc crashed: $(tail -2 $PF/log.post)"
$PY - "$PF/post/summary.json" <<'PYEOF' >> "$B/progress.log" 2>&1 || fail "postproc numbers differ from the reference"
import json, sys
s = json.load(open(sys.argv[1])); r = [x for x in s["series"] if abs(x["t"] - 5.5) < 1e-9][0]
ref = {"Cl_p": 0.7446438798405542, "Cd_p": 0.017322420715983732, "Cd_f": 0.0035685064724369463, "Cd_wake15": 0.013254281498094855}
ok = all(abs(r[k] - v) < 1e-9 for k, v in ref.items())
print("preflight postproc t=5.5:", {k: round(r[k], 6) for k in ref}, "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
PYEOF
$PY compute_means.py "$PF" --start 0 --out "$PF/means_test.npz" > "$PF/log.means" 2>&1 && fail "compute_means accepted a 1-snapshot window" || true
grep -q "only" "$PF/log.means" || fail "compute_means did not run: $(tail -2 $PF/log.means)"
(cd "$PF" && decomposePar > log.decompose 2>&1) || fail "decomposePar"
log "preflight passed"

# ------------------------------------------------------------------ jobs
post_case(){  # case tag avg_start
  local c=$1
  (cd "$c" && reconstructPar -newTimes > log.reconstruct_$2 2>&1)
  $PY "$B/postproc.py" "$c" --avg-start $3 --out "$c/post_$2" > "$c/log.post_$2" 2>&1 || { log "$(basename $c) POSTPROC FAILED ($2): $(tail -1 $c/log.post_$2)"; return 1; }
  $PY - "$c/post_$2/summary.json" <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1])); a = s["average"]
print(f"window {s['avg_window']} n={s['n_avg']}: " + " ".join(f"{k}={a[k]:.5f}" for k in ("Cl_p", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20")))
PYEOF
}
prune_pass(){  # case keep: reconstruct U and p for all phase-2 processor times except the newest $keep, then delete those processor copies
  local c=$1 keep=$2
  mapfile -t TS < <(ls "$c/processor0" 2>/dev/null | grep -E '^[0-9.]+$' | awk -v m=$T_MID '$1+0 > m+1e-9' | sort -g)
  local todo=$(( ${#TS[@]} - keep )); [ $todo -le 0 ] && return 0
  (cd "$c" && reconstructPar -time "${TS[0]}:${TS[$((todo-1))]}" -fields '(U p)' -newTimes >> log.reconstruct_prune 2>&1)
  local t
  for t in "${TS[@]:0:$todo}"; do
    if [ -s "$c/$t/U" ] && [ -s "$c/$t/p" ]; then rm -rf "$c"/processor*/"$t"; else log "$(basename $c) PRUNE: t=$t not reconstructed, processor copies kept"; fi
  done
}
run_job(){  # name re aoa fplus dc and restart avg_start
  local n=$1 rs=$7 avg=$8 np=$NP c="$B/runs/$1"; rm -rf "$c"
  $PY make_case.py "$c" --re $2 --aoa $3 --fplus $4 --dc $5 --and $6 --tend $T_MID --write $WRITE1 --np $np --maxco 8 \
     --polymesh "$B/meshes/coarse/polyMesh" --lib "$LIB" --geom "$B/sd7080_geom.json" >/dev/null || { log "$n MAKE_CASE FAILED"; return; }
  case "$rs" in prev:*) cp -r "$SRC_PREV/${rs#prev:}/$T_RS" "$c/$T_RS";; *) cp -r "$B/restart/$rs" "$c/$T_RS";; esac
  (cd "$c" && decomposePar -time $T_RS > log.decompose 2>&1) || { log "$n DECOMPOSE FAILED"; return; }
  log "$n start (np $np): Re $2 aoa $3 F+ $4 DC $5 A_nd $6 restart $rs at t = $T_RS, average from $avg; plasma $(grep -E '^\s*active' $c/system/fvOptions | tr -s ' ') $(grep -E '^\s*(Fplus|DC) ' $c/system/fvOptions | tr -s ' ' | tr '\n' ' ')"
  local left=$(( DEADLINE - $(date +%s) )); [ $left -lt 120 ] && left=120
  (cd "$c" && timeout $left mpirun --bind-to none --oversubscribe --allow-run-as-root -np $np pimpleFoam -parallel > log.run1 2>&1)
  log "$n phase 1 ended (exit $?), $(grep '^Time = ' $c/log.run1 | tail -1)"
  log "$n phase-1 check: $(post_case $c p1 $(python3 -c "print($T_MID-4)") 2>&1 | tail -1)"
  sed -i "s/^endTime .*/endTime         $T_END;/; s/^writeInterval .*/writeInterval   $WRITE2;/" "$c/system/controlDict"
  left=$(( DEADLINE - $(date +%s) )); [ $left -lt 120 ] && left=120
  (cd "$c" && exec timeout $left mpirun --bind-to none --oversubscribe --allow-run-as-root -np $np pimpleFoam -parallel > log.run2 2>&1) &
  local sp=$!
  while kill -0 $sp 2>/dev/null; do sleep $PRUNE_SLEEP; prune_pass "$c" 3; done
  wait $sp; local ex=$?
  log "$n phase 2 ended (exit $ex), $(grep '^Time = ' $c/log.run2 | tail -1)"
  (cd "$c" && reconstructPar -latestTime -newTimes >> log.reconstruct_prune 2>&1)     # full final time (all fields) for any later restart
  prune_pass "$c" 0
  log "$n disk: $(du -sh $c | cut -f1), processor times left: $(ls $c/processor0 | grep -cE '^[0-9.]+$')"
  log "$n final $avg-:  $(post_case $c L $avg 2>&1 | tail -1)"
  log "$n final $T_LATE-: $(post_case $c late $T_LATE 2>&1 | tail -1)"
  log "$n blocks: $($PY - "$c/post_L/summary.json" <<'PYEOF'
import json, sys, numpy as np
s = json.load(open(sys.argv[1])); t0, t1 = s["avg_window"]; ser = [x for x in s["series"] if t0 - 1e-9 <= x["t"] <= t1 + 1e-9]
t = np.array([x["t"] for x in ser]); out = []
for k in ("Cl_p", "Cd_p", "Cd_wake15"):
    v = np.array([x[k] for x in ser]); e = np.arange(t0, t1 - 1e-9, 2.0)
    b = [v[(t >= a - 1e-9) & (t < a + 2 - 1e-9)].mean() for a in e if ((t >= a - 1e-9) & (t < a + 2 - 1e-9)).sum() > 10]
    out.append(f"{k} 2-unit blocks " + " ".join(f"{x:.5f}" for x in b))
print(" | ".join(out))
PYEOF
)"
  $PY "$B/compute_means.py" "$c" --start $avg --end $T_END --out "$c/means.npz" > "$c/log.means" 2>&1 && log "$n $(tail -1 $c/log.means)" || log "$n MEANS FAILED: $(tail -1 $c/log.means)"
  tail -200 "$c/log.run1" > "$c/log.run1.tail"; tail -200 "$c/log.run2" > "$c/log.run2.tail"
}
mkdir -p "$B/runs"
for j in "${JL[@]}"; do run_job $j & sleep 2; done
wait
cd "$B" && tar czf results.tar.gz progress.log preflight/log.* $(ls -d runs/*/post_p1 runs/*/post_L runs/*/post_late runs/*/means.npz runs/*/log.*.tail runs/*/log.decompose runs/*/log.post_* runs/*/log.means runs/*/case_params.json 2>/dev/null)
log "all done, packed results.tar.gz ($(du -h results.tar.gz | cut -f1)); disk available $(df -BG --output=avail "$B" | tail -1 | tr -dc 0-9) GB"
[ "$SMOKE" = 1 ] || sudo shutdown -h now
