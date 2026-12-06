#!/bin/bash
# usage: build_mesh.sh FAN_ELEMENTS  -> builds mesh, converts, fixes patches, runs checkMesh in meshcase/
set -e
FAN=$1
cd /home/user/cfd/mesh
sed "s/gmsh.option.setNumber(\"Mesh.Algorithm\", 8)/gmsh.option.setNumber(\"Mesh.Algorithm\", 8); gmsh.option.setNumber(\"Mesh.BoundaryLayerFanElements\", $FAN)/" make_mesh.py > make_mesh_fan.py
python3 make_mesh_fan.py sd7080.msh > mesh.log 2>&1
M=/home/user/cfd/meshcase; rm -rf $M/constant/polyMesh $M/log.*
cd $M
source /usr/share/openfoam/etc/bashrc >/dev/null 2>&1 || true
gmshToFoam ../mesh/sd7080.msh > log.gmshToFoam 2>&1
python3 - << 'PY'
import re
p = "/home/user/cfd/meshcase/constant/polyMesh/boundary"; s = open(p).read()
for name, typ in (("frontAndBack", "empty"), ("airfoil", "wall"), ("farfield", "patch")):
    s = re.sub(r'(\b' + name + r'\b\s*\{[^}]*?type\s+)\w+;', r'\g<1>' + typ + ';', s, flags=re.S)
s = re.sub(r'\s*physicalType\s+\w+;', '', s); open(p, "w").write(s)
PY
checkMesh > log.checkMesh 2>&1 || true
echo "fan=$FAN: $(grep -oE '3D elements:.*' ../mesh/mesh.log) | $(grep -E 'Mesh OK|Failed [0-9]+ mesh checks' log.checkMesh) | $(grep -oE 'Max non-orthogonality = [0-9.]+' log.checkMesh) | $(grep -oE 'Max skewness = [0-9.]+' log.checkMesh)"
