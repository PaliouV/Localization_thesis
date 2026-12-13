#!/usr/bin/env bash
# Όλα τα βήματα του εργαστηρίου για ένα κομμάτι άλλης πόλης (13 Δεκ 2026). Από τον φάκελο του repo, με το CARLA
# ανοιχτό και ΚΑΝΕΝΑ άλλο script να τρέχει. Δεν κάνει git pull / push (το κλειδί θέλει passphrase): αυτά με το χέρι.
#
#   1. Ποιο κομμάτι:   bash other_town/lab_steps.sh pick Town13
#      (βγάζει τα 5 καλύτερα τετράγωνα με έτοιμο --area· κοίτα τα με το look_at.py και διάλεξε ένα)
#   2. Όλα τα άλλα:    bash other_town/lab_steps.sh all Town13 X_MIN X_MAX Y_MIN Y_MAX
#      χάρτης λωρίδων → χάρτης LiDAR → χάρτης βάθους → 3 καταγραφές των 30 λεπτών (οι δύο χωρίς κίνηση, η μία με 50
#      οχήματα, όπως οι 3 hold-out του Town10) → ανιχνευτές λωρίδων + κτηρίων σε κάθε καταγραφή
#   Ένα βήμα μόνο του (π.χ. αν κάτι σταμάτησε): lanes | lidar | depth | drives | detect, με τα ίδια ορίσματα.
#
# Μετά, στο εργαστήριο (git με το χέρι): ανεβαίνουν οι χάρτες και τα CSV, ΟΧΙ οι φάκελοι με τις εικόνες:
#   git add <town>/ drives/<town>_drive_*.csv && git commit ... && git push
# Και στο Mac: python3 other_town/canyon_map.py <town>  →  python3 final_runs.py --town <town>

set -euo pipefail
PY=${PY:-~/carla-env/bin/python}
STEP=${1:?"βήμα: pick | all | lanes | lidar | depth | drives | detect"}
TOWN=${2:?"πόλη, π.χ. Town13"}
NAME=$(echo "$TOWN" | tr 'A-Z' 'a-z' | sed 's/_opt//; s/hd//')
MINUTES=${MINUTES:-30}

need_area() {
  [ $# -eq 4 ] || { echo "Θέλει και την περιοχή: X_MIN X_MAX Y_MIN Y_MAX"; exit 1; }
  AREA="$1 $2 $3 $4"
}

pick()   { $PY other_town/export_buildings.py --town "$TOWN"; $PY other_town/pick_area.py "$NAME"; }
lanes()  { $PY other_town/export_lanes.py --town "$TOWN" --area $AREA; }
lidar()  { $PY other_town/lidar_mapping.py --town "$TOWN" --area $AREA; }
depth()  { $PY other_town/depth_mapping.py --town "$TOWN" --area $AREA; }
drives() {
  for traffic in 0 0 50; do
    $PY BMW_spawn.py --cameras --minutes "$MINUTES" --traffic "$traffic" --town "$TOWN" --area $AREA
    $PY check_recording.py "$(ls -t drives/${NAME}_drive_*.csv | grep -v -e _lanes -e _buildings | head -1)"
  done
}
detect() {
  [ -f drives/camera_front_geometry.json ] || $PY lane_detector.py --from-carla
  for csv in $(ls drives/${NAME}_drive_*.csv | grep -v -e _lanes -e _buildings); do
    d=$(basename "$csv" .csv)
    [ -f "drives/${d}_lanes.csv" ] || $PY lane_detector.py "$d" --debug 10
    [ -f "drives/${d}_buildings.csv" ] || $PY building_detector.py "$d" --debug 10
  done
}

case "$STEP" in
  pick) pick ;;
  all) shift 2; need_area "$@"; lanes; lidar; depth; drives; detect ;;
  lanes|lidar|depth|drives|detect) shift 2; need_area "$@"; "$STEP" ;;
  *) echo "Άγνωστο βήμα: $STEP"; exit 1 ;;
esac
echo "Τέλος: $STEP"
