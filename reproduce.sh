#!/bin/sh
# Usage: sh reproduce.sh [all|neonatal|remifentanil|controls]
set -eu
cd "$(dirname "$0")"
mode=${1:-all}
case "$mode" in
  all|neonatal|remifentanil|controls) ;;
  *) echo "Use all, neonatal, remifentanil or controls" >&2; exit 2 ;;
esac
export RAYON_NUM_THREADS=3
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
cargo build --release --locked --bins
bin="${CARGO_TARGET_DIR:-target}/release"
if [ "$mode" = all ] || [ "$mode" = controls ]; then
  cargo test --release --locked --test study
  "$bin/tables"
  "$bin/infusion"
fi
if [ "$mode" = all ] || [ "$mode" = neonatal ]; then
  for step in refit all; do
    Rscript --vanilla -e 'write.table(nlme::Phenobarb[c("Subject","Wt","time","dose","conc")],row.names=FALSE,col.names=TRUE,quote=FALSE,sep=",")' | "$bin/phenobarbital" "$step"
  done
fi
if [ "$mode" = all ] || [ "$mode" = remifentanil ]; then
  Rscript --vanilla -e 'write.table(nlme::Remifentanil[c("ID","Time","Rate","Amt","conc")],row.names=FALSE,col.names=TRUE,quote=FALSE,sep=",")' | "$bin/replay" scores
  Rscript --vanilla -e 'write.table(nlme::Remifentanil[c("ID","Time","Rate","Amt","conc")],row.names=FALSE,col.names=TRUE,quote=FALSE,sep=",")' | "$bin/replay" shortfalls
fi
echo "Completed $mode checks." >&2
