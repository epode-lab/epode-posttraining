#!/bin/bash
# Long-document training data for Odyssey, rebuilt on the H100 CPUs from public sources (no token): benchmark texts -> 13-gram index ->
# ProLong-64K subsets (books, whole repositories, arXiv, textbooks, OpenWebMath) -> Gutenberg (without the shard used as benchmark haystack)
# -> FinePDFs-Edu English and Chinese. Output: docstores under /data/pt/lcdata/data/docs/<source>/ (tokens .u16, offsets .idx.npy, meta, DONE).
R=/data/pt/lcdata; L=$R/logs; C=$R/code; mkdir -p $L $R/data/decon $R/data/docs $R/data/raw_tmp /data/hf_longctx
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HOME=/data/hf_longctx HF_HUB_ENABLE_HF_TRANSFER=0
export XDG_CACHE_HOME=/data/cache TMPDIR=/data/tmp HF_DATASETS_CACHE=/data/hf_longctx/datasets LC_TOK17=/opt/fd1t/tok/bpe65536_r1.json LONGX_EVALDATA=/data/pt/longctx/evaldata
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_CACHE
PY=/opt/omni-tide-20261102/.venv/bin/python; cd $C
say() { echo "$(date -u +%T) $*" >> $L/driver.log; }
if ! grep -q INDEX_DONE $L/decon_index.log 2>/dev/null; then
  say "dump long benchmark texts"; $PY longx_decon_dump.py > $L/decon_dump.log 2>&1; say "dump exit $?"
  say "dump short benchmark items"; $PY lc_dump_short_bench.py $R/data/ev_short > $L/short_dump.log 2>&1; say "short dump exit $?"
  say "build index"; $PY lc_decon_build_index.py --out $R/data/decon/index_lc13.npz --procs 24 --ev2 $R/data/ev_short --long /data/pt/longctx/evaldata/decon_texts --master "" > $L/decon_index.log 2>&1; say "index exit $?"
fi
grep -q INDEX_DONE $L/decon_index.log || { say "NO INDEX: stop"; exit 1; }
NW=${NW:-32}
for SPEC in book-65536:64:512 thestackv1_concat_by_repo-65536:64:512 arxiv:0:512 textbooks:0:512 openwebmath:8:128; do
  IFS=: read S T M <<< "$SPEC"; say "SUBSET_START $S take=$T min_tok=$M"
  for W in $(seq 0 $((NW - 1))); do
    nice -n 10 $PY lc_prolong_retok.py --repo princeton-nlp/prolong-data-64K --subset $S --take $T --worker $W --nworkers $NW --out $R/data/docs/prolong64k --min-tok $M > $L/prolong64k_${S}_w$W.log 2>&1 &
  done; wait
  say "SUBSET_DONE $S $(ls $R/data/docs/prolong64k/$S/*.DONE 2>/dev/null | wc -l) shards"
done
run_spec() {            # source|repo|pattern|take|min_tok|min_chars|nworkers|max_docs_per_file|exclude
  IFS='|' read S RP P T M MC W8 MD EX <<< "$1"; say "SOURCE_START $S"
  for W in $(seq 0 $((W8 - 1))); do
    nice -n 10 $PY lc_parquet_retok.py --source $S --repo $RP --pattern $P --take $T --worker $W --nworkers $W8 --out $R/data/docs --min-tok $M --min-chars $MC --max-docs-per-file ${MD:-0} --exclude "${EX:-}" > $L/parquet_${S}_w$W.log 2>&1 &
  done
}
run_spec "gutenberg_en|manu/project_gutenberg|data/en-|16|2048|8000|16|0|en-00000-of"
run_spec "finepdfs_edu_zh|HuggingFaceFW/finepdfs-edu|data/cmn_Hani/train/|6|1024|3000|6|30000|"
run_spec "finepdfs_edu_en|HuggingFaceFW/finepdfs-edu|data/eng_Latn/train/|6|2048|8000|6|30000|"
wait; say "ALL_DONE"
mkdir -p $R/data/reports; $PY lc_docstore_report.py --out $R/data/reports/docstores.json > $L/docstore_report.log 2>&1; say "report exit $?"
