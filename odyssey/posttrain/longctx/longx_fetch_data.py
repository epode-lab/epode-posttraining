#!/usr/bin/env python3
"""Download the public long-context benchmark files used by longx into <LONGX_EVALDATA>/raw/<repo>/ (default /data/pt/longctx/evaldata).

Sequential (one process, one file at a time) to respect the pod's I/O limits. Public datasets only: no token is read
(HF_HOME points at a folder that holds no token). Re-running skips files already present with the right size.

usage: HF_HOME=/data/hf_longctx HF_HUB_ENABLE_HF_TRANSFER=0 python longx_fetch_data.py [--only longbench,mrcr,...]
"""
import argparse, json, os, sys, time, zipfile
from pathlib import Path

RAW = Path(os.environ.get("LONGX_EVALDATA", "/data/pt/longctx/evaldata")) / "raw"

# group -> (repo_id, [files or glob prefixes]); a trailing "/" means every file under that folder
SOURCES = {
    "longbench":    ("zai-org/LongBench", ["data.zip", "README.md"]),
    "longbench_v2": ("zai-org/LongBench-v2", ["data.json", "README.md"]),
    "mrcr":         ("openai/mrcr", ["2needle/", "4needle/", "8needle/", "README.md"]),
    "nolima":       ("amodaresi/NoLiMa", ["LICENSE", "README.md", "haystack/LICENSES.md", "haystack/rand_shuffle/",
                                          "haystack/rand_shuffle_long/", "needlesets/"]),
    "infinitebench": ("xinrongzhang2022/InfiniteBench", ["README.md", "passkey.jsonl", "number_string.jsonl",
                                                        "kv_retrieval.jsonl", "longbook_choice_eng.jsonl",
                                                        "longbook_qa_chn.jsonl", "code_debug.jsonl", "math_find.jsonl"]),
    "aa_lcr":       ("ArtificialAnalysis/AA-LCR", ["AA-LCR_Dataset.csv", "README.md",
                                                   "extracted_text/AA-LCR_extracted-text.zip"]),
    # haystacks (public-domain Project Gutenberg books): one English and the Chinese shard
    "gutenberg":    ("manu/project_gutenberg", ["data/en-00000-of-00052-7cda8f63c262acf8.parquet",
                                                "data/zh-00000-of-00001-bca42330c6f1826c.parquet", "README.md"]),
    # RULER qa_1 / qa_2 sources (dev sets)
    "squad_v2":     ("rajpurkar/squad_v2", ["squad_v2/validation-"]),
    "hotpotqa":     ("hotpotqa/hotpot_qa", ["distractor/validation-"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(SOURCES))
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    manifest_p = RAW / "manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    for grp in a.only.split(","):
        repo, wants = SOURCES[grp]
        info = api.dataset_info(repo, files_metadata=True)
        files = {s.rfilename: s.size for s in info.siblings}
        # exact name, or prefix match when the wanted entry ends with "/" (folder) or "-" (sharded parquet)
        pick = [f for f in sorted(files) if any(f == w or (w[-1] in "/-" and f.startswith(w)) for w in wants)]
        dst = RAW / repo.replace("/", "__")
        dst.mkdir(parents=True, exist_ok=True)
        for f in pick:
            out = dst / f
            if out.exists() and files[f] and out.stat().st_size == files[f]:
                print(f"[skip] {repo}/{f}", flush=True); continue
            t0 = time.time()
            for attempt in range(4):
                try:
                    hf_hub_download(repo, f, repo_type="dataset", revision=info.sha, local_dir=str(dst))
                    break
                except Exception as e:  # transient network errors: back off, never parallel retries
                    print(f"[retry {attempt}] {repo}/{f}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                print(f"[FAILED] {repo}/{f}", flush=True); continue
            print(f"[ok] {repo}/{f} {files[f] / 2**20:.1f} MiB {time.time() - t0:.0f}s", flush=True)
        manifest[grp] = {"repo": repo, "sha": info.sha, "files": {f: files[f] for f in pick},
                         "license": (info.card_data or {}).get("license") if info.card_data else None,
                         "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if grp == "longbench" and (dst / "data.zip").exists() and not (dst / "data").exists():
            with zipfile.ZipFile(dst / "data.zip") as z:
                z.extractall(dst)
            print("[unzip] longbench data.zip", flush=True)
        if grp == "aa_lcr":
            z = dst / "extracted_text" / "AA-LCR_extracted-text.zip"
            if z.exists() and not (dst / "extracted_text" / "unzipped").exists():
                with zipfile.ZipFile(z) as zz:
                    zz.extractall(dst / "extracted_text" / "unzipped")
                print("[unzip] aa_lcr extracted text", flush=True)
        manifest_p.write_text(json.dumps(manifest, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
