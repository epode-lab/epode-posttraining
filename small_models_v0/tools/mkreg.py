import json
R="/opt/epode_ev2/results/"; RU="/opt/epode_runs/"
TN="bpe49152 tokenizer.json sha256 6950a63f...a313 (EOT0 END9 user4 assistant5 system6)"
TC="cl100k_base via tiktoken encode_ordinary (ranks sha 3494aad2...4443 per TOKENIZER_IDENTITY receipt); HF tokenizer.json sha256 ad5bcd6e...2f9f not used by ev2"
def ev(name, sc=None, ll=None, p0=None):
    d={}
    if sc: d["score"]=R+name+"/score.json"
    if ll: d["loglik"]=R+name+"/loglik.json"
    if p0: d["p0"]=R+name+"/p0_score.json"
    return d
def e(model,role,path,sha,src,parent,tok,evals,scores,notes,verified):
    return dict(model=model,role=role,path=path,sha256=sha,sha_source=src,parent=parent,tokenizer=tok,eval_results=evals,key_scores=scores,notes=notes,verification=verified)
C="ev2_chat_greedy_v1"; L="ev2_loglik_v1 avg8 0-shot + MMLU 5-shot"
reg=[
# ---------------- NOTE
e("note","base","/opt/epode_posttrain_upgrade_20261126/weights/note/model.safetensors","49fd9d5c3701665140381aab536593b5defa8f14292c8c176599b87038e5d941",
  "weights/SMALL_WEIGHTS_READY.json receipt; recomputed 2026-11-27, MATCH",None,TN,ev("note_base",1,1),
  {C:{"natural_stop":0.24,"repetition":0.87,"mtc":0.062,"ifeval_avg":0.238,"multiif":0.165,"gsm8k":0.031,"math500":0.056,"he+":0.018,"mbpp+":0.034},L:{"avg8":0.590,"mmlu5":0.358},"hf_card":{"avg8":58.44,"mmlu":35.66,"gsm8k":5.0}},
  "Epode Note 0.49B MoE (14L d1024, 46 experts top-4, tied emb). Staged from /workspace/epode_hf/release_1121/note. END row id9 untrained (norm 18.0 vs EOT 7.27); behavior eval assistant_end_rate 0.0.","verified"),
e("note","intermediate","/opt/epode_runs/init/note_endinit/model.safetensors","50fd40159e7e61c615d3f708745ba99d6f02ba6d7981c16f2c7a6e45f61cccd0","run_config.json init_sha256 of s1_note_ei_*","note_base",TN,{},{},
  "emb[9]:=emb[0] (END<-EOT), INIT_CHANGE.json","receipt"),
e("note","intermediate","/opt/epode_runs/init/note_roleinit/model.safetensors","367efc7be18672430e1a6916d52ccdcd30d29f82405bba638f431daf5cfe34f6","run_config.json init_sha256 of s1_note_ri_lr5e-5","note_endinit",TN,{},{},
  "END<-EOT + role rows 4/5/6 <- mean word embeddings at median norm. Verified only rows 4,5,6,9 differ from base; all other tensors identical.","verified (tensor diff)"),
e("note","intermediate (failed)",RU+"s1_note_lr2e-5/hf/model.safetensors",None,None,"note_base",TN,ev("s1_note_lr2e-5",1),
  {C:{"natural_stop":0.06,"repetition":0.91,"mtc":0.004,"ifeval_avg":0.231}},"S1 without END init and emb_lr 6.7e-6: END never learned -> no stopping. Resume slots deleted; LATEST state sha d9e2d361.","verified scores"),
e("note","intermediate",RU+"s1_note_ei_lr2e-5/hf/model.safetensors",None,None,"note_endinit",TN,{},{}, "eval job killed (SIGTERM) after ifeval; no score.json. Resume slots deleted.","verified"),
e("note","intermediate",RU+"s1_note_ei_lr5e-5/hf/model.safetensors",None,None,"note_endinit",TN,{},{}, "eval paused by pause_evals.sh (SIGSTOP) then SIGTERM; no score.json. Resume slots deleted.","verified"),
e("note","intermediate",RU+"s1_note_ri_lr5e-5/hf/model.safetensors","848747c0d50756757f8cee03a87eb09aba5977685c0d90685ccedd79925e4da8","s2_note_lr3e-5 run_config init_sha256","note_roleinit",TN,ev("s1_note_ri_lr5e-5",1,1),
  {C:{"natural_stop":0.737,"repetition":0.26,"mtc":0.354,"ifeval_avg":0.248,"gsm8k":0.084},L:{"avg8":0.592,"mmlu5":0.337}},"946 steps (2 epochs)","receipt"),
e("note","intermediate",RU+"s2_note_lr3e-5/hf/model.safetensors","bfd2cc3b6d47d77532c0eae75edc7ec3f711741179d735cae4b4081b87feb758","s3_note run_config init_sha256","s1_note_ri_lr5e-5",TN,ev("s2_note_lr3e-5",1,1),
  {C:{"natural_stop":0.787,"repetition":0.227,"mtc":0.338,"ifeval_avg":0.284},L:{"avg8":0.589,"mmlu5":0.328}},"","receipt"),
e("note","intermediate",RU+"s3_note_lr2e-5/hf/model.safetensors",None,None,"s2_note_lr3e-5",TN,ev("s3_note_lr2e-5",1,1),
  {C:{"natural_stop":0.773,"repetition":0.23,"mtc":0.304,"ifeval_avg":0.313,"he+":0.146},L:{"avg8":0.592,"mmlu5":0.323}},"","verified scores"),
e("note","intermediate",RU+"s3b_note_lr2e-5/hf/model.safetensors",None,None,"s2_note_lr3e-5",TN,ev("s3b_note_lr2e-5",1),
  {C:{"natural_stop":0.717,"repetition":0.28,"mtc":0.354,"ifeval_avg":0.319}},"S3 variant (IF/knowledge/behaviour share); worse stop than s3. lq marks failed (killed in loglik).","verified scores"),
e("note","intermediate",RU+"apo_note_s3_note_lr2e-5/hf/model.safetensors",None,None,"s3_note_lr2e-5",TN,ev("apo_note_s3_note_lr2e-5",1,1),
  {C:{"natural_stop":0.91,"repetition":0.127,"mtc":0.346,"ifeval_avg":0.329},L:{"avg8":0.592,"mmlu5":0.321}},"APO-zero beta0.1 lr5e-6 2ep, on-policy pairs (10301)","verified scores; parent from job_pref.sh"),
e("note","intermediate",RU+"apo_note_apo_note_s3_note_lr2e-5/hf/model.safetensors","a531960f78d1e9749523deafa40deb995ad690bbf47a4eb0dfbd0bcfa2434099","s4_note run_config init_sha256; recomputed MATCH","apo_note_s3_note_lr2e-5",TN,ev("apo_note_apo_note_s3_note_lr2e-5",1,1),
  {C:{"natural_stop":0.93,"repetition":0.083,"mtc":0.308,"ifeval_avg":0.358,"multiif":0.285,"gsm8k":0.092,"math500":0.068,"he+":0.11,"mbpp+":0.225},L:{"avg8":0.592,"mmlu5":0.322}},"APO round 2 (PAIR_SEED=777, 8295 pairs)","verified"),
e("note","instruct",RU+"s4_note_lr2e-5/hf/model.safetensors","90959a11a21149ae111102cbea72556185e302b3ac3cc543be84db1876d8c935","computed 2026-11-27 (no prior receipt); state LATEST resume_slot_1.pt sha 1c5dd2f2dc28...","apo_note_apo_note_s3_note_lr2e-5",TN,ev("s4_note_lr2e-5",1,None,1),
  {C:{"natural_stop":0.937,"repetition":0.083,"mtc":0.346,"ifeval_avg":0.355,"multiif":0.282,"gsm8k":0.083,"math500":0.06,"he+":0.159,"mbpp+":0.217},"p0_local_judge_v1":{"multichallenge":18.55,"wb_score":-26.82,"alpacaeval_lc":0.95,"arenahard":0.1,"mtbench":4.11,"simpleqa":0.9,"followbench_en_hsr":3.55}},
  "Current best Note instruct (mixed vs parent: better mtc/he+/stop, worse gsm8k/math/mbpp). NO loglik run -> MMLU non-regression unchecked; all Note instruct lines with loglik show MMLU 0.32-0.34 vs base 0.358.","verified"),
e("note","intermediate (rejected)",RU+"qp_note/hf/model.safetensors",None,None,"s4_note_lr2e-5",TN,ev("qp_note",1,None,1),
  {C:{"natural_stop":0.757,"repetition":0.227,"mtc":0.321}},"Judge quality-preference APO: broke stopping (93.7->75.7) per job_qpmix.sh comment and score.json.","verified"),
e("note","intermediate (pilot)",RU+"dpo_note_s2pilot_dpobeta0.1/hf/model.safetensors",None,None,"s2_note_lr3e-5",TN,ev("dpo_note_s2pilot_dpobeta0.1",1),{C:{"natural_stop":0.813,"mtc":0.321}},"DPO pilot; also apo_zerobeta0.1 and dpobeta0.1lnorm variants (lnorm grad_norm ~0.1: no learning)","verified"),
# ---------------- VERSE
e("verse","base","/opt/epode_posttrain_upgrade_20261126/weights/verse/model.safetensors","eb7addea5b2a387cbc28b6ad325466407f5d7866b8548e367b8d144ac5b3725f","weights/SMALL_WEIGHTS_READY.json receipt; recomputed MATCH",None,TN,ev("verse_base",1,1),
  {C:{"natural_stop":0.103,"repetition":0.857,"mtc":0.004,"ifeval_avg":0.339,"gsm8k":0.027},L:{"avg8":0.634,"mmlu5":0.408},"hf_card":{"avg8":63.05,"mmlu":41.08,"gsm8k":20.62}},
  "Epode Verse 1.12B MoE (16L d1280, 48 experts top-4, tied emb). From /workspace/epode_hf/release_1121/verse. END row untrained (norm 22.6).","verified"),
e("verse","intermediate","/opt/epode_runs/init/verse_endinit/model.safetensors","9e4f64127b586149528c8d2eafba42afd4db2d43146849c5ae9f191e167b436c","run_config init_sha256","verse_base",TN,{},{},"END<-EOT","receipt"),
e("verse","intermediate","/opt/epode_runs/init/verse_roleinit/model.safetensors","f741569774eb9ccac4acb111fe012de3fa79b2eeb798cdb76feed33e618539d0","run_config init_sha256","verse_endinit",TN,{},{},"rows 4,5,6,9 changed only (verified)","verified (tensor diff)"),
e("verse","intermediate",RU+"s1_verse_ei_lr1.5e-5/hf/model.safetensors",None,None,"verse_endinit",TN,{},{},"eval SIGSTOP/SIGTERM, no score. Resume slots deleted.","verified"),
e("verse","intermediate",RU+"s1_verse_ri_lr3e-5/hf/model.safetensors","976b41cf59b51db0ba0edb6d48cbaa0b59a906412ca03e44df9ca9a85d95f5c9","s2_verse run_config init_sha256","verse_roleinit",TN,ev("s1_verse_ri_lr3e-5",1,1),
  {C:{"natural_stop":0.737,"repetition":0.263,"mtc":0.475,"ifeval_avg":0.307},L:{"avg8":0.628,"mmlu5":0.393}},"","receipt"),
e("verse","intermediate",RU+"s2_verse_lr2e-5/hf/model.safetensors","9f43a23064eecdb2496c4ff5fc3de37eb606884be15bc815928686b4f274edf4","s3_verse run_config init_sha256","s1_verse_ri_lr3e-5",TN,ev("s2_verse_lr2e-5",1,1),
  {C:{"natural_stop":0.827,"repetition":0.167,"mtc":0.533,"ifeval_avg":0.372},L:{"avg8":0.635,"mmlu5":0.393}},"","receipt"),
e("verse","intermediate",RU+"s3_verse_lr1.5e-5/hf/model.safetensors",None,None,"s2_verse_lr2e-5",TN,ev("s3_verse_lr1.5e-5",1,1),
  {C:{"natural_stop":0.797,"repetition":0.193,"mtc":0.537,"ifeval_avg":0.436},L:{"avg8":0.637,"mmlu5":0.403}},"","verified scores"),
e("verse","intermediate",RU+"apo_verse_s3_verse_lr1.5e-5/hf/model.safetensors",None,None,"s3_verse_lr1.5e-5",TN,ev("apo_verse_s3_verse_lr1.5e-5",1,1),
  {C:{"natural_stop":0.947,"repetition":0.043,"mtc":0.483,"ifeval_avg":0.46,"gsm8k":0.245},L:{"avg8":0.638,"mmlu5":0.399}},"APO round 1","verified scores"),
e("verse","instruct",RU+"apo_verse_apo_verse_s3_verse_lr1.5e-5/hf/model.safetensors","edeb10f9285a1e3e15867ca70acbee9a61e4352629d6b814697be28d9d3678de","s4_verse run_config init_sha256; recomputed MATCH","apo_verse_s3_verse_lr1.5e-5",TN,ev("apo_verse_apo_verse_s3_verse_lr1.5e-5",1,None,1),
  {C:{"natural_stop":0.967,"repetition":0.02,"mtc":0.487,"ifeval_avg":0.482,"multiif":0.359,"gsm8k":0.258,"math500":0.174,"he+":0.189,"mbpp+":0.397},"p0_local_judge_v1":{"multichallenge":22.84,"wb_score":-20.45,"alpacaeval_lc":3.56,"arenahard":1.4,"mtbench":4.84,"simpleqa":1.2,"followbench_en_hsr":3.87}},
  "Current best Verse instruct. loglik (ll_apo2_verse) still RUNNING at audit time -> MMLU unchecked; parent apo1 had MMLU 0.399 vs base 0.408.","verified"),
e("verse","intermediate",RU+"s4_verse_lr1e-5/hf/model.safetensors","37b31d8e16b1cf63e65f6c47adf35d31d4299a03bac8db0af4a0b4e69f735dde","computed 2026-11-27","apo_verse_apo_verse_s3_verse_lr1.5e-5",TN,ev("s4_verse_lr1e-5",1),
  {C:{"natural_stop":0.953,"repetition":0.037,"mtc":0.525,"ifeval_avg":0.446,"gsm8k":0.22,"he+":0.171,"mbpp+":0.373}},"Training crashed at final save (OSError insufficient local space); hf exported from periodic step 288/290 (s4_verse_fin). Worse than parent on IF/math/code.","verified"),
# ---------------- CANTO
e("canto","base","/opt/epode_runs/init/canto_base_hf/model-0000{1,2}-of-00002.safetensors","shard1 d7ac1c0cf773afed7e4cc27c82ba4255ceba83765de734bd663a31829a2c05f6; shard2 0d0447d69fd889f213ae12b77697c35487e80fde19ee803fa15e0c7cfda40748",
  "HF download metadata (.cache/huggingface, commit 4cc1e85bebbce01a63febd40dffc39c526326b24, etag=sha256); recomputed 2026-11-27, MATCH",None,TC,ev("canto_base",None,1),
  {L:{"avg8":0.680,"mmlu5":0.473},"ev2_chat_greedy_v1 (partial, recomputed in-memory from saved responses)":{"chat_open_natural_stop":0.253,"chat_open_repetition":0.687,"mtc":0.008,"ifeval_avg":0.270},"hf_card":{"avg8":67.35,"mmlu":47.22,"gsm8k":42.68}},
  "Epode Canto 3.30B MoE (24L d1536, 64 experts top-8, untied head). The only locally verified original Canto base. Full ev2 chat eval never finished (base_canto rc=-15, base_canto_rest rc=-15); no score.json.","verified"),
e("canto","intermediate","/opt/epode_runs/init/canto_base_ri.pt","ad84a5f283182c7d7baeddacaa710941a4ed6c383faae09eb150aa65d0189203","s1_canto run_config init_sha256; recomputed MATCH","canto_base",TC,{},{},
  "canto_tools.py init: im_end(100265) emb+head:=EOT; im_start(100264) emb:=role-word mean. Model tensors verified == HF base (sampled keys incl. emb/head rows <100000), != v4apo. cfg/rope/args metadata copied from canto_v4apo .pt (mode=base_release_main_4cc1e85_special_token_init). canto_base_ri_hf is the HF view of it.","verified"),
e("canto","intermediate",RU+"s1_canto_ri_lr2e-5/hf/model.safetensors",None,"state resume_slot_0.pt sha 52e82832... (receipt)","canto_base_ri",TC,ev("s1_canto_ri_lr2e-5",1),
  {C:{"natural_stop":0.777,"repetition":0.193,"mtc":0.625,"ifeval_avg":0.369,"gsm8k":0.477,"he+":0.372,"mbpp+":0.484}},"Data = s1_verse src repacked to cl100k. loglik killed (no MMLU).","receipt"),
e("canto","intermediate",RU+"s2_canto_lr1.5e-5/hf/model.safetensors",None,"state resume_slot_1.pt sha 25433210... (LATEST)","s1_canto_ri_lr2e-5",TC,ev("s2_canto_lr1.5e-5",1),
  {C:{"natural_stop":0.807,"repetition":0.17,"mtc":0.575,"ifeval_avg":0.49,"gsm8k":0.484,"he+":0.323}},"loglik killed (no MMLU).","receipt"),
e("canto","instruct",RU+"s3_canto_lr1e-5/hf/model.safetensors","1cf88ca828e69114ca1334b10f583254e88674af42679a5486186678683294ac","computed 2026-11-27; state LATEST resume_slot_1.pt sha 62a4b115807e3bee01542d479472a0d92c390ddd670ebfcac6c027d3754acb00","s2_canto_lr1.5e-5",TC,ev("s3_canto_lr1e-5",1,1,1),
  {C:{"natural_stop":0.82,"repetition":0.157,"mtc":0.575,"ifeval_avg":0.486,"multiif":0.369,"gsm8k":0.482,"math500":0.338,"he+":0.402,"mbpp+":0.463},L:{"avg8":0.683,"mmlu5":0.467},"p0_local_judge_v1":{"multichallenge":23.39,"wb_score":-14.84,"alpacaeval_lc":8.01,"arenahard":3.6,"mtbench":5.69,"simpleqa":1.7,"followbench_en_hsr":9.03}},
  "Current best Canto instruct. MMLU 0.467 vs base 0.473 (-0.6pt); mtc below s1 (0.625).","verified"),
e("canto","instruct (candidate, eval in progress)",RU+"apo_canto_s3_canto_lr1e-5/hf/model.safetensors","460d9168ee7cde26e710e375b69b0f6cbc6a954288ad5868cd0268a1f2c1664a","computed 2026-11-27","s3_canto_lr1e-5",TC,{},{},
  "APO-zero (9204 pairs, 576 steps). Eval pref_canto_s3d running: only chat_open/ifeval responses so far, no score. qp_canto currently training on top of it.","verified"),
e("canto","reasoning",RU+"reason_canto_lr1e-5/hf/model.safetensors","fe4e4f99f6d45726ade6574657ecf00c9f11bea26b720d2c75579084ba4b507c","computed 2026-11-27; state LATEST resume_slot_0.pt sha 93f40103...","s3_canto_lr1e-5 (resume_slot_1.pt 62a4b115...)",TC,{"gsm8k_responses":R+"reason_canto_lr1e-5/gsm8k.responses.jsonl"},
  {"ev2_reason_greedy_v1_min3584 (gsm8k only, recomputed in-memory, no score.json)":{"gsm8k_acc_post_think":0.4367,"natural_stop":0.7248,"truncated_at_budget":0.2752,"no_close_think":0.2729,"repetition":0.2578,"mean_tokens":1536.5}},
  "Only Canto reasoning ckpt. Eval stopped after gsm8k (math500 0 lines). 27.5% hit the budget (no natural stop); GSM8K 43.7% < s3_canto chat 48.2%. job comment says init S2 but INIT_RUN=s3_canto (verified s3).","verified"),
e("canto","intermediate (unevaluated)",RU+"mix_reason_canto__s3_canto_a0.6/model.safetensors",None,None,"0.6*reason_canto_lr1e-5 + 0.4*s3_canto_lr1e-5 (rows >=100257 from reason)",TC,{},{},"eval started (mix_reason_0.6.log) but no results","verified"),
e("canto","DANGER: chat model mislabeled base","/opt/epode_posttrain_upgrade_20261126/weights/canto/canto_v4apo_step_000039.pt","cd87cd4eea59ae0e882a4d150e71ca1de3b5ee58c3a777a85d0cd88ef6ec841b","STAGED_SOURCE.json receipt (not recomputed)","older Canto chat line /workspace/chat_canto_1123/runs/canto_v4apo (mode=chat_dpo, step 39)",TC,{},{},
  "Older (2026-11-23) APO'd Canto chat checkpoint. NOT a base. exports/canto_base_v1 (model.safetensors sha 864c1470..., HF_READY receipt) was exported from it despite its name and EXPORT_REPORT 'baseline_is_staged_original_checkpoint: true'; evaluations/canto_base_{fixed,onpolicy}_v1 measure this chat model, not the base.","verified (metadata)"),
]
json.dump(reg,open("$HOME/Desktop/Epode-Saga7B/audit/epode_pod_registry.json","w"),indent=1,ensure_ascii=False)
print(len(reg))
