# Ablation freeze (Telemetry S1 revision ablations, post-hoc deviation, Appendix L)

Frozen on 2026-12-15, after the dev ablation run finished (12/12 model x seed, rc=0, 15:11:37 UTC = 7:11 AM PT)
and before any test-arm generation (anchors or ablations) on the post-hoc rebuilt test windows.
Protocol agreed by the authors (lead): freeze configs, prompts, runner and scorer on dev first; then regenerate
test anchors (table_cite, free_text; 4 models x 3 seeds) and compare with published v0.6.3 within CIs;
if they match, run each test ablation once (table_nocite, free_loc). Ablations are compared only with the
regenerated anchors, never with the published Table 1.

## File naming
On the GPU server the arms runner is code/run_ablation_arms.py; in this repo it is ablations/run_ablation.py.
On the GPU server the dev runner is code/run_ablation.py; in this repo it is ablations/run_ablation_dev.py.

## Runners and chains (sha256)
    d34e5f411c333c0478c930afede55ac15f8648395e03ef30c7de967febf5374c  run_ablation.py
    7e54480ef1c2596d3db345c97d07019a00280ef819056728e47ea80f43a347c8  run_ablation_dev.py
    93fe4c7e2fb48f8886130f3059efc3d9483762518fd8233faf65e28748452f9e  dev_chain.sh
    01bfc5e92ed89894f146e1f082777808b8d346687b71f0558818325fcfd856de  test_chain.sh
    13c25b416a7290533653a48304b41f8d07cad953c7834b8ee69874bcca1307fe  smoke.sh
    651917eac296cae2bb87ddd1c3c76e7c184d6f771b466f4ca07316c3be9ea85b  aggregate_ablation.py
    fcd34882994bd171d8e5b7ce4c70c12dc4fcfbe2674b70144d113c0c0ed74d66  compare_anchors.py
    4be4c6479aaa905d9383e78264a6fb72aefdb509ac0869395cff4d4617d9351b  build_test_windows_posthoc.py
    33639a7d457c997c08279cb1d24a89d19877c664c4470bd7406adb575753c7ad  kill_test_ref/STRICT_SCORER_SPEC.md
    5e9ce79102189d8accd135c784b5050a6e20830447e2304cb90f4e48fe7a6cf0  kill_test_ref/strict_scorer_6db6842.py
    6241d334ca635a6e9cb3e2514cc7e23325e45b595d0e795d5a38d54741a6a89b  kill_test_ref/strict_scorer_frozen_18704cf.py

## Scorer (frozen official scorer, unchanged; identical on the GPU server work/src and in this repo at 5a4b456)
    9cefff4f3fdf499318e4a6311ae4c8cd0d6857e935ba5741f4df49888ff47793  code/src/clustered_score.py
    245e2f8d476b6de45ac923e2d07b74204262907bd89915b2905c3fdbf18e86a4  code/src/indep_score.py
    6b61dd8333f68e03201f1b562764c9dc6167c8364710760f931292c476a8f642  code/src/metrics.py
    8f4f156ffa1b1d0b5887dcae7e7cffa288cffe01e7802eb36870227dcd94fb1c  code/src/verifier.py
    b334047a55f3eaac8132a1bfbb5e768014f5a6a159b1d514ac2a0ce88710a473  code/src/ablations.py
    30e1a64772eb7c8d65c93736c71e9e3a9b0fee7db6c7d50025d84a02ddfe8f9a  code/src/llm_claims.py (prompt builder)
Strict scorer reference copies (kill-test branch 6db6842 / 18704cf) are in ablations/kill_test_ref/.

## Configs (sha256; copies in ablations/configs/)
    ae2b7ebf57c434be376b74458c0d09ef793b55cfed7b322bc5490ecc0f9a2bbf  abl_dev_config.yaml
    34fe5a22d53c90a25a55bc7af264d95b78ec26b205242e7a36d4014a63e8cc1b  abl_test_config.yaml
    d2e8db163b85bdf71d0c9212617887753b9e17784adb6414c3b6e27e3410f613  devcheck_lora_v2_retrain.yaml
    d3174e7c355c060d07df8fd2fd21460581c25f01aba43763b9a2633d77dfe9ab  posthoc_test_windows_config.yaml
    6cafd31ee3818ee70b96c843dc3795e1683bb602cb976e3ceb3712d9fc658f7b  test_lora.yaml
    2e61213f47a743311d96f0a7473142864a9521c9245b07c6cb22f0a9ee8414c6  test_prompted.yaml

## Prompts and evidence (sha256; content NOT committed: derived from the paper's data)
    853004085e66b01c1540755f13e7f388cddd5f6644114e27d6231d4912f396a2  runs/abl_dev/prompts_full.jsonl
    c30cbd4d017cd9ebaa21cb7e426351d7fbc77270ed622496d784ecc6cdb0464e  runs/abl_dev/prompts_index.json
    ffca9f6868e802455d1bcf3056a87c7eecfb0ee12f5b8a97d70dd3cf14fc8429  runs/abl_dev/evidence_tables.json
    918c7e8af8ab347c979cff1b8609d4afad2fcce8a0b5c544f8b579bcf2ea2072  runs/abl_test/prompts_full.jsonl
    d7b103f3f472612e5cab31fb1bc6d1b8794d79e50d4506b6478e096aa5f2ab73  runs/abl_test/prompts_index.json
    bbc0a3efbe522771acfd9c8d5c4d7fedbda531f65ab2be46a50c74441ce2d904  runs/abl_test/prompts_index_anchors.json
    ce02fb31e9b1f3a130a75d08cf258647eaf8d17e69f758b3443731774a225664  runs/abl_test/prompts_index_ablations.json
    3312497d19e8cab1ea3465a585f9181bcca56214ca4c8279c23fabc45e2c08ef  runs/abl_test/evidence_tables.json

## Post-hoc test windows (POSTHOC_NOT_LOCKED_TEST; not committed)
    eaabef93826e8d6d3bf42f26c230914b5988f10de31c9365a8b0341bc936d2a8  runs/20261215_posthoc_test_windows/w/windows.pkl

## Dev result
Dev aggregate: runs/abl_dev/ablation_agg.md on the GPU server, sha256
    969fbd1516f6c685a8f4047e2dbc4d5832bc9c822a490f46660740730a96e49a
(results not committed).
