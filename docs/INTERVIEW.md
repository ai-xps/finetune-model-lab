# Interview notes

Each answer ends with evidence status: **shown in this repo** / **implemented, not run on this machine** / **specified contrast**.

## SFT versus preference optimisation

SFT maximises likelihood of gold decision records. DPO pushes chosen over rejected
pairs without a separate reward model. This lab’s headline is SFT LoRA; DPO is a
short TRL contrast on MPS after validation selection.  
**shown in this repo**: `docs/PROTOCOL.md`, `src/ftlab/train/trl_backend.py`.  
**shown in this repo**: full TRL DPO run `trl-dpo-r8-lr1e-5` scored on validation
(`artifacts/eval_trl-dpo-r8-lr1e-5_valid.json`); selection **0.000** vs SFT **0.500**, so
test-set model stays SFT.

## LoRA rank

Rank controls adapter capacity. We pre-register ranks **8** and **16** at fixed
`lr=1e-5`, pick on validation. Higher rank is not always better (overfit / forgetting).  
**shown in this repo**: `configs/experiment.yaml`, selection in `src/ftlab/eval/select.py`.

## Quantisation

MLX 4-bit QLoRA is measured locally. bitsandbytes NF4 needs CUDA — containerised,
refused on Darwin. Fair compare holds rank and learning rate fixed.  
**shown in this repo**: MLX 4-bit cell; `deploy/Dockerfile.cuda`; image build log; `ftlab cloud-run`.  
**implemented, not run on this machine**: CUDA NF4 **metrics** (Docker Desktop on Apple Silicon has no NVIDIA GPU; image builds, `docker run --gpus all` refuses).

## Catastrophic forgetting

Adapters can hurt unrelated skills. We score a frozen non-policy probe before and
after the selected adapter.  
**shown in this repo**: `data/processed/forgetting_probe.jsonl`, scoring helper in
`src/ftlab/eval/score.py`.

## Data contamination

Training text overlapping evaluation (or pretraining) inflates scores. Families never
cross splits; few-shot demos cannot use valid/test ids; passages are original.  
**shown in this repo**: `tests/test_data.py`, `tests/test_eval.py`, `docs/DATA_CARD.md`.

## Evaluation leakage

Choosing hyperparameters on the test set biases the report. Validation selects;
test once; selection raises on test labels.  
**shown in this repo**: ADR 0002, `tests/test_eval.py::test_selection_refuses_test_split`.

## Checkpoints and model selection

Save during training; score checkpoints / runs on validation selection score
`policy_exact - 2 * harmful_answer_rate`; promote one artifact to test.  
**shown in this repo**: `docs/PROTOCOL.md`, `ftlab select`.

## Fine-tuning versus RAG

RAG for changing facts; fine-tune for stable policy. Sibling retrieval repo owns
facts; this repo owns behaviour.  
**shown in this repo**: ADR 0001, `docs/LINKS.md`.
