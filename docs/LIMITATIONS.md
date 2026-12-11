# Limitations

1. **Synthetic small-n.** Headline metrics use ~160 test rows. The benchmark leads
   with a Wilson interval, not a bare accuracy.
2. **One 1.5B model.** Results do not transfer to 7B/70B or to other families without
   a new protocol section.
3. **MLX headline numbers.** CUDA NF4 is implemented and containerised; metrics stay
   blank until a GPU run exists. Do not invent them.
4. **Behaviour ≠ clinical safety.** A LoRA that abstains on clinical prompts is not a
   substitute for a deterministic demo gate or clinical validation.
5. **Contamination.** We cannot prove the base model never saw similar prose. We can
   show the task text was authored here and is not a public benchmark copy.
6. **Catastrophic forgetting probe is thin.** Eight original prompts; directional only.
7. **DPO is a contrast.** Official `mlx-lm` has no DPO; TRL DPO on MPS may not beat SFT.
8. **Few-shot may win.** If it does on validation selection score, fine-tuning was not
   justified for this task — report that honestly.
