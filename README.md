# hidden-state-divergence-pilot

A small pilot that asks whether hidden-state divergence between a failed solution and successful ones shows where the failed solution stopped being recoverable. On Qwen3-1.7B and GSM8K it does not do better than picking a fixed position in the solution.

I wanted to know if this could replace Monte Carlo search when picking the reset point for a reset-and-resample RL method. The short answer for this setup is no. Details are in `paper.pdf` (source in `paper.tex`).

## Result

- Wrong solutions are further from right ones than right ones are from each other (AUC 0.70 to 0.745, holds when matching on length).
- Divergence adds only a little over plain position when predicting where success is lost (primary variant p = 0.066).
- As a pit locator it beats a random step but not a fixed position in the trace.

200 problems, 8 samples each, 196 failed rollouts labeled, 76 with a clear pit. One model, one dataset, one run, so treat it as a pilot.

## Run it

Needs a CUDA GPU with about 16 GB (I used an RTX 5060 Ti under WSL).

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers datasets accelerate numpy

python pilot.py selftest        # no GPU, checks the analysis on synthetic data
python pilot.py all --min_step_chars 250 --tag _c250 --mc_samples 8 --max_failed 200
```

`all` runs generation, hidden-state extraction, the Monte Carlo labels and the analysis, and caches each stage in `out/`, so an interrupted run picks up where it stopped. Rough time on my card was a few hours. Use `--bs` to lower the batch size if you run out of memory, and `python pilot.py --help` for the rest.

## Files

- `pilot.py` : the whole pipeline
- `paper.tex`, `paper.pdf`, `fig_*.pdf` : the writeup and its figures
- `report_c250.json` : the numbers behind the writeup

## Limits

- One model, one dataset, one seed.
- Cosine distance on averaged step vectors at a single layer, not a Wasserstein distance.
- Step length, smoothing and the pit threshold were set after seeing noise in an earlier run.
- The best-fixed-position baseline is tuned on the same labels, so it flatters the baseline.
- Not compared against verbal self-localization or full Monte Carlo reset, and no training run.

## Notes

This builds on SHEAR (arXiv:2604.23318), SRPO/RRPO (arXiv:2605.25507) and the hidden-state probe study in arXiv:2610.22046. The paper has the full references and how this pilot differs from each.
Analysis code was written with help from Claude.

## License

MIT license.
