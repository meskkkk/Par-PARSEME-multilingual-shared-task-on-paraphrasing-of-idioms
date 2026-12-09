# Model 3: RAG + best-pick (outputs)

For every sentence, two LLMs write 17 rewrites each with the best RAG prompt (C6):
Qwen3-8B-AWQ (C6 answer + 16 samples) and Qwen2.5-Omni-7B (C6-Omni-P1 answer + 16 samples).
A filter removes candidates that still contain the idiom (encoder finder marks) or are broken
(foreign script, added note, more than twice as long as the source). A scorer trained on the
organisers' human ratings (mDeBERTa-v3-base, out-of-fold, French excluded) picks the best one.

## Results (official masked BERTScore, 1,601 training sentences, 5 folds, seeds 13 / 42 / 2027)

| System | Score |
|---|---|
| Organisers' baseline (gpt-oss-120b) | 70.69 |
| C6, single answer (Qwen3-8B RAG) | 69.47 ± 0.12 |
| Qwen 17 candidates, filter + scorer | 71.43 ± 0.10 |
| **Model 3 final: Qwen 17 + Omni 17, filter + scorer** | **74.40 ± 0.27** (74.21 / 74.29 / 74.71) |
| Oracle (uses gold, upper bound only) | 83.21 ± 0.25 |

The scorer beats every simple pick rule (first, closest, MBR) in every pool, on every seed.
Full tables: `pick/summary/`.

## Folders

| Folder | Content | Made by |
|---|---|---|
| `final/seed*/` | Final answers of Model 3 per language (`test.system.json`) and the official `scores.json` | m3_nb3_all_seeds |
| `pick/summary/` | Mean ± std over the 3 seeds: `main_results.csv`, `per_language.csv`, `paired_gains.csv`, `pool_size.csv`, `final_choice.json` | m3_nb3_all_seeds |
| `pick/seed*/` | Per seed: official score of every rule and pool (`official_K16.csv`), the answer picked by every rule for every sentence (`picks_K16.csv`), `run_info.json` | m3_nb3_all_seeds |
| `scorer/scorer_human_marks_v4/seed13/` | Scorer agreement with the human ratings (`metrics.json`, `per_language.csv`, ...) and out-of-fold scores | m3_nb1_scorer_human_ratings |
| `candidates/*/seed*/` | Generation settings of every candidate run (`run_config.json`) | m3_nb2_candidates_c6, m3_nb2_candidates_omni |
| `error_analysis/` | Pick sources, wins and losses against C6, why idioms are left, finder and oracle analysis, examples | m3_nb5_error_analysis |

Not in the repo (too large):
- The 5 scorer models (about 1 GB each): recreated by `notebooks/m3/m3-nb1-scorer-human-ratings.ipynb` (about 18 minutes on Kaggle).
- The candidate files `candidates.jsonl` (about 6 MB per seed and model): in the private Kaggle dataset `m3-candidates`, or recreated by the two candidates notebooks.
- The organisers' gold files `test.json` (excluded by `.gitignore`).

## How to reproduce (Kaggle, GPU T4 x2)

1. `m3-nb1-scorer-human-ratings`: trains the scorer (about 18 min).
2. `m3-nb2-candidates-c6` and `m3-nb2-candidates-omni`: one run per seed (`SEED = 13`, `42`, `2027`); about 3 h (Qwen) and 1.4 h (Omni) per seed.
3. `m3-nb3-all-seeds`: inputs = the candidates (dataset `m3-candidates`), notebook 1, and the project data; about 3 to 4 h.
4. `m3-nb5-error-analysis`: input = notebook 3; CPU only, a few minutes.

All notebooks clone this repo and use the shared code in `src/shared/` and Model 2's outputs in `outputs/rag/`.
