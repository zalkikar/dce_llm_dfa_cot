# dce_llm_dfa_cot

Commands on larkspur server at CSU, from `/s/larkspur/b/$USER/dce_llm_dfa_cot`. `./run_larkspur.sh <gpu|none> <cmd>` runs a command in the container; `VLLM=1` selects the vLLM image.

## 1. Data

The two datasets: `data/synthetic_d01234_all_r1_256.jsonl` (1 dead region) and `data/synthetic_grid3_r23_256.jsonl` (2-3 dead regions). The second was made with:

```bash
./run_larkspur.sh none python -m deadcode.generator --d 1 2 3 4 --N 16 32 64 128 --block 2 3 \
  --samples 256 --seed 300019 --output data/synthetic_grid3_r23_256_raw.jsonl
python3 -c "
import json
with open('data/synthetic_grid3_r23_256.jsonl', 'w') as out:
    for l in open('data/synthetic_grid3_r23_256_raw.jsonl'):
        p = json.loads(l)['params']
        if (p['d'], p['N'], p['n_regions']) != (4, 16, 3): out.write(l)
"
md5sum data/synthetic_grid3_r23_256.jsonl
```

## 2. Generations (Qwen3-8B, thinking on, greedy, 6 GPUs)

```bash
M=Qwen/Qwen3-8B
for NAME in all:data/synthetic_d01234_all_r1_256.jsonl grid3:data/synthetic_grid3_r23_256.jsonl; do
  TAG=${NAME%%:*}; D=${NAME#*:}
  for S in 0 1 2 3 4 5; do
    VLLM=1 nohup ./run_larkspur.sh $S python3 run_model.py --backend vllm --model $M --data $D --temperature 0 \
      --if-false-prompt --num-shards 6 --shard $S --vllm-chunk 256 \
      --output results/qwen3-8b_greedy_${TAG}_shard$S.jsonl --resume < /dev/null > logs/${TAG}_shard$S.log 2>&1 &
    sleep 2
  done
  wait
  python3 -c "
import json, glob
seen = {}
for f in sorted(glob.glob('results/qwen3-8b_greedy_${TAG}_shard*.jsonl')):
    for l in open(f): seen.setdefault(json.loads(l)['id'], l)
open('results/qwen3-8b_greedy_${TAG}.jsonl', 'w').writelines(seen.values()); print(len(seen))"   # 7680 / 7936
done
```

## 3. Optimal reasoning length L* (all generations combined)

```bash
DATA="data/synthetic_d01234_all_r1_256.jsonl data/synthetic_grid3_r23_256.jsonl"
RES="results/qwen3-8b_greedy_all.jsonl results/qwen3-8b_greedy_grid3.jsonl"
cat $DATA > data/combined_all.jsonl
cat $RES > results/qwen3-8b_greedy_combined.jsonl
L="--lstar-method paper --bins 5"

./run_larkspur.sh none python -u combined_analysis.py --data $DATA --results $RES --out analysis/combined/by_regions_bootstrap --bootstrap 1000
./run_larkspur.sh none python -u combined_analysis.py --data $DATA --results $RES --out analysis/combined/by_regions_no_d0_bootstrap --skip-d 0 --bootstrap 1000

C="--data data/combined_all.jsonl --results results/qwen3-8b_greedy_combined.jsonl"
./run_larkspur.sh none python -u analyze_optim_rl.py $C $L --doable-floor 0 --bootstrap 1000 --out analysis/combined/by_dN/lstar_bootstrap
./run_larkspur.sh none python -u predict_lstar.py $C $L --out analysis/combined/by_dN/predict
./run_larkspur.sh none python -u predict_lstar.py $C $L --features n_state_changes --out analysis/combined/by_dN/predict_state_changes
./run_larkspur.sh none python -u bucket_sensitivity.py $C --out analysis/combined/by_dN/bucket_sensitivity.csv
```

## 4. Probes for the DFA state

```bash
M=Qwen/Qwen3-8B
./run_larkspur.sh 0 python -u extract_activations.py --model $M --data data/synthetic_d01234_all_r1_256.jsonl \
  --if-false-prompt --max-per-cell 64 --out activations
python3 -c "
import json, collections
seen = collections.Counter()
with open('data/grid3_probe_sample.jsonl', 'w') as out:
    for l in open('data/synthetic_grid3_r23_256.jsonl'):
        p = json.loads(l)['params']; k = (p['d'], p['N'], p['n_regions'])
        seen[k] += 1
        if seen[k] <= 64: out.write(l)"
./run_larkspur.sh 0 python -u extract_activations.py --model $M --data data/grid3_probe_sample.jsonl --if-false-prompt --out activations_grid3
mkdir -p activations_combined
ln -sf "$PWD"/activations/*.npz "$PWD"/activations_grid3/*.npz activations_combined/

for G in 0 1 2 3 4 5; do
  nohup ./run_larkspur.sh $G python -u probe.py --activations activations_combined --backend torch --layers $(seq $G 6 36) \
    --out analysis/probe_combined_g$G < /dev/null > logs/probe_combined_g$G.log 2>&1 &
done; wait
for G in 0 1 2 3 4 5; do
  nohup ./run_larkspur.sh $G python -u probe.py --activations activations_combined --backend torch --heads --skip-hidden \
    --head-layers $(seq $G 6 35) --out analysis/probe_combined_heads_g$G < /dev/null > logs/probe_combined_heads_g$G.log 2>&1 &
done; wait
./run_larkspur.sh none python -u merge_probes.py --inputs analysis/probe_combined_g* analysis/probe_combined_heads_g* \
  --out analysis/probe_combined
```