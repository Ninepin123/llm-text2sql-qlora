# Results: local-qwen2.5-1.5b

- Model: `Qwen/Qwen2.5-1.5B-Instruct` (QLoRA adapter `outputs/local-qwen2.5-1.5b/adapter`)
- Test set: 500 examples from `data/processed/local-qwen2.5-1.5b/test.jsonl`

## Metrics

| Metric | base | fine-tuned | Δ |
|---|---|---|---|
| Exact match | 0.334 | 0.716 | +0.382 |
| Executable | 0.954 | 0.974 | +0.020 |
| Execution accuracy | 0.483 | 0.820 | +0.337 |

![metrics comparison](metrics_comparison.png)

## Training summary

- Runtime: 1349.6 s, peak GPU memory: 3190.2 MB
- Trainable parameters: 18,464,768 (2.0356%)
- LoRA: r=16, alpha=32, dropout=0.05; lr=0.0002, epochs=1, max_steps=-1
- Final train loss: 0.04339352548122406, final eval loss: 0.04224836453795433

![loss curve](loss_curve.png)

## Examples the fine-tuned model fixed

**1. Tell me the constructor for david coulthard**

- gold: `SELECT constructor FROM table_name_10 WHERE driver = "david coulthard"`
- base: `SELECT DISTINCT constructor FROM table_name_10 WHERE driver = "david coulthard"`
- fine-tuned: `SELECT constructor FROM table_name_10 WHERE driver = "david coulthard"`

**2. Who won Silverstone in a round after 10?**

- gold: `SELECT name FROM table_name_90 WHERE round > 10 AND circuit = "silverstone"`
- base: `SELECT name FROM table_name_90 WHERE round > '10' AND circuit = 'Silverstone'`
- fine-tuned: `SELECT name FROM table_name_90 WHERE round > 10 AND circuit = "silverstone"`

**3. What residence hall has the vermin mascot?**

- gold: `SELECT residence_hall FROM table_15873547_1 WHERE mascot = "Vermin"`
- base: `SELECT residence_hall FROM table_15873547_1 WHERE mascot = 'vermin'`
- fine-tuned: `SELECT residence_hall FROM table_15873547_1 WHERE mascot = "Vermin"`

**4. What is the highest round where a back named Ed Cody can be found?**

- gold: `SELECT MAX(round) FROM table_name_53 WHERE position = "back" AND player = "ed cody"`
- base: `SELECT MAX(round) FROM table_name_53 WHERE position = 'back' AND player = 'Ed Cody'`
- fine-tuned: `SELECT MAX(round) FROM table_name_53 WHERE position = "back" AND player = "ed cody"`

**5. Which Score has Opponents of valencia, and a Year of 2011–12?**

- gold: `SELECT score FROM table_name_21 WHERE opponents = "valencia" AND year = "2011–12"`
- base: `SELECT score FROM table_name_21 WHERE opponents = 'valencia' AND year = '2011-12'`
- fine-tuned: `SELECT score FROM table_name_21 WHERE opponents = "valencia" AND year = "2011–12"`

