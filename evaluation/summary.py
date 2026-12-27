import os
import sys
from pathlib import Path
from statistics import fmean

import mteb
from mteb.load_results import TaskResult

path = sys.argv[1]
results_list = os.listdir(path)
benchmark = "MTEB(Multilingual, v2)"
if len(sys.argv) > 2:
    benchmark = sys.argv[2]
results = {}
def get_tasks(names: list[str] | None, languages: list[str] | None = None, benchmark: str | None = None):
    if benchmark:
        tasks = mteb.get_benchmark(benchmark).tasks
    else:
        tasks = mteb.get_tasks(languages=languages, tasks=names)

    return tasks

tasks = get_tasks(names=None, languages=None, benchmark=benchmark)
names = [t.metadata.name for t in tasks]
tasks = {name: task for name, task in zip(names, tasks)}

split_tasks = {}
for task in results_list:
    name = Path(task).stem
    if not task.endswith(".json") or name not in tasks:
        continue
    # A result file can cover several splits and languages across benchmarks.
    result = TaskResult.from_disk(Path(path) / task)
    selected = result.validate_and_filter_scores(task=tasks[name])
    if not any(selected.scores.values()):
        continue
    task_type = tasks[name].metadata.type
    score = selected.get_score_fast()
    results[name] = score
    if task_type not in split_tasks:
        split_tasks[task_type] = []
    split_tasks[task_type].append(score)

missed_tasks = [name for name in names if name not in results]
print('missed tasks', missed_tasks)
if not results:
    sys.exit(f"No matching task scores for {benchmark} in {path}")
final_scores = fmean(results.values()) * 100
print('final score', len(results), final_scores)
scores = []
for task_type, task_scores in split_tasks.items():
    score = fmean(task_scores)
    print(task_type, len(task_scores), score)
    scores.append(score)
print('Mean(Type)', fmean(scores))
for name, score in results.items():
    print(name, round(score * 100, 2))
