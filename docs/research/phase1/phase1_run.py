"""Phase 1: train train_multi_etf with seeds 0-9 in parallel (one torch thread each)."""
import concurrent.futures, os, sys
from evaluation.compare import train
out = sys.argv[1]
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
    jobs = [pool.submit(train, "train_multi_etf", [], s, os.path.join(out, f"seed_{s}"), 1) for s in range(10)]
    for job in concurrent.futures.as_completed(jobs):
        job.result()
print("done")
