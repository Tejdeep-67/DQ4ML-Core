import json
import os
from dataset_profiler import DatasetProfiler

def run_test():
    csv_path = 'sample.csv'
    
    print("Loading dataset...")
    df = DatasetProfiler.load_csv(csv_path)
    
    print("Profiling dataset with target='target'...")
    profile_result = DatasetProfiler.profile(df, target_col='target')
    
    print("\nProfile Result:")
    print(json.dumps(profile_result, indent=2))

if __name__ == '__main__':
    run_test()
