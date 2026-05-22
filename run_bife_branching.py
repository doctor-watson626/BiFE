import sys

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.optimization.branching.evaluation import BranchingEvaluation
from llm4ad.task.optimization.branching.evaluation_hf import BranchingEvaluationHF
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.tools.profiler import ProfilerBase
from llm4ad.method.bife import BiFE, EoHProfiler

import time
import os

def main(args):
    
    start_time = time.time()

    
    llm = HttpsApi(host='your-api-host',  # your host endpoint, e.g., 'api.openai.com'
                   key='your-api-key',  # your key, e.g., 'sk-abcdefghijklmn'
                   model='your-model-name',  # your llm, e.g., 'gpt-3.5-turbo'
                   timeout=60,
                   )

    task = BranchingEvaluation(
        samples_paths=[args.samples_path],
        max_samples_num=1000
        # max_samples_num=50000
    )

    method = BiFE(llm=llm,
                 profiler=EoHProfiler(log_dir=args.logs_path, log_style='complex'),
                 evaluation=task,
                 
                 max_sample_nums=100,
                 max_generations=None,
                 pop_size=8,
                 num_samplers=1,
                 num_evaluators=1,
                 
                 use_bayesian_optimization=False,
                 use_bifidelity=args.use_bifidelity,
                 bifidelity_instances_path=args.instances_path,
                 bifidelity_eva_criteria=args.eva_criteria,
                 bifidelity_time_limit=args.bifidelity_time_limit,
                 bifidelity_num_workers=args.bifidelity_num_workers,
                 
                 
                 )

    method.run()
    
    end_time = time.time()
    print('EoH finished')
    print("--- %s seconds ---" % (end_time - start_time))
    
    run_log_path = method._profiler._log_dir + '/run_log.txt'  # 记录运行日志
    file_mode = 'a' if os.path.isfile(run_log_path) else 'w'

    # 以追加或写入模式打开文件
    with open(run_log_path, file_mode, encoding='utf-8') as f:
        # 写入时间信息
        f.write(f"Run finished at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}\n")
        f.write(f"Execution time: {end_time - start_time:.2f} seconds\n")
        f.write("-" * 40 + "\n")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples_path', type=str, default='./samples/SC', help='Path to the samples directory')
    parser.add_argument('--instances_path', type=str, default='/data/D-MIPLIB-instances/SC-easy/validation', help='Path to the samples directory')
    parser.add_argument('--use_bifidelity', action='store_true', help='Whether to use bifidelity or not')
    parser.add_argument('--eva_criteria', type=str, default='opt_time_wallclock', help='criteria')
    parser.add_argument('--bifidelity_time_limit', type=float, default=60.0, help='bifidality time limit')
    parser.add_argument('--bifidelity_num_workers', type=int, default=16, help='bifidality time limit')
    parser.add_argument('--logs_path', type=str, default='logs_branching', help='Path to the logs directory')

    
    args = parser.parse_args()    

    main(args)
    
