import json
from pathlib import Path
import numpy as np
from scipy.stats import gmean

def geometric_std(data, ddof=1):
    """
    计算几何标准差 (Geometric Standard Deviation)
    
    参数:
        data: array-like, 正数数组
        ddof: int, 自由度调整 (默认1为样本几何标准差, 0为总体)
    
    返回:
        geo_std: 几何标准差
    """
    data = np.asarray(data)
    
    # 检查数据是否全为正数
    if np.any(data <= 0):
        raise ValueError("数据必须全部为正数")
    
    # 对数变换后求标准差
    log_std = np.std(np.log(data), ddof=ddof)
    
    # 几何标准差 = exp(对数标准差)
    geo_std = np.exp(log_std)
    
    return geo_std

if __name__ == '__main__':

    save_dir = './logs_branching/khalil_SC/SC-easy'                     # 109.16693819738515 4.577691667103987
    save_dir = './logs_branching/khalil_SC/SC-medium'                   # 3820.7975017374006 71.7989611377627

  
    
    save_dir = './logs_branching/khalil_CA/CA-very-easy'              # 70.50350274595738 1.5107793854670437
    save_dir = './logs_branching/khalil_CA/CA-easy'                   # 1092.6561762735425 11.951123351711715
    
    
    save_dir = './logs_branching/khalil_CFLP/CFLP-easy'             # 266.5212137396307 28.292178311388174
    save_dir = './logs_branching/khalil_CFLP/CFLP-medium'           # 474.90768935062465 83.89470042593413
   
    
    save_dir = './logs_branching/khalil_indset/indset'              # 81.75377343420287 6.262400882580762   
    save_dir = './logs_branching/khalil_indset/indset_mid'          # 2547.385314391894 89.07006632037678
   
    
    
    save_dir = './logs_branching/khalil_item/item'
    
    save_dir = './logs_branching/khalil_OTS/OTS-easy'
   
    save_dir = './logs_branching/khalil_NNV/NNV-easy'

    
    
    
    

    branching_rule_files = [str(f) for f in Path(save_dir).glob('branching_rule_*.json') ]
    scip_files = [str(f) for f in Path(save_dir).glob('scip_*.json') ]


    branching_rule_results = {
        "nnodes": [],
        "opt_time_wallclock": [],
        "primaldualintegral": [],
        "dual_integral": [],
        "gap": [],
        "inference_time": [],
    }
    for file in branching_rule_files:
        with open(file, 'r') as f:
            result = json.load(f)['result']
        
        branching_rule_results['nnodes'].append(result['nnodes'])
        branching_rule_results['opt_time_wallclock'].append(result['opt_time_wallclock'])
        branching_rule_results['primaldualintegral'].append(result['primaldualintegral'])
        # branching_rule_results['dual_integral'].append(result['dual_integral'])
        branching_rule_results['gap'].append(result['gap'])
        if 'inference_time' in result:
            branching_rule_results['inference_time'].append(result['inference_time']) 


    scip_results = {
        "nnodes": [],
        "opt_time_wallclock": [],
        "primaldualintegral": [],
        "dual_integral": [],
        "gap": [],
    }
    
    for file in scip_files:
        with open(file, 'r') as f:
            result = json.load(f)['result']
        
        scip_results['nnodes'].append(result['nnodes'])
        scip_results['opt_time_wallclock'].append(result['opt_time_wallclock'])
        scip_results['primaldualintegral'].append(result['primaldualintegral'])
        # scip_results['dual_integral'].append(result['dual_integral'])
        scip_results['gap'].append(result['gap'])


    print("Branching rule results:")
    print(f"{len(branching_rule_results['nnodes'])} instances")
    print("nnodes: ", gmean([n if n!= 0 else 1 for n in branching_rule_results['nnodes']]))
    print("nnodes 1-shift: ", gmean([x+1 for x in branching_rule_results['nnodes']]) - 1)
    print("opt_time_wallclock: ", gmean(branching_rule_results['opt_time_wallclock']))
    print(f"Primal Dual Integral: {gmean(branching_rule_results['primaldualintegral'])}")
    # print(f"Dual Integral: {gmean([x+1 for x in branching_rule_results['dual_integral']]) - 1} ")
    print(f"Gap: {gmean([x+1 for x in branching_rule_results['gap']]) - 1}")
    print("nnodes geometric std: ", geometric_std([
        n if n!= 0 else 1 for n in branching_rule_results['nnodes']
    ]))
    print("opt_time_wallclock geometric std: ", geometric_std(branching_rule_results['opt_time_wallclock']))
    if 'inference_time' in branching_rule_results:
        print("Inference time: ", gmean([x + 1 for x in branching_rule_results['inference_time']])-1)
        # print("Inference time: ", gmean([x for x in branching_rule_results['inference_time'] if x!=0]))


    # print("SCIP results:")
    # print("nnodes: ", gmean([n if n!=0 else 1 for n in scip_results['nnodes']]))
    # print("nnodes 1-shift: ", gmean([x+1 for x in scip_results['nnodes']]) - 1)
    # print("opt_time_wallclock: ", gmean(scip_results['opt_time_wallclock']))
    # print(f"Primal Dual Integral: {gmean(scip_results['primaldualintegral'])}")
    # # print(f"Dual Integral: {gmean([x+1 for x in scip_results['dual_integral']]) - 1}")
    # print(f"Gap: {gmean([x+1 for x in scip_results['gap']]) - 1}")

