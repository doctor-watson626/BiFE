import json
import math
import os
from pathlib import Path


save_path_type = 'khalil_SC'
json_path = 'logs_branching/20260425_215334/samples/samples_1~200.json'



with open(json_path) as f:    
    samples = json.load(f)


    # valid_samples = [s for s in samples if isinstance(s['score'], float) and not math.isnan(s['score'])]
    # # 排序
    # sorted_valid_samples = sorted(valid_samples, key=lambda x: x['score'], reverse=True)      
    # code = sorted_valid_samples[0]['program'] 
    # if code == '':
    #     code = sorted_valid_samples[0]['function'] 
    # best_score = sorted_valid_samples[0]['score']
    # print(best_score)
    

    valid_samples = [s for s in samples if isinstance(s['hf_score'], float) and not math.isnan(s['hf_score'])]
    sorted_valid_samples = sorted(valid_samples, key=lambda x: x['hf_score'], reverse=True)      
    code = sorted_valid_samples[0]['program']
    best_score = sorted_valid_samples[0]['hf_score']
    print(best_score)
    


    print(code)
    

# 创建文件夹
if not os.path.exists(f'{Path(json_path).parts[0]}/{save_path_type}'):
    os.makedirs(f'{Path(json_path).parts[0]}/{save_path_type}')

with open(f'{Path(json_path).parts[0]}/{save_path_type}/branching_rule.py', 'w', encoding='utf-8') as file:
    file.write(f'# {json_path} score: {best_score}\n')
    file.write(f'import numpy as np\n')
    file.write(f'import math\n')
    file.write(code)
