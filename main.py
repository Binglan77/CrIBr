import itertools
import multiprocessing
import numpy as np
import os
from utils.coarse import SpinChainCoarse
from utils.optimize import SpinChainOptimizer

H = np.round(np.linspace(-4, 4, 81), 3)

save_dir_coarse = os.path.join(os.getcwd(), 'Coarse_result')
os.makedirs(save_dir_coarse, exist_ok=True)
save_dir_optimize = os.path.join(os.getcwd(), 'Optimize_result')
os.makedirs(save_dir_optimize, exist_ok=True)

def cal_for_params(params):
    AF, Kaf, Kaf_p, F, Kf, Kf_p, Int, Dmi = params

    print('params:', params, '===== Croase_cal begin:')
    SC_coarse = SpinChainCoarse(AF, Kaf, Kaf_p, F, Kf, Kf_p, Int, Dmi, H, save_dir_coarse)
    SC_coarse.calculate_paths()
    print('Croase_cal is finished =========================')

    print('\n ********************** optimize begin')
    SC_optimizer = SpinChainOptimizer(AF, Kaf, Kaf_p, F, Kf, Kf_p, Int, Dmi, save_dir_coarse, save_dir_optimize)
    optimized_rul = SC_optimizer.optimize()
    print('params:', params, '===== optimize is finished \n')

    print('Loopppppppppp------------')
    SC_optimizer.loop_process(optimized_rul)
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@ \n')

AF = [1]
Kaf = [0.8]
Kaf_p = [0.2]

F = [-0.6]
Kf = [-0.3]
Kf_p = [0.36]

Int = [-0.5]
Dmi = [-0.4]

if __name__ == '__main__':

    param_list = list(itertools.product(AF, Kaf, Kaf_p, F, Kf, Kf_p, Int, Dmi))
    print(param_list)
    with multiprocessing.Pool(processes=16) as pool:
        pool.map(cal_for_params, param_list)


