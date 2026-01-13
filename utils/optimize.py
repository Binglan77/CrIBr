import numpy as np
from scipy.optimize import brentq, minimize
import time

class SpinChainOptimizer:
    def __init__(self, af, kaf, kaf_p, f, kf, kf_p, int, dmi, load_coarse_dir=None, save_dir = None):
        self.AF = af
        self.Kaf = kaf
        self.Kaf_p = kaf_p

        self.F = f
        self.Kf = kf
        self.Kf_p = kf_p

        self.Int = int
        self.D = dmi

        self.filename = f"Coarse_Kaf{self.Kaf}_Kaf_p{self.Kaf_p}_F{self.F}_Kf{self.Kf}_Kf_p{self.Kf_p}_Int{self.Int}_D{self.D}.npy"
        self.PATH = np.load(f"{load_coarse_dir}/{self.filename}", allow_pickle=True).item()

        self.H = list(self.PATH.keys())
        self.save_dir = save_dir

    def spin_chain_energy(self, p, hh):
        en_af = self.AF * sum(np.cos(p[i] - p[i + 1]) for i in range(3))
        en_Kaf_p = self.Kaf_p * sum(np.cos(p[i]) * np.cos(p[i + 1]) for i in range(3))
        en_Kaf = self.Kaf * sum(np.cos(p[i]) ** 2 for i in range(4))

        en_f = self.F * np.cos(p[4] - p[5])
        en_Kf_p = self.Kf_p * np.cos(p[4]) * np.cos(p[5])
        en_Kf = self.Kf * sum(np.cos(p[i]) ** 2 for i in range(4, 6))

        en_B = hh * sum(np.cos(p[i]) for i in range(6))

        en_In = self.Int * np.cos(p[3] - p[4])
        en_Dmi = self.D * np.sin(p[3] - p[4])

        return en_af - en_Kaf_p - en_Kaf + en_f - en_Kf_p - en_Kf + en_In + en_Dmi - en_B

    def optimize(self):
        Rul = {}
        begin = time.time()
        for hh in self.H:
            init = self.PATH[hh]
            optimized_states = []
            for init_p in init:
                try:
                    result = minimize(self.spin_chain_energy, init_p, args=(hh,), method='CG', tol=1e-5)
                except Exception as e:
                    print("An error occurred during optimization:", e)
                    result = None

                if result is not None:
                    x = result.x
                    en_min = result.fun
                    optimized_states.append(np.hstack((en_min, x)))

            optimized_states = self.process_results(optimized_states)
            Rul[hh] = optimized_states

            print('H:', hh, '=====')
            print(optimized_states,'\n')

        end = time.time()
        print('\n Time===:', end - begin)

        filename = f"Optimized_Kaf{self.Kaf}_Kaf_p{self.Kaf_p}_F{self.F}_Kf{self.Kf}_Kf_p{self.Kf_p}_Int{self.Int}_D{self.D}"
        np.save(f'{self.save_dir}/{filename}' , Rul)

        return Rul

    def process_results(self, states):
        states = np.array(states)
        angles = states[:, 1:]
        angles = np.mod(angles + np.pi, 2 * np.pi) - np.pi  # 规范到 [-π, π)

        pi_mask = np.isclose(angles, np.pi, atol=1e-5)
        zero_mask = np.isclose(angles, 0.0, atol=1e-5)
        angles = np.where(pi_mask, -np.pi, np.where(zero_mask, 0.0, angles))

        states = np.column_stack((states[:, 0], angles))
        states = np.unique(np.round(states, 3), axis=0)

        ens = states[:, 0]
        min2_en = np.sort(np.unique(ens))[:2]
        states = states[np.isin(ens, min2_en)]
        return states[states[:, 0].argsort()]

    def loop_process(self,optimized_rul):
        for rl in ['twd-R', 'twd-L']:
            if rl == 'twd-R':
                H = self.H
            if rl == 'twd-L':
                H = self.H[::-1]

            rul = {}
            for j, h in enumerate(H):
                if j == 0:
                    rul[h] = optimized_rul[h][0, :]
                    init = rul[h][1:]
                    continue

                min2_en = optimized_rul[h][:, 0]
                sorted_en = np.sort(np.unique(min2_en))
                if len(sorted_en) == 1:
                    rul[h] = optimized_rul[h][0, :]
                    continue

                min_en = sorted_en[0]
                scd_min_en = sorted_en[1]

                try:
                    result = minimize(self.spin_chain_energy, init, args=(h,), method='CG', tol=1e-5)
                except Exception as e:
                    print("An error occurred during optimization:", e)
                    result = None

                if result is not None:
                    x = result.x
                    en_min = result.fun
                    if min_en <= np.round(en_min, 3) <= scd_min_en:
                        optimized_states = np.hstack((np.round(en_min, 3), np.round(x, 3), ))
                        rul[h] = optimized_states
                        print('***连续亚稳态***')
                    else:
                        print('***连续情况既不是稳态也不是亚稳态***')
                        rul[h] = optimized_rul[h][0, :]

                init = rul[h][1:]

            filename = f"/Loop_Kaf{self.Kaf}_Kaf_p{self.Kaf_p}_F{self.F}_Kf{self.Kf}_Kf_p{self.Kf_p}_Int{self.Int}_D{self.D}_{rl}"
            np.save(f'{self.save_dir}/{filename}', rul)







