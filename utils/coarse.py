import numpy as np
from scipy.optimize import brentq, minimize
import time

# class Ferromagnetic_Layer:
#     def __init__(self, f, kf, kf_p):
#         self.F = f
#         self.Kf = kf
#         self.Kf_p = kf_p
#
#     def fun_Kf_B(self, phi, h):
#         return 2 * self.Kf * np.cos(phi) * np.sin(phi) + h * np.sin(phi)
#
#     def Fermag_phi5(self, phi6, h):
#         def equation(phi5):
#             return self.F * np.sin(phi5 - phi6) + self.Kf_p * np.cos(phi5) * np.sin(phi6) + self.fun_Kf_B(phi6, h)
#
#         roots = []
#         # 检查端点
#         if abs(equation(-np.pi)) < 1e-6:
#             roots.append(-np.pi)
#         if abs(equation(np.pi)) < 1e-6:
#             roots.append(np.pi)
#
#         phi5_values = np.linspace(-np.pi, np.pi, 501)
#         intervals = [(phi5_values[i], phi5_values[i + 1]) for i in range(len(phi5_values) - 1) if
#                      equation(phi5_values[i]) * equation(phi5_values[i + 1]) < 0]
#
#         roots.extend([brentq(equation, interval[0], interval[1]) for interval in intervals])
#
#         roots = sorted(list(set([np.round(root, 6) for root in roots])))
#         return np.array(roots) if roots else np.array([])
#
#     def Fermag_chain(self, h, phi6):
#         phi6 = np.asarray(phi6)  # 确保 phi6 是 ndarray
#         results = []
#         for p6 in phi6:
#             outputs = self.Fermag_phi5(p6, h)  # 计算对应的 phi4
#             if outputs.size > 0:  # 如果有解
#                 for phi5 in outputs:  # 为每个 phi4 创建 (phi6, phi4) 对
#                     results.append([phi5, p6])
#
#         if not results:
#             return None
#         return np.array(results)





def find_roots(equation, interval=(-np.pi, np.pi), num_points=501):
    roots = []

    if abs(equation(interval[0])) < 1e-6:
        roots.append(interval[0])
    if abs(equation(interval[1])) < 1e-6:
        roots.append(interval[1])

    phi_values = np.linspace(interval[0], interval[1], num_points)
    for i in range(len(phi_values) - 1):
        a, b = phi_values[i], phi_values[i + 1]
        if equation(a) * equation(b) < 0:
            root = brentq(equation, a, b)
            roots.append(root)

    roots = sorted(list(set([np.round(root, 6) for root in roots])))
    return np.array(roots) if roots else np.array([])

class Ferromagnetic_Layer:
    def __init__(self, f, kf, kf_p):
        self.F = f
        self.Kf = kf
        self.Kf_p = kf_p

    def fun_Kf_B(self, phi, h):
        return 2 * self.Kf * np.cos(phi) * np.sin(phi) + h * np.sin(phi)

    def Fermag_phi5(self, phi6, h):
        def equation(phi5):
            return self.F * np.sin(phi5 - phi6) + self.Kf_p * np.cos(phi5) * np.sin(phi6) + self.fun_Kf_B(phi6, h)
        return find_roots(equation)

    def Fermag_chain(self, h, phi6):
        phi6 = np.asarray(phi6)  # 确保 phi6 是 ndarray
        results = []
        for p6 in phi6:
            outputs = self.Fermag_phi5(p6, h)  # 计算对应的 phi4
            if outputs.size > 0:  # 如果有解
                for phi5 in outputs:  # 为每个 phi4 创建 (phi6, phi4) 对
                    results.append([phi5, p6])

        if not results:
            return None
        return np.array(results)

class AntiFerromagnetic_Layer:
    def __init__(self, af, kaf, kaf_p):
        self.AF = af
        self.Kaf = kaf
        self.Kaf_p = kaf_p

    def fun_Kaf_B(self, phi, h):
        return 2 * self.Kaf * np.cos(phi) * np.sin(phi) + h * np.sin(phi)

    def fun_Kaf_p(self, phi1, phi2, phi3):
        return self.Kaf_p * (np.cos(phi1) * np.sin(phi2)+ np.sin(phi2) * np.cos(phi3))

    def equation1(self, phi1, phi2, h):
        return -self.AF * np.sin(phi1 - phi2) + self.Kaf_p * np.sin(phi1) * np.cos(phi2) + self.fun_Kaf_B(phi1, h)

    def equation2and3(self, phi1, phi2, phi3, h):
        return self.AF * (np.sin(phi1 - phi2) - np.sin(phi2 - phi3)) + self.fun_Kaf_p(phi1, phi2, phi3) + self.fun_Kaf_B(phi2, h)

    def AntiFermag_chain(self, h, phi1):
        phi1 = np.asarray(phi1)
        paths = []
        for p1 in phi1:
            def eq1(phi2):
                return self.equation1(p1, phi2, h)
            phi2_roots = find_roots(eq1)
            if phi2_roots.size == 0:  # 无解，跳过
                continue

            for p2 in phi2_roots:
                def eq2(phi3):
                    return self.equation2and3(p1, p2, phi3, h)
                phi3_roots = find_roots(eq2)
                if phi3_roots.size == 0:  # 无解，跳过
                    continue

                for p3 in phi3_roots:
                    def eq3(phi4):
                        return self.equation2and3(p2, p3, phi4, h)
                    phi4_roots = find_roots(eq3)
                    if phi4_roots.size > 0:
                        for p4 in phi4_roots:
                            paths.append([p1, p2, p3, p4])

        if not paths:
            return None  # 无有效路径
        return np.array(paths)

class SpinChainCoarse:
    def __init__(self, af, kaf, kaf_p, f, kf, kf_p, int, dmi, H, save_dir = None):
        self.numb = 601
        self.AF = af
        self.Kaf = kaf
        self.Kaf_p = kaf_p

        self.F = f
        self.Kf = kf
        self.Kf_p = kf_p

        self.Int = int
        self.D = dmi

        self.H = H
        self.save_dir = save_dir
        self.Fermag_chain = Ferromagnetic_Layer(f, kf, kf_p)
        self.AntiFermag_chain = AntiFerromagnetic_Layer(af, kaf, kaf_p)

    def fun_IntDmi(self, phi4, phi5):
        return self.Int * np.sin(phi4 - phi5) - self.D * np.cos(phi4 - phi5)

    def equation4(self, phi3, phi4, phi5, h):
        return (self.AF * np.sin(phi3 - phi4) + self.Kaf_p * np.cos(phi3) * np.sin(phi4) +
                2 * self.Kaf * np.cos(phi4) * np.sin(phi4) + h * np.sin(phi4) - self.fun_IntDmi(phi4, phi5))

    def equation5(self, phi4, phi5, phi6, h):
        return (-self.F * np.sin(phi5 - phi6) + self.Kf_p * np.sin(phi5) * np.cos(phi6)
                + 2 * self.Kf * np.cos(phi5) * np.sin(phi5) + h * np.sin(phi5) + self.fun_IntDmi(phi4, phi5))


    def calculate_paths(self):
        PATH = {}
        for i, h in enumerate(self.H):
            begin = time.time()
            phi1 = np.linspace(0.0, np.pi, self.numb)
            path_AntiFer = self.AntiFermag_chain.AntiFermag_chain(h, phi1)

            phi6 = np.linspace(-np.pi, np.pi, 2*self.numb - 1)
            path_Fer = self.Fermag_chain.Fermag_chain(h, phi6)

            paths = np.array([np.concatenate((pa, pb)) for pa in path_AntiFer for pb in path_Fer])

            df1 = self.equation4(paths[:,2], paths[:,3], paths[:,4], h)
            df2 = self.equation5(paths[:,3], paths[:,4], paths[:,5], h)
            abs_df1 = np.abs(df1)
            abs_df2 = np.abs(df2)

            delt = 0.1
            while True:
                condition = (abs_df1 <= delt) & (abs_df2 <= delt)
                if np.any(condition):
                    paths_array = paths[condition]
                    break
                delt += 0.05
                if delt > 0.5:
                    paths_array = None  # 或者你可以选择 raise 错误、打日志等
                    print('delt>0.5')
                    break

            paths_array = np.where(np.abs(paths_array - np.pi) < 1e-5, -np.pi, paths_array)
            PATH[h] = paths_array
            print(f"{h} === {len(paths_array)} paths found")
            end = time.time()
            print(end - begin)

        filename = f"Coarse_Kaf{self.Kaf}_Kaf_p{self.Kaf_p}_F{self.F}_Kf{self.Kf}_Kf_p{self.Kf_p}_Int{self.Int}_D{self.D}"
        np.save(f'{self.save_dir}/{filename}' , PATH)

        return PATH










