import numpy as np

# ------------------------------------------
# 公共参数
# ------------------------------------------
alpha = 0.01          # 学习率
beta_E = 1.2          # 效率收益系数
gamma = 0.7           # 制度改革成本系数
lambda_p = 0.3        # public 情绪调整成本

# ------------------------------------------
# 定义函数组
# ------------------------------------------

# 计算 Jacobian 和特征值
def run_jacobian_analysis(ac_star, ap_star, eta, kappa, h=1e-5):
    # 1. 定义效用函数
    def U_c(ac, ap):
        return beta_E * ac - gamma * (ac ** 2) - kappa * abs(ac - ap)

    def U_p(ap, ac):
        return beta_E * ac - eta * (ac ** 3) - lambda_p * (ap ** 2)

    # 2. Court 的动态（best response）
    def f(ac, ap):
        ac_grid = np.linspace(0, 1, 101)
        utilities = [U_c(x, ap) for x in ac_grid]
        BR_c = ac_grid[np.argmax(utilities)]
        return ac + alpha * (BR_c - ac)

    # 3. Public 的动态（replicator 动态）
    def g(ac, ap):
        U1 = U_p(ap, ac)
        U0 = 0
        return ap + alpha * ap * (U1 - U0)

    # 4. 数值求导 Jacobian
    def compute_jacobian(ac_star, ap_star, h):
        f_ac = (f(ac_star + h, ap_star) - f(ac_star - h, ap_star)) / (2 * h)
        f_ap = (f(ac_star, ap_star + h) - f(ac_star, ap_star - h)) / (2 * h)
        g_ac = (g(ac_star + h, ap_star) - g(ac_star - h, ap_star)) / (2 * h)
        g_ap = (g(ac_star, ap_star + h) - g(ac_star, ap_star - h)) / (2 * h)
        J = np.array([[f_ac, f_ap], [g_ac, g_ap]])
        return J, np.linalg.eigvals(J)

    J, eigs = compute_jacobian(ac_star, ap_star, h)
    return J, eigs


# ------------------------------------------
# 示例运行：common law 和 civil law
# ------------------------------------------

# Common law 模型：ac = 0.6801, ap = 0.7247
J_common, eig_common = run_jacobian_analysis(
    ac_star=0.6801,
    ap_star=0.7247,
    eta=1.9297,
    kappa=0.7915
)

# Civil law 模型：ac = 0.7026, ap = 0.7567
J_civil, eig_civil = run_jacobian_analysis(
    ac_star=0.7026,
    ap_star=0.7567,
    eta=1.2407,
    kappa=0.6557
)

# 打印结果
print("=== Common Law ===")
print("Jacobian:\n", J_common)
print("Eigenvalues:\n", eig_common)
print("\n=== Civil Law ===")
print("Jacobian:\n", J_civil)
print("Eigenvalues:\n", eig_civil)
