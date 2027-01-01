import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.integrate import quad
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor

b     = 20        # mm      width (constant, out of the plane)
E     = 70e3      # N/mm^2  aluminium
h_min = 10        # mm      minimum depth (tip face)
P     = 1000      # N       force at the tip
R0    = 30000     # mm      starting radius


# ---------- geometry: x is measured from the tip, V is the fixed volume ----------
def tip_depth(R, L, V):
    return V/(b*L) - (R**2*np.arcsin(L/R) - L*np.sqrt(R**2 - L**2))/L


def depth(x, R, L, V):
    return tip_depth(R, L, V) + 2*(np.sqrt(R**2 - (L - x)**2) - np.sqrt(R**2 - L**2))


def strain_energy(R, L, V):
    integrand = lambda x: (P*x)**2/(2*E*(b*depth(x, R, L, V)**3/12))
    return quad(integrand, 0, L)[0]


# ---------- one optimisation: inputs (L, h_avg) -> optimum R, energy ----------
def training_model(L, h_avg):
    V    = b*L*h_avg                         # volume budget, fixed for this run
    U0   = strain_energy(R0, L, V)
    rho0 = R0/L

    assert tip_depth(R0, L, V) >= h_min, "start design already below the minimum tip depth"

    cons = ({'type': 'ineq', 'fun': lambda rho: (tip_depth(rho[0]*L, L, V) - h_min)/h_min},)
    bnds = [(14.9, 60)]                      # R/L between 14.9 and 60

    res = minimize(lambda rho: strain_energy(rho[0]*L, L, V)/U0, [rho0],
                   method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-12})

    R_opt = res.x[0]*L
    return R_opt, strain_energy(R_opt, L, V), U0, tip_depth(R_opt, L, V), res.success


print(training_model(1000, 50))              # one check run


# ---------- data generation ----------
rng = np.random.default_rng(42)
n = 3000


def sample_inputs(rng):
    L     = rng.uniform(800, 1200)           # mm
    h_avg = rng.uniform(40, 80)              # mm, average depth = volume / (b L)
    return L, h_avg


rows = []
for i in range(n):
    L_i, h_i = sample_inputs(rng)
    try:
        R_opt, U_opt, U0, h_tip, ok = training_model(L_i, h_i)
    except AssertionError:
        continue
    rows.append({"L": L_i, "h_avg": h_i, "R_opt": R_opt, "U_opt": U_opt,
                 "U0": U0, "h_tip": h_tip, "success": ok})

df = pd.DataFrame(rows)
print("\n runs:", len(df), "\n  failed:", (~df["success"]).sum(),"\n")
df = df[df["success"]]
df.to_csv("beam_training_data.csv", index=False)
print("\n",df.head())

X = df[["L", "h_avg"]]     # the two problem parameters
y_U = df["U_opt"]                                  # target 2: the optimal energy
X_train, X_test, y_U_train, y_U_test = train_test_split(X, y_U, test_size=0.25, random_state=0)

rf_U = RandomForestRegressor(n_estimators=200, oob_score=True, random_state=0)
bag   = BaggingRegressor(estimator=DecisionTreeRegressor(), oob_score=True,n_estimators=200, random_state=0)
boost = GradientBoostingRegressor(n_estimators=300,learning_rate=0.05, max_depth=5, random_state=0)

bag.fit(X_train, y_U_train)
rf_U.fit(X_train, y_U_train)
boost.fit(X_train, y_U_train)

print("\nU       test R2:", rf_U.score(X_test, y_U_test), "\n  OOB:", rf_U.oob_score_)
print("\nbagging test R2:", bag.score(X_test, y_U_test), "\n  OOB:", bag.oob_score_)
print("\n R2 test of boosting:",boost.score(X_test, y_U_test))

new = pd.DataFrame([[1000, 50]], columns=X.columns)
print("\nU prediction    :", rf_U.predict(new))
print("\n bagging prediction:",bag.predict(new))
print("\n boosting prediction:",boost.predict(new))

U_pred = rf_U.predict(new)[0]

R_true, U_true, U0, h_tip, ok = training_model(1000, 50)     # run once, unpack

abs_err = abs(U_pred - U_true)
rel_err = abs_err / U_true

print("\nU predicted (forest):", U_pred)
print("U actual (optimiser):", U_true)
print("absolute error      :", abs_err)
print(f"relative error      : {rel_err*100:.2f} %")
