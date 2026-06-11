import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.animation as animation
import scipy

"""Noisy Duffing Oscillator em Escoamento  —  Equação (3.87)
==========================================================
 
    Ẍ_t = β X_t - α X_t³ - a Ẋ_t + Z sin(ωt)
    dZ = -phi(z-mu)dt + σ Ẇ_t"""

# ═══════════════════════════════════════════════════════════════════════════
# 1.  PARÂMETROS  (equação 3.87)
# ═══════════════════════════════════════════════════════════════════════════
 
# -- Parâmetros do oscilador --
beta  =  1.0    # rigidez linear      (β > 0)
alpha =  1.0    # rigidez cúbica      (α > 0 → endurecimento)
a =  0.2    # amortecimento total  (γ > 0)
 
# -- Excitação periódica --
omega =  1.0    # frequência [rad/s]  → período T = 2π/ω ≈ 6.28 s
phi = 0.9
 
# -- Ruído (turbulência) --
sigma =  0.2    # intensidade do ruído σ
mu=-0.3

# -- Integração numérica --
dt    =  0.01   # passo de tempo [s]
T     =  400.0  # duração total [s]
t     =  np.arange(0, T, dt)
N     =  len(t)
 

def calcular_espectro(mu, T=10000, dt=0.01, t_trans=1000):
    """
    Calcula os 3 expoentes de Lyapunov do sistema de Duffing estocástico
    via algoritmo de Benettin com Gram-Schmidt.
    """
    # Inicialização
    state = np.array([0.1, 0.0, mu])   # (x, y, z)

    # Matriz de vetores tangentes — começa como identidade
    # cada coluna é um vetor tangente
    Q = np.eye(3)

    lambda_acc = np.zeros(3)
    n_steps    = int(T / dt)
    n_trans    = int(t_trans / dt)
    renorm_every = 10   # renormaliza a cada 10 passos

    for i in range(n_steps):
        x, y, z = state

        # Jacobiana do sistema no ponto atual
        # dx/dt = y              → ∂f/∂(x,y,z) = [0,    1,       0    ]
        # dy/dt = -ay+x-x³+z·sin(ωt) → [1-3x², -a, sin(ωt)]
        # dz/dt = -φ(z-μ)        → [0,    0,      -φ   ]
        t = i * dt
        J = np.array([
            [0,          1,            0      ],
            [1 - 3*x**2, -a,  np.sin(omega*t)],
            [0,          0,           -phi   ]
        ])

        # --- Euler-Maruyama para o estado principal ---
        dW = np.random.normal(0, np.sqrt(dt))
        state[0] += y * dt
        state[1] += (-a*y + x - x**3 + z*np.sin(omega*t)) * dt
        state[2] += (-phi*(z - mu)) * dt + sigma * dW

        # --- Euler para os 3 vetores tangentes (det., sem ruído) ---
        Q += (J @ Q) * dt   # propaga todos de uma vez

        # --- Gram-Schmidt + acúmulo dos expoentes ---
        if (i + 1) % renorm_every == 0:
            Q, R = np.linalg.qr(Q)   # QR = Gram-Schmidt eficiente

            # A diagonal de R guarda as normas antes da ortonormalização
            # Só acumula depois do transitório
            if i >= n_trans:
                lambda_acc += np.log(np.abs(np.diag(R)))

    # Tempo efetivo de integração (sem transitório)
    T_eff = (n_steps - n_trans) * dt / renorm_every

    espectro = lambda_acc / T_eff
    return np.sort(espectro)[::-1]   # ordem decrescente: λ1 ≥ λ2 ≥ λ3


# Reproduzir o gráfico b): varrer μ
mus = np.linspace(-0.4, 0.4, 40)
resultados = []

for mu in mus:
    esp = calcular_espectro(mu, T=8000, dt=0.01)
    resultados.append(esp)

resultados = np.array(resultados)

def integrar_ruido(sigma_val, mu_val, seed=42):
    """
    Resolve a EDE (3.87) pelo método de Euler-Maruyama.
    
    Ẋ_t = Y
    Ẍ_t = β X_t - α X_t³ - a Ẋ_t + Z sin(ωt)
    dZ = -phi(z-mu)dt + σ Ẇ_t        com  dW ~ N(0, dt)
 
    Retorna arrays X, Y, Z.
    """
    rng   = np.random.default_rng(seed)
    X     = np.zeros(N)
    Y     = np.zeros(N)
    Z     = np.zeros(N)
    sqdt  = np.sqrt(dt)
 
    # Condição inicial: pequena perturbação
    X[0], Y[0], Z[0] = 0.1, 0.0, mu_val
 
    for i in range(1, N):
        Xi, Yi, Zi = X[i-1], Y[i-1], Z[i-1]
        ti     = t[i-1]
 
        # Derivada determinística  f(X, V, t)
        f = beta * Xi - alpha * Xi**3 - a * Yi + Zi * np.sin(omega * ti)
        g = -phi*(Zi-mu_val)
        # Incremento de Wiener
        dW = rng.standard_normal() * sqdt
 
        # Euler-Maruyama
        
        X[i] = Xi + Yi * dt
        Y[i] = Yi + f * dt 
        Z[i] = Zi + g * dt + sigma_val*dW
 
    return X, Y, Z

#mus=[-0.3, -0.15, -1.0e-6, 0.15, 0.3]
#fig, axs = plt.subplots(5,1)
#j=0
#for i in range(len(mus)):
#    X1, Y1, Z1 = integrar_ruido(sigma, mus[i])
#    Xm = np.sign(mus[i])*(X1-np.ones(len(X1)))
#    axs[i].plot(Xm, Y1)
#    axs[i].grid(True)
#    axs[i].set_xlim(-3,3)
#    axs[i].set_title("$\mu$="+str(mus[i]), fontweight="bold", fontsize=20)
#    axs[i].set_xlabel("$X_{m}$", fontsize=20)
#    axs[i].set_aspect('equal', adjustable='box')
# ═══════════════════════════════════════════════════════════════════════════
# 3. CONFIGURAÇÃO DA FIGURA
# ═══════════════════════════════════════════════════════════════════════════
#axs[0].set_ylabel("Y", fontsize=20)

plt.plot(mus, resultados[:,0])
plt.title("Lyapunov Exponent", fontweight="bold", fontsize=20)
plt.xlabel("$\mu$", fontweight="bold", fontsize=20)
plt.ylabel("$\lambda$", fontsize=20)
plt.grid(True)

plt.show()