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
mu=0.2

# -- Integração numérica --
dt    =  0.01   # passo de tempo [s]
T     =  400.0  # duração total [s]
t     =  np.arange(0, T, dt)
N     =  len(t)
 

def sistema(t, state):
    x, y, z = state[:3]
    # Perturbação tangente: vetor δ = (dx, dy, dz)
    dx_, dy_, dz_ = state[3], state[4], state[5]

    # Equações principais
    dxdt = y
    dydt = -a*y + x - x**3 + z*np.sin(omega*t)
    dzdt = -phi*(z - mu)  # sem ruído na equação variacional

    # Equação variacional (jacobiana aplicada ao vetor tangente)
    # J = [[0,      1,          0      ],
    #      [1-3x², -a,    sin(ωt)      ],
    #      [0,      0,         -phi    ]]
    ddx = dy_
    ddy = (1 - 3*x**2)*dx_ - a*dy_ + np.sin(omega*t)*dz_
    ddz = -phi*dz_

    return [dxdt, dydt, dzdt, ddx, ddy, ddz]


def lyapunov_duffing(T=5000, dt=0.01, mu_val=0.0):
    global mu
    mu = mu_val

    t_span = (0, T)
    t_eval = np.arange(0, T, dt)

    # Condição inicial: trajetória + vetor tangente unitário
    state0 = [0.1, 0.0, mu_val, 1.0, 0.0, 0.0]

    # Integra com ruído via Euler-Maruyama (solve_ivp não tem ruído)
    dt_em = dt
    N = int(T / dt_em)
    state = np.array(state0, dtype=float)
    lambda_sum = 0.0
    renorm_count = 0

    for i in range(N):
        t = i * dt_em
        x, y, z = state[0], state[1], state[2]
        dx_, dy_, dz_ = state[3], state[4], state[5]

        # Euler-Maruyama para o sistema principal
        dW = np.random.normal(0, np.sqrt(dt_em))
        state[0] += y * dt_em
        state[1] += (-a*y + x - x**3 + z*np.sin(omega*t)) * dt_em
        state[2] += (-phi*(z - mu)) * dt_em + sigma * dW

        # Euler para a equação variacional (determinística)
        state[3] += dy_ * dt_em
        state[4] += ((1 - 3*x**2)*dx_ - a*dy_ + np.sin(omega*t)*dz_) * dt_em
        state[5] += (-phi * dz_) * dt_em

        # Renormaliza o vetor tangente periodicamente
        if (i+1) % 100 == 0:
            norm = np.linalg.norm(state[3:6])
            if norm > 1e-10:
                lambda_sum += np.log(norm)
                state[3:6] /= norm
                renorm_count += 1

    lambda_max = lambda_sum / (renorm_count * 100 * dt_em)
    return lambda_max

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

mu_values=np.linspace(-0.4,0.4,100)
lambdas=[]
for mu_v in mu_values:
    lambda_1=lyapunov_duffing(T,dt,mu)
    lambdas.append(lambda_1)

X_values=[]
Y_values=[]
mus=[-0.3, -0.15, -1.0e-6, 0.15, 0.3]
for i in range(len(mus)):
    X1, Y1, Z1 = integrar_ruido(sigma, mus[i])
    X1 = np.sign(mus[i])*(X1-np.ones(len(X1)))
    X_values.append(X1)
    Y_values.append(Y1)
# ═══════════════════════════════════════════════════════════════════════════
# 3. CONFIGURAÇÃO DA FIGURA
# ═══════════════════════════════════════════════════════════════════════════
 
fig, axes = plt.subplots(5, 2, figsize=(14, 12))
fig.patch.set_facecolor('#0D1117')
for ax in axes.flatten():
    ax.set_facecolor('#161B22')
    ax.tick_params(colors='#8B949E')
    ax.xaxis.label.set_color('#C9D1D9')
    ax.yaxis.label.set_color('#C9D1D9')
    ax.title.set_color('#E6EDF3')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363D')
    ax.grid(True, color='#21262D', linestyle='--', linewidth=0.5)
 
ax_phase1 = axes[0,0]   # espaço de fase
ax_time1  = axes[0,1]   # série temporal X(t)
 
fig.suptitle(
    r"Duffing Estocástico — $\ddot{X} = -\beta X - \alpha X^3 - \gamma\dot{X} + A\cos(\omega t) + \sigma\dot{W}$"
    f"\nβ={beta}  α={alpha}  a={0.2}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase1.set_xlabel("X(t)")
ax_phase1.set_ylabel(r"$\dot{X}(t)$")
ax_phase1.set_title("Espaço de fase $\mu=${0}".format(mus[0]))
 
margin = 0.15
xmn1, xmx1 = (-3,3)
vmn1, vmx1 = Y_values[0].min(), Y_values[0].max()
ax_phase1.set_xlim(xmn1 - abs(xmn1)*margin - 0.1, xmx1 + abs(xmx1)*margin + 0.1)
ax_phase1.set_ylim(vmn1 - abs(vmn1)*margin - 0.1, vmx1 + abs(vmx1)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase1.plot(X_values[0], Y_values[0], lw=0.3, color='#30363D', zorder=1)
 
# rastro animado (LineCollection para cor por tempo)
lc1 = LineCollection([], cmap='plasma', linewidth=1.2, zorder=2)
ax_phase1.add_collection(lc1)
 
# ponto atual
point1, = ax_phase1.plot([], [], 'o', color='#EF476F', markersize=8, zorder=3)
text_t1 = ax_phase1.text(0.03, 0.95, '', transform=ax_phase1.transAxes,
                       color='#C9D1D9', fontsize=9)
 
# ── Série temporal ───────────────────────────────────────────────────────
ax_time1.set_xlabel("t [s]")
ax_time1.set_ylabel("X(t)")
ax_time1.set_title("Série temporal")
ax_time1.set_xlim(0, T)
ax_time1.set_ylim(xmn1*1.1, xmx1*1.1)
 
line_time1, = ax_time1.plot([], [], lw=0.9, color='#1D9E75', zorder=2)
vline1, = ax_time1.plot([], [], '--', color='#EF476F', lw=1.0, zorder=3)


ax_phase2 = axes[1,0]   # espaço de fase
ax_time2  = axes[1,1]   # série temporal X(t)
 
fig.suptitle(
    r"Duffing Estocástico — $\ddot{X} = -\beta X - \alpha X^3 - \gamma\dot{X} + A\cos(\omega t) + \sigma\dot{W}$"
    f"\nβ={beta}  α={alpha}  a={0.2}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase2.set_xlabel("X(t)")
ax_phase2.set_ylabel(r"$\dot{X}(t)$")
ax_phase2.set_title("Espaço de fase $\mu=${0}".format(mus[1]))
 
margin = 0.15
xmn2, xmx2 = (-3,3)
vmn2, vmx2 = Y_values[1].min(), Y_values[1].max()
ax_phase2.set_xlim(xmn2 - abs(xmn2)*margin - 0.1, xmx2 + abs(xmx2)*margin + 0.1)
ax_phase2.set_ylim(vmn2 - abs(vmn2)*margin - 0.1, vmx2 + abs(vmx2)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase2.plot(X_values[1], Y_values[1], lw=0.3, color='#30363D', zorder=1)
 
# rastro animado (LineCollection para cor por tempo)
lc2 = LineCollection([], cmap='plasma', linewidth=1.2, zorder=2)
ax_phase2.add_collection(lc2)
 
# ponto atual
point2, = ax_phase2.plot([], [], 'o', color='#EF476F', markersize=8, zorder=3)
text_t2 = ax_phase2.text(0.03, 0.95, '', transform=ax_phase2.transAxes,
                       color='#C9D1D9', fontsize=9)
 
# ── Série temporal ───────────────────────────────────────────────────────
ax_time2.set_xlabel("t [s]")
ax_time2.set_ylabel("X(t)")
ax_time2.set_title("Série temporal")
ax_time2.set_xlim(0, T)
ax_time2.set_ylim(xmn2*1.1, xmx2*1.1)
 
line_time2, = ax_time2.plot([], [], lw=0.9, color='#1D9E75', zorder=2)
vline2, = ax_time2.plot([], [], '--', color='#EF476F', lw=1.0, zorder=3)

ax_phase3 = axes[2,0]   # espaço de fase
ax_time3  = axes[2,1]   # série temporal X(t)
 
fig.suptitle(
    r"Duffing Estocástico — $\ddot{X} = -\beta X - \alpha X^3 - \gamma\dot{X} + A\cos(\omega t) + \sigma\dot{W}$"
    f"\nβ={beta}  α={alpha}  a={0.2}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase3.set_xlabel("X(t)")
ax_phase3.set_ylabel(r"$\dot{X}(t)$")
ax_phase3.set_title("Espaço de fase $\mu=${0}".format(mus[2]))
 
margin = 0.15
xmn3, xmx3 = (-3,3)
vmn3, vmx3 = Y_values[2].min(), Y_values[2].max()
ax_phase3.set_xlim(xmn3 - abs(xmn3)*margin - 0.1, xmx3 + abs(xmx3)*margin + 0.1)
ax_phase3.set_ylim(vmn3 - abs(vmn3)*margin - 0.1, vmx3 + abs(vmx3)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase3.plot(X_values[2], Y_values[2], lw=0.3, color='#30363D', zorder=1)
 
# rastro animado (LineCollection para cor por tempo)
lc3 = LineCollection([], cmap='plasma', linewidth=1.2, zorder=2)
ax_phase3.add_collection(lc3)
 
# ponto atual
point3, = ax_phase3.plot([], [], 'o', color='#EF476F', markersize=8, zorder=3)
text_t3 = ax_phase3.text(0.03, 0.95, '', transform=ax_phase3.transAxes,
                       color='#C9D1D9', fontsize=9)
 
# ── Série temporal ───────────────────────────────────────────────────────
ax_time3.set_xlabel("t [s]")
ax_time3.set_ylabel("X(t)")
ax_time3.set_title("Série temporal")
ax_time3.set_xlim(0, T)
ax_time3.set_ylim(xmn3*1.1, xmx3*1.1)
 
line_time3, = ax_time3.plot([], [], lw=0.9, color='#1D9E75', zorder=2)
vline3, = ax_time3.plot([], [], '--', color='#EF476F', lw=1.0, zorder=3)

ax_phase4 = axes[3,0]   # espaço de fase
ax_time4  = axes[3,1]   # série temporal X(t)
 
fig.suptitle(
    r"Duffing Estocástico — $\ddot{X} = -\beta X - \alpha X^3 - \gamma\dot{X} + A\cos(\omega t) + \sigma\dot{W}$"
    f"\nβ={beta}  α={alpha}  a={0.2}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase4.set_xlabel("X(t)")
ax_phase4.set_ylabel(r"$\dot{X}(t)$")
ax_phase4.set_title("Espaço de fase $\mu=${0}".format(mus[3]))
 
margin = 0.15
xmn4, xmx4 = (-3,3)
vmn4, vmx4 = Y_values[3].min(), Y_values[3].max()
ax_phase4.set_xlim(xmn4 - abs(xmn4)*margin - 0.1, xmx4 + abs(xmx4)*margin + 0.1)
ax_phase4.set_ylim(vmn4 - abs(vmn4)*margin - 0.1, vmx4 + abs(vmx4)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase4.plot(X_values[3], Y_values[3], lw=0.3, color='#30363D', zorder=1)
 
# rastro animado (LineCollection para cor por tempo)
lc4 = LineCollection([], cmap='plasma', linewidth=1.2, zorder=2)
ax_phase4.add_collection(lc4)
 
# ponto atual
point4, = ax_phase4.plot([], [], 'o', color='#EF476F', markersize=8, zorder=3)
text_t4 = ax_phase4.text(0.03, 0.95, '', transform=ax_phase4.transAxes,
                       color='#C9D1D9', fontsize=9)
 
# ── Série temporal ───────────────────────────────────────────────────────
ax_time4.set_xlabel("t [s]")
ax_time4.set_ylabel("X(t)")
ax_time4.set_title("Série temporal")
ax_time4.set_xlim(0, T)
ax_time4.set_ylim(xmn4*1.1, xmx4*1.1)
 
line_time4, = ax_time4.plot([], [], lw=0.9, color='#1D9E75', zorder=2)
vline4, = ax_time4.plot([], [], '--', color='#EF476F', lw=1.0, zorder=3)


ax_phase5 = axes[4,0]   # espaço de fase
ax_time5  = axes[4,1]   # série temporal X(t)
 
fig.suptitle(
    r"Duffing Estocástico — $\ddot{X} = -\beta X - \alpha X^3 - \gamma\dot{X} + A\cos(\omega t) + \sigma\dot{W}$"
    f"\nβ={beta}  α={alpha}  a={0.2}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase5.set_xlabel("X(t)")
ax_phase5.set_ylabel(r"$\dot{X}(t)$")
ax_phase5.set_title("Espaço de fase $\mu=${0}".format(mus[4]))
 
margin = 0.15
xmn5, xmx5 = (-3,3)
vmn5, vmx5 = Y_values[4].min(), Y_values[4].max()
ax_phase5.set_xlim(xmn5 - abs(xmn5)*margin - 0.1, xmx5 + abs(xmx5)*margin + 0.1)
ax_phase5.set_ylim(vmn5 - abs(vmn5)*margin - 0.1, vmx5 + abs(vmx5)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase5.plot(X_values[4], Y_values[4], lw=0.3, color='#30363D', zorder=1)
 
# rastro animado (LineCollection para cor por tempo)
lc5 = LineCollection([], cmap='plasma', linewidth=1.2, zorder=2)
ax_phase5.add_collection(lc5)
 
# ponto atual
point5, = ax_phase5.plot([], [], 'o', color='#EF476F', markersize=8, zorder=3)
text_t5 = ax_phase5.text(0.03, 0.95, '', transform=ax_phase5.transAxes,
                       color='#C9D1D9', fontsize=9)
 
# ── Série temporal ───────────────────────────────────────────────────────
ax_time5.set_xlabel("t [s]")
ax_time5.set_ylabel("X(t)")
ax_time5.set_title("Série temporal")
ax_time5.set_xlim(0, T)
ax_time5.set_ylim(xmn5*1.1, xmx5*1.1)
 
line_time5, = ax_time5.plot([], [], lw=0.9, color='#1D9E75', zorder=2)
vline5, = ax_time5.plot([], [], '--', color='#EF476F', lw=1.0, zorder=3)

plt.tight_layout()
 
# ═══════════════════════════════════════════════════════════════════════════
# 4. STRIDE — quantos pontos por frame (controla velocidade)
# ═══════════════════════════════════════════════════════════════════════════
STRIDE = 20          # avança 20 pontos (= 0.2 s) por frame
TRAIL  = 500         # comprimento máximo do rastro colorido
 
frames_total = N // STRIDE
 
# ═══════════════════════════════════════════════════════════════════════════
# 5. FUNÇÕES DE ANIMAÇÃO
# ═══════════════════════════════════════════════════════════════════════════
 
def init():
    lc1.set_segments([])
    point1.set_data([], [])
    text_t1.set_text('')
    line_time1.set_data([], [])
    vline1.set_data([], [])
    lc2.set_segments([])
    point2.set_data([], [])
    text_t2.set_text('')
    line_time2.set_data([], [])
    vline2.set_data([], [])
    lc3.set_segments([])
    point3.set_data([], [])
    text_t3.set_text('')
    line_time3.set_data([], [])
    vline3.set_data([], [])
    lc4.set_segments([])
    point4.set_data([], [])
    text_t4.set_text('')
    line_time4.set_data([], [])
    vline4.set_data([], [])
    lc5.set_segments([])
    point5.set_data([], [])
    text_t5.set_text('')
    line_time5.set_data([], [])
    vline5.set_data([], [])
    return lc1, point1, text_t1, line_time1, vline1, lc2, point2, text_t2, line_time2, vline2, lc3, point3, text_t3, line_time3, vline3, lc4, point4, text_t4, line_time4, vline4, lc5, point5, text_t5, line_time5, vline5
 
def animate(frame):
    idx = frame * STRIDE           # índice atual na série
 
    # -- rastro colorido (janela deslizante TRAIL pontos) --
    i0 = max(0, idx - TRAIL)
    xs1 = X_values[0][i0:idx+1]
    ys1 = Y_values[0][i0:idx+1]
    n  = len(xs1)
 
    if n > 1:
        pts1 = np.array([xs1, ys1]).T.reshape(-1, 1, 2)
        segs1 = np.concatenate([pts1[:-1], pts1[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs1))
        lc1.set_segments(segs1)
        lc1.set_array(colors)
        lc1.set_clim(0, 1)
 
    # -- ponto atual --
    point1.set_data([X_values[0][idx]], [Y_values[0][idx]])
 
    # -- texto de tempo --
    text_t1.set_text(f't = {idx*dt:.1f} s')
 
    # -- série temporal --
    line_time1.set_data(t[:idx+1], X_values[0][:idx+1])
    vline1.set_data([idx*dt, idx*dt], [xmn1*1.1, xmx1*1.1])
    
    xs2 = X_values[1][i0:idx+1]
    ys2 = Y_values[1][i0:idx+1]
    n  = len(xs2)
 
    if n > 1:
        pts2 = np.array([xs2, ys2]).T.reshape(-1, 1, 2)
        segs2 = np.concatenate([pts2[:-1], pts2[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs2))
        lc2.set_segments(segs2)
        lc2.set_array(colors)
        lc2.set_clim(0, 1)
 
    # -- ponto atual --
    point2.set_data([X_values[1][idx]], [Y_values[1][idx]])
 
    # -- texto de tempo --
    text_t2.set_text(f't = {idx*dt:.1f} s')
 
    # -- série temporal --
    line_time2.set_data(t[:idx+1], X_values[1][:idx+1])
    vline2.set_data([idx*dt, idx*dt], [xmn2*1.1, xmx2*1.1])

    xs3 = X_values[2][i0:idx+1]
    ys3 = Y_values[2][i0:idx+1]
    n  = len(xs3)
 
    if n > 1:
        pts3 = np.array([xs3, ys3]).T.reshape(-1, 1, 2)
        segs3 = np.concatenate([pts3[:-1], pts3[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs3))
        lc3.set_segments(segs3)
        lc3.set_array(colors)
        lc3.set_clim(0, 1)
 
    # -- ponto atual --
    point3.set_data([X_values[2][idx]], [Y_values[2][idx]])
 
    # -- texto de tempo --
    text_t3.set_text(f't = {idx*dt:.1f} s')
 
    # -- série temporal --
    line_time3.set_data(t[:idx+1], X_values[2][:idx+1])
    vline3.set_data([idx*dt, idx*dt], [xmn3*1.1, xmx3*1.1])

    xs4 = X_values[3][i0:idx+1]
    ys4 = Y_values[3][i0:idx+1]
    n  = len(xs4)
 
    if n > 1:
        pts4 = np.array([xs4, ys4]).T.reshape(-1, 1, 2)
        segs4 = np.concatenate([pts4[:-1], pts4[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs4))
        lc4.set_segments(segs4)
        lc4.set_array(colors)
        lc4.set_clim(0, 1)
 
    # -- ponto atual --
    point4.set_data([X_values[3][idx]], [Y_values[3][idx]])
 
    # -- texto de tempo --
    text_t4.set_text(f't = {idx*dt:.1f} s')
 
    # -- série temporal --
    line_time4.set_data(t[:idx+1], X_values[3][:idx+1])
    vline4.set_data([idx*dt, idx*dt], [xmn4*1.1, xmx4*1.1])

    xs5 = X_values[4][i0:idx+1]
    ys5 = Y_values[4][i0:idx+1]
    n  = len(xs5)
 
    if n > 1:
        pts5 = np.array([xs5, ys5]).T.reshape(-1, 1, 2)
        segs5 = np.concatenate([pts5[:-1], pts5[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs5))
        lc5.set_segments(segs5)
        lc5.set_array(colors)
        lc5.set_clim(0, 1)
 
    # -- ponto atual --
    point5.set_data([X_values[4][idx]], [Y_values[4][idx]])
 
    # -- texto de tempo --
    text_t5.set_text(f't = {idx*dt:.1f} s')
 
    # -- série temporal --
    line_time5.set_data(t[:idx+1], X_values[4][:idx+1])
    vline5.set_data([idx*dt, idx*dt], [xmn5*1.1, xmx5*1.1])

    return lc1, point1, text_t1, line_time1, vline1, lc2, point2, text_t2, line_time2, vline2, lc3, point3, text_t3, line_time3, vline3, lc4, point4, text_t4, line_time4, vline4, lc5, point5, text_t5, line_time5, vline5
 
# ═══════════════════════════════════════════════════════════════════════════
# 6. CRIAR E EXIBIR A ANIMAÇÃO
# ═══════════════════════════════════════════════════════════════════════════
 
ani = animation.FuncAnimation(
    fig, animate,
    init_func=init,
    frames=frames_total,
    interval=30,       # ms entre frames (~33 fps)
    blit=True
)

print("Iniciando animação... Feche a janela para encerrar.")

plt.show()