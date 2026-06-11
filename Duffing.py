import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.animation as animation

"""
Interpretação física (escoamento)
----------------------------------
  X_t   : deslocamento transversal de uma estrutura em escoamento [m]
  -β X  : força restauradora linear (rigidez estrutural + pressão hidrostática)
  -α X³ : rigidez não-linear (Duffing) — pode vir de grandes deflexões
  -γ Ẋ  : amortecimento total (estrutural + hidrodinâmico, proporcional a Ẋ)
  A cos(ωt) : excitação periódica do escoamento (ex: desprendimento de vórtices,
              onda de pressão, pulsação da bomba)  — frequência ω = 2π St U/D
  σ Ẇ_t : ruído turbulento branco (flutuações de velocidade/pressão)
 
Método numérico: Euler-Maruyama
    dX = V dt
    dV = [-βX - αX³ - γV + A cos(ωt)] dt  +  σ dW_t"""

# ═══════════════════════════════════════════════════════════════════════════
# 1.  PARÂMETROS  (equação 3.87)
# ═══════════════════════════════════════════════════════════════════════════
 
# -- Parâmetros do oscilador --
beta  =  -1.0    # rigidez linear      (β > 0)
alpha =  1.0    # rigidez cúbica      (α > 0 → endurecimento)
gamma =  1.0    # amortecimento total  (γ > 0)
 
# -- Excitação periódica --
A     =  0.7    # amplitude  [N/kg]
omega =  0.8    # frequência [rad/s]  → período T = 2π/ω ≈ 6.28 s
 
# -- Ruído (turbulência) --
sigma =  0.5    # intensidade do ruído σ
 
# -- Integração numérica --
dt    =  0.01   # passo de tempo [s]
T     =  500.0  # duração total [s]
t     =  np.arange(0, T, dt)
N     =  len(t)
# ═══════════════════════════════════════════════════════════════════════════
# 2.  INTEGRADOR EULER-MARUYAMA
# ═══════════════════════════════════════════════════════════════════════════
 
def integrar():
    """
    Resolve a EDE (3.87) pelo método de Euler-Maruyama.
 
    dX = V dt
    dV = f(X, V, t) dt
 
    Retorna arrays t, X, V.
    """
    X     = np.zeros(N)
    V     = np.zeros(N)
 
    # Condição inicial: pequena perturbação
    X[0], V[0] = 0.1, 0.0
 
    for i in range(1, N):
        Xi, Vi = X[i-1], V[i-1]
        ti     = t[i-1]
 
        # Derivada determinística  f(X, V, t)
        f = -beta * Xi - alpha * Xi**3 - gamma * Vi + A * np.cos(omega * ti)
 
        # Euler-Maruyama
        V[i] = Vi + f * dt
        X[i] = Xi + Vi * dt
 
    return X, V

def integrar_ruido(sigma_val, seed=42):
    """
    Resolve a EDE (3.87) pelo método de Euler-Maruyama.
 
    dX = V dt
    dV = f(X, V, t) dt  +  σ dW        com  dW ~ N(0, dt)
 
    Retorna arrays t, X, V.
    """
    rng   = np.random.default_rng(seed)
    X     = np.zeros(N)
    V     = np.zeros(N)
    sqdt  = np.sqrt(dt)
 
    # Condição inicial: pequena perturbação
    X[0], V[0] = 0.1, 0.0
 
    for i in range(1, N):
        Xi, Vi = X[i-1], V[i-1]
        ti     = t[i-1]
 
        # Derivada determinística  f(X, V, t)
        f = -beta * Xi - alpha * Xi**3 - gamma * Vi + A * np.cos(omega * ti)
 
        # Incremento de Wiener
        dW = rng.standard_normal() * sqdt
 
        # Euler-Maruyama
        V[i] = Vi + f * dt + sigma_val * dW
        X[i] = Xi + Vi * dt
 
    return X, V

X1,V1 = integrar()
X2, V2 = integrar_ruido(sigma)



# ═══════════════════════════════════════════════════════════════════════════
# 3.  TRÊS NÍVEIS DE RUÍDO  (sub-limiar, ressonância, sobre-limiar)
# ═══════════════════════════════════════════════════════════════════════════
 
casos = [
    (0.05, "Ruído fraco  σ=0.05",  "#3A86FF"),
    (0.50, "Ressonância  σ=0.50",  "#06D6A0"),
    (1.00, "Ruído forte  σ=2.00",  "#EF476F"),
]
 
resultados = []
for sig, label, cor in casos:
    X3, V3 = integrar_ruido(sigma_val=sig)
    resultados.append(dict(X=X3, V=V3, sigma=sig, label=label, cor=cor))

# ═══════════════════════════════════════════════════════════════════════════
# 4.  CURVA SNR vs σ  (varredura)
# ═══════════════════════════════════════════════════════════════════════════
 
def snr_simples(X, dt, omega_s):
    """
    SNR estimado pela potência espectral na frequência do sinal.
    Usa DFT direta — rápida para séries longas.
    """
    n       = len(X)
    # descarta transitório (primeiros 25%)
    Xs      = X[n//4:]
    ns      = len(Xs)
    ts_arr  = np.arange(ns) * dt
    # componente de Fourier em ω_s
    C       = np.sum(Xs * np.exp(-1j * omega_s * ts_arr)) / ns
    pot_sig = np.abs(C)**2
    pot_tot = np.mean(Xs**2)
    snr     = 10 * np.log10(pot_sig / (pot_tot + 1e-12))
    return snr
 
sigmas   = np.linspace(0.05, 1.0, 50)
snr_curva = []
 
print("Calculando curva SNR vs σ ...")
for i, s in enumerate(sigmas):
    X, _ = integrar_ruido(sigma_val=np.round(s,3), seed=42)
    snr_curva.append(snr_simples(X, dt, omega))
 
snr_curva  = np.array(snr_curva)
sigma_opt  = sigmas[np.argmax(snr_curva)]
print(f"σ ótimo = {sigma_opt:.3f}  (SNR máximo = {snr_curva.max():.2f} dB)")

# ═══════════════════════════════════════════════════════════════════════════
# 3. CONFIGURAÇÃO DA FIGURA
# ═══════════════════════════════════════════════════════════════════════════
 
fig, axes = plt.subplots(3, 2, figsize=(13, 5.5))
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
    f"\nβ={beta}  α={alpha}  γ={gamma}  A={A}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase1.set_xlabel("X(t)")
ax_phase1.set_ylabel(r"$\dot{X}(t)$")
ax_phase1.set_title("Espaço de fase")
 
margin = 0.15
xmn1, xmx1 = X1.min(), X1.max()
vmn1, vmx1 = V1.min(), V1.max()
ax_phase1.set_xlim(xmn1 - abs(xmn1)*margin - 0.1, xmx1 + abs(xmx1)*margin + 0.1)
ax_phase1.set_ylim(vmn1 - abs(vmn1)*margin - 0.1, vmx1 + abs(vmx1)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase1.plot(X1, V1, lw=0.3, color='#30363D', zorder=1)
 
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
    f"\nβ={beta}  α={alpha}  γ={gamma}  A={A}  ω={omega}  σ={sigma}",
    color='#E6EDF3', fontsize=10
)
 
# ── Espaço de fase ───────────────────────────────────────────────────────
ax_phase2.set_xlabel("X(t)")
ax_phase2.set_ylabel(r"$\dot{X}(t)$")
ax_phase2.set_title("Espaço de fase")
 
margin = 0.15
xmn2, xmx2 = X2.min(), X2.max()
vmn2, vmx2 = V2.min(), V2.max()
ax_phase2.set_xlim(xmn2 - abs(xmn2)*margin - 0.1, xmx2 + abs(xmx2)*margin + 0.1)
ax_phase2.set_ylim(vmn2 - abs(vmn2)*margin - 0.1, vmx2 + abs(vmx2)*margin + 0.1)
 
# rastro transparente completo (referência estática)
ax_phase2.plot(X2, V2, lw=0.3, color='#30363D', zorder=1)
 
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
    return lc1, point1, text_t1, line_time1, vline1, lc2, point2, text_t2, line_time2, vline2
 
def animate(frame):
    idx = frame * STRIDE           # índice atual na série
 
    # -- rastro colorido (janela deslizante TRAIL pontos) --
    i0 = max(0, idx - TRAIL)
    xs1 = X1[i0:idx+1]
    vs1 = V1[i0:idx+1]
    xs2 = X2[i0:idx+1]
    vs2 = V2[i0:idx+1]
    n  = len(xs1)
 
    if n > 1:
        pts1 = np.array([xs1, vs1]).T.reshape(-1, 1, 2)
        segs1 = np.concatenate([pts1[:-1], pts1[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs1))
        pts2 = np.array([xs2, vs2]).T.reshape(-1, 1, 2)
        segs2 = np.concatenate([pts2[:-1], pts2[1:]], axis=1)
        colors = np.linspace(0, 1, len(segs2))
        lc1.set_segments(segs1)
        lc1.set_array(colors)
        lc1.set_clim(0, 1)
        lc2.set_segments(segs2)
        lc2.set_array(colors)
        lc2.set_clim(0, 1)
 
    # -- ponto atual --
    point1.set_data([X1[idx]], [V1[idx]])
    point2.set_data([X2[idx]], [V2[idx]])
 
    # -- texto de tempo --
    text_t1.set_text(f't = {idx*dt:.1f} s')
    text_t2.set_text(f't = {idx*dt:.1f} s')
 
    # -- série temporal --
    line_time1.set_data(t[:idx+1], X1[:idx+1])
    line_time2.set_data(t[:idx+1], X2[:idx+1])
    vline1.set_data([idx*dt, idx*dt], [xmn1*1.1, xmx1*1.1])
    vline2.set_data([idx*dt, idx*dt], [xmn2*1.1, xmx2*1.1])
 
    return lc1, point1, text_t1, line_time1, vline1, lc2, point2, text_t2, line_time2, vline2
 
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

# ── Linha 2 col 0-1: curva SNR vs σ ─────────────────────────────────────
ax_snr = axes[2, 0]
ax_snr.plot(sigmas, snr_curva, color="#58A6FF", lw=2.0)
ax_snr.axvline(sigma_opt, color="#06D6A0", lw=1.5, ls="--",
               label=f"σ ótimo = {sigma_opt:.2f}")
# marcar os três casos
for res in resultados:
    idx = np.argmin(np.abs(sigmas - res["sigma"]))
    ax_snr.scatter([sigmas[idx]], [snr_curva[idx]],
                   color=res["cor"], zorder=5, s=60)
ax_snr.set_xlabel("Intensidade do ruído  σ")
ax_snr.set_ylabel("SNR (dB)")
ax_snr.set_title("Ressonância Estocástica — SNR vs σ")
ax_snr.legend(fontsize=8, framealpha=0.3)
ax_snr.grid(True)

print("Iniciando animação... Feche a janela para encerrar.")

plt.show()