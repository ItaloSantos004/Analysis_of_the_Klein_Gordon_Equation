# =====================================================================
# PARTE I: guia de ondas ideal (paredes perfeitas, c e H constantes)
# Aqui a equação de Klein-Gordon (KGE) é EXATA. Este script:
#   1) calcula modos, cortes, velocidades de fase e de grupo
#   2) testa a KGE no tempo contra a propagação por FFT
#   3) testa a soma modal contra o método das imagens
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0, hankel1
from scipy.signal import fftconvolve

# ---------------------------------------------------------------------
# 1. PARÂMETROS
# ---------------------------------------------------------------------
c  = 1500.0            # velocidade do som (m/s)
H  = 50.0              # profundidade (m)
zs = 20.0              # profundidade da fonte (m)
J  = 4                 # número de modos nos gráficos
j  = np.arange(1, J+1) # índices dos modos: 1, 2, 3, 4
M  = np.pi*j/H         # "massa" de cada modo (1/m)

# ---------------------------------------------------------------------
# 2. FREQUÊNCIAS DE CORTE:  fc = j*c/(2H)
# ---------------------------------------------------------------------
fc = j*c/(2*H)
print("Frequências de corte (Hz):")
for n in range(J):
    print("  modo", j[n], ":", round(fc[n], 2))

# ---------------------------------------------------------------------
# 3. NÚMERO DE ONDA, VELOCIDADE DE FASE E DE GRUPO
#    k  = sqrt(w^2/c^2 - M^2)
#    vp = w/k = c/sqrt(1 - (fc/f)^2)
#    vg = c*sqrt(1 - (fc/f)^2)
# ---------------------------------------------------------------------
f = np.linspace(1, 150, 1500)     # frequências (Hz)
w = 2*np.pi*f                     # frequência angular (rad/s)

plt.figure(figsize=(6, 4))
for n in range(J):
    k2 = w**2/c**2 - M[n]**2                  # k^2 do modo
    k  = np.where(k2 > 0, np.sqrt(np.abs(k2)), np.nan)  # só onde propaga
    plt.plot(f, k, label="modo %d" % j[n])
plt.plot(f, w/c, "k--", label="w/c (água pura)")
plt.title("Número de onda dos modos")
plt.xlabel("frequência (Hz)")
plt.ylabel("k (1/m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig1_numero_de_onda.png", dpi=150)

plt.figure(figsize=(9, 4))
for n in range(J):
    r  = np.where(f > fc[n], np.sqrt(np.abs(1 - (fc[n]/f)**2)), np.nan)
    vp = c/r                                   # velocidade de fase
    vg = c*r                                   # velocidade de grupo
    plt.subplot(1, 2, 1); plt.plot(f, vp, label="modo %d" % j[n])
    plt.subplot(1, 2, 2); plt.plot(f, vg, label="modo %d" % j[n])
for p in (1, 2):
    plt.subplot(1, 2, p)
    plt.axhline(c, color="k", ls="--")         # linha em v = c
    plt.xlabel("frequência (Hz)")
    plt.ylabel("velocidade (m/s)")
    plt.ylim(0, 3500)
    plt.grid(True)
plt.subplot(1, 2, 1); plt.title("Velocidade de fase"); plt.legend()
plt.subplot(1, 2, 2); plt.title("Velocidade de grupo")
plt.tight_layout()
plt.savefig("fig2_velocidades.png", dpi=150)

# ---------------------------------------------------------------------
# 4. FORMA DOS MODOS:  psi_j(z) = sqrt(2/H) * sin(j*pi*z/H)
# ---------------------------------------------------------------------
z   = np.linspace(0, H, 500)
psi = np.sqrt(2/H)*np.sin(np.outer(j, np.pi*z/H))   # linha n = modo n

# teste de ortonormalidade: integral(psi_i * psi_j) deve dar a identidade
dz   = z[1] - z[0]
orto = psi @ psi.T * dz
print("Erro de ortonormalidade:", np.max(np.abs(orto - np.eye(J))))

plt.figure(figsize=(5, 5))
for n in range(J):
    plt.plot(psi[n], z, label="modo %d" % j[n])
plt.gca().invert_yaxis()                       # profundidade para baixo
plt.title("Forma vertical dos modos")
plt.xlabel("amplitude")
plt.ylabel("profundidade z (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig3_formas_dos_modos.png", dpi=150)

# ---------------------------------------------------------------------
# 5. TESTE 1: KGE NO TEMPO  x  PROPAGAÇÃO POR FFT  (modo 2, 1D)
#    KGE:  (1/c^2) A_tt - A_xx + M^2 A = delta(x) S(t)
#    Rota A (tempo):    A = G * S,  G = (c/2) J0(M sqrt(c^2 t^2 - x^2))
#    Rota B (frequência): A^ = i/(2k) exp(i k x) S^,  k = sqrt(w^2/c^2 - M^2)
# ---------------------------------------------------------------------
Mt = np.pi*2/H            # massa do modo 2
x  = 5000.0               # distância da fonte (m)
dt = 1e-4                 # passo de tempo (s); o erro cai ao diminuir dt
N  = 100000               # número de amostras (10 s)
t  = np.arange(N)*dt

# sinal emitido: seno de 60 Hz com envelope gaussiano
f0 = 60.0                 # frequência central (Hz), acima do corte (30 Hz)
t0 = 0.15                 # instante do pico (s)
tau = 0.04                # largura do pulso (s)
S = np.cos(2*np.pi*f0*(t - t0))*np.exp(-((t - t0)/tau)**2)

# Rota A: função de Green da KGE e convolução com S
arg  = np.maximum(c**2*t**2 - x**2, 0)      # só existe para t > x/c
frac = np.clip((t + dt/2 - x/c)/dt, 0, 1)   # fração da amostra após a frente de onda
G = frac*(c/2)*j0(Mt*np.sqrt(arg))
A_tempo = fftconvolve(G, S)[:N]*dt

# Rota B: FFT, multiplicação por i/(2k) e^{ikx}, FFT inversa
# Usamos uma frequência complexa w + i*eps (amortecimento pequeno):
# evita a divisão por zero em w = wc e a periodicidade da FFT.
eps = 0.5                                 # amortecimento (1/s)
wf = 2*np.pi*np.fft.rfftfreq(N, dt)       # frequências w >= 0
k  = np.sqrt((wf + 1j*eps)**2/c**2 - Mt**2)       # número de onda
Sw = np.fft.rfft(S*np.exp(-eps*t))*dt             # espectro do sinal amortecido
Hx = 1j/(2*k)*np.exp(1j*k*x)              # propagador (convenção e^{-iwt})
# o numpy usa a convenção oposta (e^{+iwt} na inversa): conjugamos o propagador
A_fft = np.fft.irfft(np.conj(Hx)*Sw, n=N)*np.exp(eps*t)/dt

erro1 = np.max(np.abs(A_tempo - A_fft))/np.max(np.abs(A_fft))
print("Teste 1 (tempo x FFT): erro relativo máximo =", erro1)

plt.figure(figsize=(9, 5))
plt.subplot(2, 1, 1)
plt.plot(t, A_fft, label="FFT")
plt.plot(t, A_tempo, "--", label="KGE no tempo")
plt.xlim(3, 6)
plt.title("Modo 2 a 5 km: KGE no tempo x FFT")
plt.xlabel("tempo (s)")
plt.ylabel("A")
plt.legend()
plt.grid(True)
plt.subplot(2, 1, 2)
plt.plot(t, A_tempo - A_fft, color="r")
plt.xlim(3, 6)
plt.title("Diferença entre as duas")
plt.xlabel("tempo (s)")
plt.ylabel("erro")
plt.grid(True)
plt.tight_layout()
plt.savefig("fig4_teste_kge_tempo.png", dpi=150)

# ---------------------------------------------------------------------
# 6. TESTE 2: SOMA MODAL  x  MÉTODO DAS IMAGENS  (frequência única)
#    Fonte linear em (0, zs), paredes de pressão nula em z=0 e z=H.
#    Soma modal:  P = sum_n  i/(2 k_n) e^{i k_n |x|} psi_n(zs) psi_n(z)
#    Imagens:     P = sum_n [G0(R_n^+) - G0(R_n^-)],  G0 = (i/4) H0(k R)
#    Usamos uma pequena parte imaginária em w (amortecimento) para a
#    soma das imagens convergir. As duas somas usam o mesmo w.
# ---------------------------------------------------------------------
f1 = 100.0
kc = 2*np.pi*f1*(1 + 1e-3j)/c          # w/c complexo (amortecimento leve)
x1 = 1000.0                            # distância do receptor (m)
zr = np.linspace(0, H, 101)            # profundidades do receptor

# soma modal (80 modos; os evanescentes decaem sozinhos)
nm  = np.arange(1, 81)
kn  = np.sqrt(kc**2 - (np.pi*nm/H)**2)           # Im(k) >= 0
psi_s = np.sqrt(2/H)*np.sin(nm*np.pi*zs/H)       # modos na fonte
psi_r = np.sqrt(2/H)*np.sin(np.outer(nm, np.pi*zr/H))   # modos nos receptores
P_modal = (1j/(2*kn)*np.exp(1j*kn*x1)*psi_s) @ psi_r

# método das imagens (n = -400 ... 400)
ni = np.arange(-400, 401)
P_img = np.zeros(len(zr), dtype=complex)
for q in range(len(zr)):
    Rp = np.sqrt(x1**2 + (zr[q] - zs - 2*ni*H)**2)   # imagens de sinal +
    Rm = np.sqrt(x1**2 + (zr[q] + zs - 2*ni*H)**2)   # imagens de sinal -
    P_img[q] = np.sum(1j/4*hankel1(0, kc*Rp) - 1j/4*hankel1(0, kc*Rm))

erro2 = np.max(np.abs(P_modal - P_img))/np.max(np.abs(P_img))
print("Teste 2 (modos x imagens): erro relativo máximo =", erro2)

plt.figure(figsize=(5, 5))
plt.plot(np.abs(P_img), zr, label="imagens")
plt.plot(np.abs(P_modal), zr, "--", label="soma modal")
plt.gca().invert_yaxis()
plt.title("Campo a 1 km (100 Hz): modos x imagens")
plt.xlabel("|P|")
plt.ylabel("profundidade z (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig5_modos_x_imagens.png", dpi=150)

plt.show()