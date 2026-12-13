# =====================================================================
# PARTE III: precisão da KGE no guia plano (alpha = 0), sem malha (FFT)
# Compara, modo a modo, a propagação de um pulso de 80-120 Hz:
#   exato : k_j(w) do Pekeris        (arquivo pekeris_k.txt)
#   KGE   : k = sqrt(a*w^2 + b)      (arquivo pekeris_parametros.txt)
# Propagador de cada modo em 1D: G = i/(2k) * exp(i*k*r)
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. DADOS DA PARTE II E PULSO
# ---------------------------------------------------------------------
tab = np.loadtxt("pekeris_k.txt")
par = np.loadtxt("pekeris_parametros.txt")
f   = tab[:, 0]
k   = tab[:, 1:5].T                      # k exato, forma (4 modos, nf)
a   = par[:, 1]
b   = par[:, 2]

banda = (f >= 80) & (f <= 120)           # banda do pulso e da regressão
fb = f[banda]
w  = 2*np.pi*fb
dw = w[1] - w[0]
kex = k[:, banda]                                  # k exato na banda
kap = np.sqrt(a[:, None]*w**2 + b[:, None])        # k da KGE (reta)

f0 = 100.0                               # frequência central (Hz)
sig0 = 1/(10*np.pi)                      # largura do envelope (s)
t0 = 0.15                                # atraso da fonte (s)
# fonte s(t) = sin(2 pi f0 t) exp(-((t - t0)/sig0)^2): espectro usado entre 80 e 120 Hz
Sa = 0.5j*sig0*np.sqrt(np.pi)*np.exp(-(sig0*(w - 2*np.pi*f0)/2)**2)*np.exp(-2j*np.pi*f0*t0)

t = np.arange(0, 4, 0.002)               # tempo (s)
E = np.exp(-1j*np.outer(t - t0, w))      # e^{-i w (t - t0)}

# ---------------------------------------------------------------------
# 2. ERRO DE FASE E ALCANCE:  dphi = dk * r,  critério |dphi| < pi/4
# ---------------------------------------------------------------------
dk = kap - kex                           # erro do número de onda
rmax = (np.pi/4)/np.maximum(np.abs(dk), 1e-12)     # alcance (m)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
for n in range(4):
    plt.plot(fb, dk[n], label="modo %d" % (n+1))
plt.title("Erro do número de onda")
plt.xlabel("frequência (Hz)")
plt.ylabel("k da KGE - k exato (1/m)")
plt.legend()
plt.grid(True)
plt.subplot(1, 2, 2)
for n in range(4):
    plt.semilogy(fb, rmax[n]/1000, label="modo %d" % (n+1))
plt.title("Alcance com erro de fase < pi/4")
plt.xlabel("frequência (Hz)")
plt.ylabel("r máximo (km)")
plt.legend()
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("parte3_fig1_erro_de_fase.png", dpi=150)

# ---------------------------------------------------------------------
# 3. PULSO NO TEMPO EM VÁRIAS DISTÂNCIAS (exato e KGE)
#    p(t) = (1/pi) Re sum_w Sa * G * e^{-i w (t-t0)} dw
# ---------------------------------------------------------------------
rs = [1500.0, 3000.0]                    # distâncias mostradas (m)

plt.figure(figsize=(10, 9))
for n in range(4):
    for ir in range(2):
        r  = rs[ir]
        sx = (E @ (Sa*1j/(2*kex[n])*np.exp(1j*kex[n]*r)*dw)).real/np.pi
        sk = (E @ (Sa*1j/(2*kap[n])*np.exp(1j*kap[n]*r)*dw)).real/np.pi
        plt.subplot(4, 2, 2*n + ir + 1)
        plt.plot(t, sx, "k", label="exato")
        plt.plot(t, sk, "r--", label="KGE")
        i1 = np.argmax(np.abs(sx))                    # zoom em torno do pulso
        plt.xlim(t[i1] - 0.25, t[i1] + 0.25)
        plt.title("modo %d, r = %d m" % (n+1, r))
        plt.xlabel("tempo (s)")
        plt.grid(True)
        if n == 0 and ir == 0:
            plt.legend()
plt.tight_layout()
plt.savefig("parte3_fig2_pulsos.png", dpi=150)

# ---------------------------------------------------------------------
# 4. ERRO RELATIVO DO PULSO CONTRA A DISTÂNCIA
#    erro = ||p_KGE - p_exato|| / ||p_exato||
# ---------------------------------------------------------------------
rr  = np.arange(100, 3001, 100.0)
err = np.zeros((4, len(rr)))
for n in range(4):
    for ir in range(len(rr)):
        sx = (E @ (Sa*1j/(2*kex[n])*np.exp(1j*kex[n]*rr[ir])*dw)).real
        sk = (E @ (Sa*1j/(2*kap[n])*np.exp(1j*kap[n]*rr[ir])*dw)).real
        err[n, ir] = 100*np.linalg.norm(sk - sx)/np.linalg.norm(sx)

plt.figure(figsize=(6, 4))
for n in range(4):
    plt.plot(rr/1000, err[n], label="modo %d" % (n+1))
plt.title("Erro do pulso contra a distância")
plt.xlabel("distância (km)")
plt.ylabel("erro relativo (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("parte3_fig3_erro_vs_distancia.png", dpi=150)

# ---------------------------------------------------------------------
# 5. TABELA: atraso de grupo e erro, modo a modo
#    atraso = r * dk/dw ;  diferença KGE - exato em r = 1500 m
# ---------------------------------------------------------------------
i100 = np.argmin(np.abs(fb - 100))
r    = 1500.0
ir   = np.argmin(np.abs(rr - r))
print("modo  dk(100Hz)   r_max(80/100/120 Hz) km   dt(1500 m) ms   erro(1500 m) %")
for n in range(4):
    tg_ex = np.gradient(kex[n], w)[i100]             # 1/vg exato
    tg_ap = np.gradient(kap[n], w)[i100]             # 1/vg KGE
    i80, i120 = 0, len(fb) - 1
    print("  %d   %9.2e   %6.1f %6.1f %6.1f        %7.2f        %6.2f" %
          (n+1, dk[n, i100], rmax[n, i80]/1000, rmax[n, i100]/1000,
           rmax[n, i120]/1000, 1000*r*(tg_ap - tg_ex), err[n, ir]))

plt.show()