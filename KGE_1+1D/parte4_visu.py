# =====================================================================
# PARTE IV (visual): cada modo se propagando, com PML nas duas pontas
#   preto    : exato do Pekeris  (k exato, soma de Fourier)
#   vermelho : leapfrog com PML  (dx = 0.5 m)
# Saída: parte4_onda_modos.gif  e  parte4_fig3_instantaneos.png
# =====================================================================
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------------------
# 1. DADOS, PULSO E MALHA
# ---------------------------------------------------------------------
par = np.loadtxt("pekeris_parametros.txt")
tab = np.loadtxt("pekeris_k.txt")
banda = (tab[:, 0] >= 80) & (tab[:, 0] <= 120)
w  = 2*np.pi*tab[banda, 0]
dw = w[1] - w[0]
kp = tab[banda, 1:5].T                   # k exato do Pekeris (4 modos, nf)

f0, sig0, t0 = 100.0, 1/(10*np.pi), 0.15
Sa = 0.5j*sig0*np.sqrt(np.pi)*np.exp(-(sig0*(w - 2*np.pi*f0)/2)**2)*np.exp(-2j*np.pi*f0*t0)

T  = 3.0
xa, xb, Lp, sm = -300.0, 3300.0, 150.0, 2400.0     # região física, PML, amortecimento
dx = 0.5
x  = np.arange(xa - Lp, xb + Lp + dx/2, dx)
N  = len(x)
isrc = np.argmin(np.abs(x))
sig = np.zeros(N)
sig[x < xa] = sm*((xa - x[x < xa])/Lp)**2
sig[x > xb] = sm*((x[x > xb] - xb)/Lp)**2
sgh = 0.5*(sig[1:] + sig[:-1])

nq   = 150                                # número de quadros
tq   = np.linspace(0.2, T, nq)            # instantes mostrados
xp   = x[::2]                             # pontos de x para o gráfico (a cada 1 m)

ex  = np.zeros((4, nq, len(xp)))          # exato
num = np.zeros((4, nq, len(xp)))          # numérico

# ---------------------------------------------------------------------
# 2. EXATO E NUMÉRICO, MODO A MODO
# ---------------------------------------------------------------------
for n in range(4):
    a  = par[n, 1]
    M2 = -par[n, 2]
    c  = 1/np.sqrt(a)
    # exato: p(x,t) = (1/pi) Re sum Sa * i/(2k) e^{ik|x|} e^{-iw(t-t0)} dw
    G  = (Sa*1j/(2*kp[n]))[None, :]*np.exp(1j*np.outer(np.abs(xp), kp[n]))   # (nx, nf)
    Et = np.exp(-1j*np.outer(w, tq - t0))*dw                                # (nf, nq)
    ex[n] = ((G @ Et).real/np.pi).T

    # numérico: leapfrog em forma de 1a ordem com PML (como na Parte V)
    dt = 0.8*2/(c*np.sqrt(4/dx**2 + M2))
    nt = int(T/dt)
    tt = dt*np.arange(nt)
    sh = (np.exp(-1j*np.outer(tt + dt - t0, w)) @ (Sa*dw)).real/np.pi
    ia = np.round(tq/dt).astype(int) - 1            # passo cujo A é o tempo tq
    A   = np.zeros(N)
    wa  = np.zeros(N)
    wb  = np.zeros(N)
    psi = np.zeros(N - 1)
    iq = 0
    for it in range(nt):
        w_  = wa + wb
        psi = (psi*(1 - sgh*dt/2) + dt*(w_[1:] - w_[:-1])/dx)/(1 + sgh*dt/2)
        A   = A + dt*w_
        dps = np.zeros(N)
        dps[1:-1] = (psi[1:] - psi[:-1])/dx
        wa  = (wa*(1 - sig*dt/2) + dt*c**2*dps)/(1 + sig*dt/2)
        wb  = wb - dt*c**2*M2*A
        wb[isrc] += dt*c**2*sh[it]/dx
        while iq < nq and ia[iq] == it:
            num[n, iq] = A[::2]
            iq += 1

# ---------------------------------------------------------------------
# 3. ANIMAÇÃO: 4 linhas (modos)
# ---------------------------------------------------------------------
# centro da janela: posição do pico do pulso exato em cada quadro
xc = xp[np.argmax(np.abs(ex), axis=2)]          # (4, nq)
jan = 250.0                                      # meia largura da janela (m)

fig, ax = plt.subplots(4, 1, figsize=(11, 8))
lex = []
lnu = []
tit = []
for n in range(4):
    ym = 1.3*np.max(np.abs(ex[n]))
    l1, = ax[n].plot(xp, ex[n, 0], "k", lw=1.5, label="exato (Pekeris)")
    l2, = ax[n].plot(xp, num[n, 0], "r--", lw=1.2, label="leapfrog + PML")
    ax[n].axvspan(xa - Lp, xa, color="gray", alpha=0.25)
    ax[n].axvspan(xb, xb + Lp, color="gray", alpha=0.25)
    ax[n].set_ylim(-ym, ym)
    ax[n].set_xlim(xc[n, 0] - jan, xc[n, 0] + jan)
    ax[n].set_ylabel("modo %d" % (n+1))
    ax[n].grid(True)
    lex.append(l1)
    lnu.append(l2)
ax[0].legend(loc="upper right")
ax[3].set_xlabel("x (m)    (a janela acompanha o pulso; cinza = PML)")
ttl = fig.suptitle("t = %.2f s" % tq[0])
plt.tight_layout()

def quadro(iq):
    for n in range(4):
        lex[n].set_ydata(ex[n, iq])
        lnu[n].set_ydata(num[n, iq])
    for n in range(4):
        ax[n].set_xlim(xc[n, iq] - jan, xc[n, iq] + jan)
    ttl.set_text("t = %.2f s" % tq[iq])
    return lex + lnu

ani = FuncAnimation(fig, quadro, frames=nq, blit=False)
ani.save("parte4_onda_modos.gif", writer=PillowWriter(fps=12), dpi=70)

# ---------------------------------------------------------------------
# 4. FIGURA ESTÁTICA: três instantes
# ---------------------------------------------------------------------
ti = [0.8, 1.6, 2.3]
plt.figure(figsize=(12, 9))
for n in range(4):
    for k in range(3):
        iq = np.argmin(np.abs(tq - ti[k]))
        plt.subplot(4, 3, 3*n + k + 1)
        plt.plot(xp, ex[n, iq], "k", label="exato (Pekeris)")
        plt.plot(xp, num[n, iq], "r--", label="leapfrog + PML")
        plt.axvspan(xa - Lp, xa, color="gray", alpha=0.25)
        plt.axvspan(xb, xb + Lp, color="gray", alpha=0.25)
        plt.xlim(xc[n, iq] - jan, xc[n, iq] + jan)
        plt.title("modo %d, t = %.1f s" % (n+1, tq[iq]))
        plt.xlabel("x (m)")
        plt.grid(True)
        if n == 0 and k == 0:
            plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig("parte4_fig3_instantaneos.png", dpi=110)