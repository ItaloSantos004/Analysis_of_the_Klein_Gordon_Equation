# =====================================================================
# PARTE 6 - VISUAL: efeito da inclinacao da cunha (caso ideal)
# Mesmo solver no tempo da parte 6 (leapfrog + PML, 14 modos), para alpha = 0, 0.5 e 1 graus.
#  - GIF: o campo p(x,z,t) dentro da agua, com o fundo inclinado, uma linha para cada alpha
#  - Figura: o pulso recebido em d = 500, 1000 e 1500 m, para os tres alphas
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# ---------------------------------------------------------------------
# 1. PARAMETROS
# ---------------------------------------------------------------------
cw = 1500.0
h0 = 60.0
zs = 15.0
zr = 20.0
alfas = [0.0, 0.5, 1.0]
dxt = 0.2
Lp = 150.0
sm = 2400.0
tmax = 1.8
J = 14

fb = np.arange(80, 120.001, 0.25)         # pulso: soma de Fourier em 80-120 Hz
w  = 2*np.pi*fb
dw = w[1] - w[0]
# fonte s(t) = sin(2 pi f0 t) exp(-((t - t0)/sig0)^2): espectro (so 80-120 Hz), igual as partes 4 e 5
f0, sig0 = 100.0, 1/(10*np.pi)
Sa = 0.5j*sig0*np.sqrt(np.pi)*np.exp(-(sig0*(w - 2*np.pi*f0)/2)**2)*np.exp(-2j*np.pi*f0*0.15)
t0 = 0.15

xv0, xv1 = -100.0, 1700.0                 # janela mostrada (x): vai ate o fim do dominio, com a PML
dxv = 2.0                                 # passo em x das imagens (m)
nfr = 100                                 # quadros do GIF
tfr = np.linspace(0.15, 1.55, nfr)
drr = np.array([500.0, 1000.0, 1500.0])   # receptores dos pulsos
zz  = np.arange(0.0, 100.0, 0.5)          # profundidades mostradas

# ---------------------------------------------------------------------
# 2. SIMULACAO PARA CADA ALPHA
# ---------------------------------------------------------------------
xvis = np.arange(xv0, xv1 + 1e-9, dxv)
campo = {}                                # campo[alfa] = (nfr, nz, nxv)
pulsos = {}                               # pulsos[alfa] = (nt, 3), com o tempo em tp[alfa]
tpul = {}
for alfa in alfas:
    ta = np.tan(np.radians(alfa))
    if ta > 0:
        nL = int(round(15.0/ta/dxt))          # borda esquerda em h = 45 m
    else:
        nL = int(round(300.0/dxt))
    nR = int(round(1700.0/dxt))
    x  = dxt*np.arange(-nL, nR + 1)
    N  = len(x)
    hx = h0 + x*ta
    isrc = nL
    jj = np.arange(1, J + 1)
    c2 = np.full((J, N), cw**2)
    MK = (np.pi*jj[:, None]/hx[None, :])**2
    sig = np.where(x > x[-1] - Lp, sm*((x - (x[-1] - Lp))/Lp)**2, 0.0)
    sig = sig + np.where(x < x[0] + Lp, sm*((x[0] + Lp - x)/Lp)**2, 0.0)
    sgh = 0.5*(sig[1:] + sig[:-1])
    dt = 0.8*2/np.sqrt(np.max(c2*(4/dxt**2 + MK)))
    nt = int(tmax/dt) + 2
    tt = dt*np.arange(1, nt + 1)
    ss = (np.exp(-1j*np.outer(tt - t0, w)) @ (Sa*dw)).real/np.pi
    # quadros: passo de tempo mais proximo de cada instante
    ifr = np.round(tfr/dt).astype(int) - 1
    ix_v = np.round((xvis - x[0])/dxt).astype(int)          # indices das colunas mostradas
    irec = nL + np.round(drr/dxt).astype(int)
    A  = np.zeros((J, N)); wa = np.zeros((J, N)); wb = np.zeros((J, N))
    ps = np.zeros((J, N - 1))
    snaps = np.zeros((nfr, J, len(xvis)))
    rec = np.zeros((nt, J, len(drr)))
    k = 0
    for it in range(nt):
        ww = wa + wb
        ps = (ps*(1 - sgh*dt/2) + dt*(ww[:, 1:] - ww[:, :-1])/dxt)/(1 + sgh*dt/2)
        A  = A + dt*ww
        dps = np.zeros((J, N))
        dps[:, 1:-1] = (ps[:, 1:] - ps[:, :-1])/dxt
        wa = (wa*(1 - sig*dt/2) + dt*c2*dps)/(1 + sig*dt/2)
        wb = wb - dt*c2*MK*A
        wb[:, isrc] += dt*c2[:, isrc]*ss[it]/dxt
        rec[it] = A[:, irec]
        while k < nfr and ifr[k] == it:
            snaps[k] = A[:, ix_v]
            k += 1
    # monta o campo p(x, z) em cada quadro: soma dos modos
    hv = h0 + xvis*ta
    hv = np.maximum(hv, 1.0)
    P = np.zeros((nfr, len(zz), len(xvis)))
    for n in range(J):
        jn = n + 1
        psi_s = np.sqrt(2/h0)*np.sin(np.pi*jn*zs/h0)
        shape = np.sqrt(2/hv)[None, :]*np.sin(np.pi*jn*zz[:, None]/hv[None, :])   # (nz, nx)
        shape = np.where(zz[:, None] <= hv[None, :], shape, 0.0)
        P += psi_s*shape[None, :, :]*snaps[:, n, :][:, None, :]
    campo[alfa] = P
    # pulso recebido em zr
    hr = h0 + ta*drr
    pesor = np.sqrt(2/h0)*np.sin(np.pi*jj*zs/h0)[:, None]*np.sqrt(2/hr)[None, :] \
            *np.sin(np.pi*jj[:, None]*zr/hr[None, :])
    pulsos[alfa] = np.einsum("tjr,jr->tr", rec, pesor)
    tpul[alfa] = tt

# ---------------------------------------------------------------------
# 3. FIGURA: PULSOS RECEBIDOS
# ---------------------------------------------------------------------
cores = {0.0: "k", 0.5: "b", 1.0: "r"}
plt.figure(figsize=(11, 3.6))
for ir in range(3):
    plt.subplot(1, 3, ir + 1)
    pk = tpul[0.0][np.argmax(np.abs(pulsos[0.0][:, ir]))]
    for alfa in alfas:
        plt.plot(tpul[alfa], pulsos[alfa][:, ir], cores[alfa], label="%.1f graus" % alfa)
    plt.xlim(pk - 0.15, pk + 0.15)
    plt.title("d = %d m" % drr[ir])
    plt.xlabel("tempo (s)")
    plt.grid(True)
    if ir == 0:
        plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("parte6_visual_pulsos.png", dpi=150)

# ---------------------------------------------------------------------
# 4. GIF: CAMPO NA CUNHA (uma linha para cada alpha)
# ---------------------------------------------------------------------
# compensa o espalhamento cilindrico (1/sqrt(r)) para o pulso nao sumir com a distancia
comp = np.sqrt(np.maximum(xvis, 50.0))[None, None, :]
vmax = 0.0
for alfa in alfas:
    vmax = max(vmax, np.percentile(np.abs(campo[alfa]*comp), 99.5))

fig, ax = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
imgs = []
for ia, alfa in enumerate(alfas):
    ta = np.tan(np.radians(alfa))
    hb = h0 + ta*xvis
    im = ax[ia].imshow((campo[alfa][0]*comp[0]), extent=[xv0, xv1, zz[-1], zz[0]], aspect="auto",
                       cmap="jet", vmin=-vmax, vmax=vmax)
    ax[ia].fill_between(xvis, hb, zz[-1], color="0.6")        # fundo
    ax[ia].plot(xvis, hb, "k", lw=1)
    ax[ia].plot([0], [zs], "k*", ms=10)                        # fonte
    ax[ia].axvspan(1700.0 - Lp, 1700.0, color="k", alpha=0.25)  # PML (lado direito)
    ax[ia].text(1700.0 - Lp/2, 8, "PML", ha="center", fontsize=9)
    ax[ia].set_ylim(zz[-1], 0)
    ax[ia].set_ylabel("z (m)")
    ax[ia].set_title("alpha = %.1f graus" % alfa, fontsize=10)
    imgs.append(im)
ax[2].set_xlabel("x (m)")
txt = fig.text(0.5, 0.97, "", ha="center")
plt.tight_layout(rect=[0, 0, 1, 0.96])

def quadro(i):
    for ia, alfa in enumerate(alfas):
        imgs[ia].set_data(campo[alfa][i]*comp[0])
    txt.set_text("t = %.2f s" % tfr[i])
    return imgs

ani = FuncAnimation(fig, quadro, frames=nfr, interval=80)
ani.save("parte6_visual_onda.gif", writer=PillowWriter(fps=6), dpi=100)    # fps baixo = mais lento

# um quadro estatico (t perto de 0.9 s) para ver a diferenca entre os alphas
iq = int(np.argmin(np.abs(tfr - 0.9)))
quadro(iq)
fig.savefig("parte6_visual_quadro.png", dpi=130)