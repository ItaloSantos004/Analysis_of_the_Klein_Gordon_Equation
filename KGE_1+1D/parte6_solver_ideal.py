# =====================================================================
# PARTE 6 - CUNHA (CASO IDEAL): KGE resolvida NO TEMPO (leapfrog de 1a ordem + PML), como nas partes 4 e 5
#
# Cada modo j:   (1/c^2(x)) A_tt - A_xx + M^2(x) A = s(t) delta(x)
#   caso ideal: c = 1500, M = pi j / h(x), 14 modos  -> referencia EXATA: metodo das imagens
#   (o caso Pekeris e a parte 7)
# Campo:  p(x,z,t) = sum_j psi_j(z; x) psi_j(zs; 0) A_j(x, t)
#
# Fonte: pulso gaussiano de 100 Hz (f0 = 100, sig0 = 1/(10 pi), t0 = 0.15) montado pela soma
#        de Fourier em 80-120 Hz (o mesmo pulso nas imagens e no solver).
# So o campo direto e comparado: janela de 2 s (depois chegam pulsos que voltaram da parte rasa).
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import hankel1

# ---------------------------------------------------------------------
# 1. PARAMETROS
# ---------------------------------------------------------------------
cw = 1500.0
h0 = 60.0                                 # profundidade na fonte
zs = 15.0
zr = 20.0
alfas = [0.0, 0.5, 1.0]                   # 0 = guia plano
dxs = [0.2, 0.1]                          # malhas do solver (m)
Lp = 150.0                                # PML
sm = 2400.0
tmax = 2.0

# pulso: soma de Fourier na banda 80-120 Hz
fb = np.arange(80, 120.001, 0.25)
w  = 2*np.pi*fb
dw = w[1] - w[0]
# fonte s(t) = sin(2 pi f0 t) exp(-((t - t0)/sig0)^2): espectro (so 80-120 Hz), igual as partes 4 e 5
f0, sig0 = 100.0, 1/(10*np.pi)
Sa = 0.5j*sig0*np.sqrt(np.pi)*np.exp(-(sig0*(w - 2*np.pi*f0)/2)**2)*np.exp(-2j*np.pi*f0*0.15)
t0 = 0.15
t  = np.arange(0, 4, 0.001)
tjan = np.clip((2.0 - t)/0.2, 0, 1)       # janela de 2 s (com taper de 0.2 s)
tjan = 0.5 - 0.5*np.cos(np.pi*tjan)

dr = np.arange(100.0, 1501.0, 100.0)      # receptores (lado fundo)
nr = len(dr)
i1000 = int(np.argmin(np.abs(dr - 1000)))

# ---------------------------------------------------------------------
# 2. IMAGENS (cunha ideal, exato)
# ---------------------------------------------------------------------
# frequencia fina: as imagens incluem os pulsos que voltam do vertice (muito atrasados);
# com df = 0.25 Hz eles dobrariam para dentro da janela de 4 s
fbi = np.arange(80, 120.0001, 0.025)
wi  = 2*np.pi*fbi
dwi = wi[1] - wi[0]
Sai = 0.5j*sig0*np.sqrt(np.pi)*np.exp(-(sig0*(wi - 2*np.pi*f0)/2)**2)*np.exp(-2j*np.pi*f0*0.15)
Ei  = np.exp(-1j*np.outer(t - t0, wi))
sIm = {}
for alfa in alfas:
    if alfa == 0:
        # guia plano: imagens da fonte na superficie e no fundo, z = 2 m h0 +- zs
        m   = np.arange(-60, 61)
        zim = np.concatenate([2*m*h0 + zs, 2*m*h0 - zs])
        sg  = np.concatenate([np.ones(len(m)), -np.ones(len(m))])
        Rd  = np.sqrt(dr[None, :]**2 + (zr - zim[:, None])**2)
    else:
        al   = np.radians(alfa)
        ta   = np.tan(al)
        nimg = int(round(180.0/alfa))
        xa   = h0/ta                                    # distancia do vertice ate a fonte
        rs, fs_ = np.hypot(xa, zs), np.arctan2(zs, xa)  # fonte em polares (vertice na origem)
        xrr  = xa + dr
        rr, fr_ = np.hypot(xrr, zr), np.arctan2(zr, xrr)
        m    = np.arange(nimg)
        fim  = np.concatenate([fs_ + 2*m*al, -fs_ + 2*m*al])      # angulos das imagens
        sg   = np.concatenate([np.ones(nimg), -np.ones(nimg)])    # sinais
        Rd   = np.sqrt(rs**2 + rr[None, :]**2 - 2*rs*rr[None, :]*np.cos(fim[:, None] - fr_[None, :]))
    pim  = np.zeros((len(fbi), nr), complex)
    for q in range(len(fbi)):
        pim[q] = (sg[:, None]*1j/4*hankel1(0, wi[q]/cw*Rd)).sum(axis=0)
    sIm[alfa] = tjan[:, None]*(Ei @ (Sai[:, None]*pim*dwi)).real/np.pi

# ---------------------------------------------------------------------
# 3. SOLVER NO TEMPO (leapfrog + PML)
# ---------------------------------------------------------------------
pulso = {}
J = 14                                    # modos propagantes ao longo da cunha
for caso in ["ideal"]:
    for alfa in alfas:
        ta = np.tan(np.radians(alfa))
        for dxt in dxs:
            if alfa == 0:
                nL = int(round(300.0/dxt))               # guia plano: 300 m a esquerda (150 m de PML)
            else:
                nL = int(round(15.0/ta/dxt))             # borda esquerda em h = 45 m
            nR = int(round(1700.0/dxt))
            x  = dxt*np.arange(-nL, nR + 1)
            N  = len(x)
            isrc = nL
            irec = nL + np.round(dr/dxt).astype(int)
            # coeficientes
            hx = h0 + x*ta
            jj = np.arange(1, J + 1)
            c2 = np.full((J, N), cw**2)
            MK = (np.pi*jj[:, None]/hx[None, :])**2
            hr = h0 + ta*dr
            peso = np.sqrt(2/h0)*np.sin(np.pi*jj*zs/h0)[:, None]*np.sqrt(2/hr)[None, :] \
                   *np.sin(np.pi*jj[:, None]*zr/hr[None, :])
            # PML nas duas pontas (perfil quadratico)
            sig = np.where(x > x[-1] - Lp, sm*((x - (x[-1] - Lp))/Lp)**2, 0.0)
            sig = sig + np.where(x < x[0] + Lp, sm*((x[0] + Lp - x)/Lp)**2, 0.0)
            sgh = 0.5*(sig[1:] + sig[:-1])
            # passo de tempo (CFL) e fonte avaliada em (it+1) dt
            dt = 0.8*2/np.sqrt(np.max(c2*(4/dxt**2 + MK)))
            nt = int(tmax/dt) + 2
            tt = dt*np.arange(1, nt + 1)
            ss = (np.exp(-1j*np.outer(tt - t0, w)) @ (Sa*dw)).real/np.pi
            A  = np.zeros((J, N))
            wa = np.zeros((J, N))
            wb = np.zeros((J, N))
            ps = np.zeros((J, N - 1))
            rec = np.zeros((nt, J, nr))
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
            sk = np.einsum("tjr,jr->tr", rec, peso)
            sk = np.array([np.interp(t, tt, sk[:, ir]) for ir in range(nr)]).T*tjan[:, None]
            pulso[(caso, alfa, dxt)] = sk

# ---------------------------------------------------------------------
# 4. ERROS
# ---------------------------------------------------------------------
eIdeal = {}
for alfa in alfas:
    for dxt in dxs:
        d = pulso[("ideal", alfa, dxt)] - sIm[alfa]
        eIdeal[(alfa, dxt)] = 100*np.linalg.norm(d, axis=0)/np.linalg.norm(sIm[alfa], axis=0)

# ---------------------------------------------------------------------
# 5. FIGURAS
# ---------------------------------------------------------------------
# ideal: pulsos em d = 1000 m
plt.figure(figsize=(14, 4))
for ia, alfa in enumerate(alfas):
    plt.subplot(1, 3, ia + 1)
    plt.plot(t, sIm[alfa][:, i1000], "k", label="imagens (exato)")
    plt.plot(t, pulso[("ideal", alfa, dxs[1])][:, i1000], "r--", label="KGE no tempo, dx = %.1f" % dxs[1])
    pk = t[np.argmax(np.abs(sIm[alfa][:, i1000]))]
    plt.xlim(pk - 0.2, pk + 0.2)
    plt.title("%.1f graus, d = 1000 m" % alfa)
    plt.xlabel("tempo (s)")
    plt.grid(True)
    if ia == 0:
        plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("parte6_fig1_ideal_sinais.png", dpi=150)

# ideal: erro contra a distancia
plt.figure(figsize=(6, 4))
for alfa in alfas:
    for dxt in dxs:
        plt.plot(dr, eIdeal[(alfa, dxt)], "o-", label="%.1f graus, dx = %.1f" % (alfa, dxt))
plt.title("Cunha ideal: KGE no tempo contra imagens")
plt.xlabel("distancia (m)")
plt.ylabel("erro relativo (%)")
plt.legend(fontsize=8)
plt.grid(True)
plt.tight_layout()
plt.savefig("parte6_fig2_ideal_erro.png", dpi=150)

# ---------------------------------------------------------------------
# 6. TABELAS
# ---------------------------------------------------------------------
print("IDEAL: erro contra as imagens (%) em d = 100, 600, 1100, 1500 m")
for alfa in alfas:
    for dxt in dxs:
        print("  alpha = %.1f, dx = %.1f:" % (alfa, dxt), np.round(eIdeal[(alfa, dxt)][[0, 5, 10, 14]], 2))