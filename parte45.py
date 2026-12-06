# =====================================================================
# PARTE IV: solver 1D da KGE por diferenças finitas (leapfrog), modos 1 a 4
#   a*A_tt - A_xx + M^2*A = s(t)*delta(x),   a = 1/c*^2,  M^2 = -b
# c*, H* de cada modo vêm da regressão (pekeris_parametros.txt).
# Bordas absorventes: PML nos dois lados (esquema de 1a ordem da Parte V,
# que sem amortecimento é o mesmo leapfrog de 2a ordem).
# Testes: 1) comparação com a solução exata da KGE e com a exata do Pekeris
#         2) erro contra dx (convergência)
#         3) estabilidade (CFL com o termo de massa)
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. DADOS E PULSO (banda 80-120 Hz)
# ---------------------------------------------------------------------
par = np.loadtxt("pekeris_parametros.txt")
tab = np.loadtxt("pekeris_k.txt")
banda = (tab[:, 0] >= 80) & (tab[:, 0] <= 120)
fb = tab[banda, 0]
kp = tab[banda, 1:5].T                   # k exato do Pekeris, (4 modos, nf)
w  = 2*np.pi*fb
dw = w[1] - w[0]

# fonte no tempo:  s(t) = sin(2 pi f0 t) * exp(-((t - t0)/sig0)^2)
f0   = 100.0                             # frequência da portadora (Hz)
sig0 = 1/(10*np.pi)                      # largura do envelope (s)
t0   = 0.15                              # centro do pulso (s)
# espectro (transformada de Fourier) dessa fonte, usado só entre 80 e 120 Hz
Sa = 0.5j*sig0*np.sqrt(np.pi)*np.exp(-(sig0*(w - 2*np.pi*f0)/2)**2)*np.exp(-2j*np.pi*f0*t0)

T  = 3.0                                 # tempo total (s)
xa = -300.0                              # borda física esquerda (m)
xb = 3300.0                              # borda física direita (m)
Lp = 150.0                               # espessura de cada PML (m)
sm = 2400.0                              # amortecimento máximo da PML (1/s)
rs = [1500.0, 3000.0]                    # receptores (m)
dxs = [2.0, 1.0, 0.5, 0.25]              # malhas (m)

erro  = np.zeros((4, len(dxs), 2))       # numérico contra KGE exata
errop = np.zeros((4, len(dxs), 2))       # numérico contra Pekeris exato
guarda = {}                              # sinais com dx = 0.5 para a figura

# ---------------------------------------------------------------------
# 2. LOOP NOS MODOS E NAS MALHAS
# ---------------------------------------------------------------------
for n in range(4):
    a  = par[n, 1]                       # a = 1/c*^2
    M2 = -par[n, 2]                      # M*^2 = -b
    c  = 1/np.sqrt(a)
    kw = np.sqrt(a*w**2 - M2)            # k da KGE (reta)

    for ip in range(len(dxs)):
        dx = dxs[ip]
        x  = np.arange(xa - Lp, xb + Lp + dx/2, dx)
        N  = len(x)
        dt = 0.8*2/(c*np.sqrt(4/dx**2 + M2))      # 80% do limite de estabilidade
        nt = int(T/dt)
        tt = dt*np.arange(nt)
        Et = np.exp(-1j*np.outer(tt + dt - t0, w))   # rec[it] é o tempo (it+1)*dt
        sh = (Et @ (Sa*dw)).real/np.pi               # fonte s(t) em (it+1)*dt (centro do passo)

        # amortecimento da PML: zero na região física, cresce com o quadrado nas camadas
        sig = np.zeros(N)
        sig[x < xa] = sm*((xa - x[x < xa])/Lp)**2
        sig[x > xb] = sm*((x[x > xb] - xb)/Lp)**2
        sgh = 0.5*(sig[1:] + sig[:-1])

        isrc = np.argmin(np.abs(x))
        irec = [np.argmin(np.abs(x - r)) for r in rs]
        A   = np.zeros(N)
        wa  = np.zeros(N)
        wb  = np.zeros(N)
        psi = np.zeros(N - 1)
        rec = np.zeros((2, nt))
        for it in range(nt):
            # A_t = w ; psi_t + sig psi = w_x ; wa_t + sig wa = c^2 psi_x ; wb_t = -c^2 M^2 A
            w_  = wa + wb
            psi = (psi*(1 - sgh*dt/2) + dt*(w_[1:] - w_[:-1])/dx)/(1 + sgh*dt/2)
            A   = A + dt*w_
            dps = np.zeros(N)
            dps[1:-1] = (psi[1:] - psi[:-1])/dx
            wa  = (wa*(1 - sig*dt/2) + dt*c**2*dps)/(1 + sig*dt/2)
            wb  = wb - dt*c**2*M2*A
            wb[isrc] += dt*c**2*sh[it]/dx                 # delta no nó da fonte
            rec[0, it] = A[irec[0]]
            rec[1, it] = A[irec[1]]

        for ir in range(2):
            r  = x[irec[ir]]
            ek = (Et @ (Sa*1j/(2*kw)*np.exp(1j*kw*r)*dw)).real/np.pi      # KGE exata
            ep = (Et @ (Sa*1j/(2*kp[n])*np.exp(1j*kp[n]*r)*dw)).real/np.pi  # Pekeris exato
            erro[n, ip, ir]  = np.linalg.norm(rec[ir] - ek)/np.linalg.norm(ek)
            errop[n, ip, ir] = np.linalg.norm(rec[ir] - ep)/np.linalg.norm(ep)
            if dx == 0.5:
                guarda[(n, ir)] = (tt + dt, rec[ir].copy(), ek, ep)

# ---------------------------------------------------------------------
# 3. FIGURA 1: PULSOS (exato do Pekeris e leapfrog, dx = 0.5 m)
# ---------------------------------------------------------------------
plt.figure(figsize=(16, 12))
for n in range(4):
    for ir in range(2):
        tg, rg, ek, ep = guarda[(n, ir)]
        i1 = np.argmax(np.abs(ep))                     # zoom em torno do pulso
        plt.subplot(4, 2, 2*n + ir + 1)
        plt.plot(tg, ep, "k", label="exato (Pekeris)")
        plt.plot(tg, rg, "r--", label="leapfrog")
        plt.xlim(tg[i1] - 0.12, tg[i1] + 0.12)
        plt.title("modo %d, r = %d m" % (n+1, rs[ir]))
        plt.xlabel("tempo (s)")
        plt.grid(True)
        if n == 0 and ir == 0:
            plt.legend()
plt.tight_layout()
plt.savefig("parte45_fig1_pulsos.png", dpi=130)

# ---------------------------------------------------------------------
# 4. FIGURA 2: CONVERGÊNCIA (erro contra dx, receptor em 1500 m)
# ---------------------------------------------------------------------
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
for n in range(4):
    plt.loglog(dxs, 100*erro[n, :, 0], "o-", label="modo %d" % (n+1))
plt.title("Contra a KGE exata (r = 1500 m)")
plt.xlabel("dx (m)")
plt.ylabel("erro relativo (%)")
plt.legend()
plt.grid(True, which="both")
plt.subplot(1, 2, 2)
for n in range(4):
    plt.loglog(dxs, 100*errop[n, :, 0], "o-", label="modo %d" % (n+1))
plt.title("Contra o Pekeris exato (r = 1500 m)")
plt.xlabel("dx (m)")
plt.ylabel("erro relativo (%)")
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("parte45_fig2_convergencia.png", dpi=150)

# ---------------------------------------------------------------------
# 5. ESTABILIDADE (modo 4): dt = 0.95 e 1.05 do limite
#    dt_max = 2/(c*sqrt(4/dx^2 + M^2))
# ---------------------------------------------------------------------
a  = par[3, 1]
M2 = -par[3, 2]
c  = 1/np.sqrt(a)
dx = 1.0
x  = np.arange(-300, 300 + dx/2, dx)
N  = len(x)
dtmax = 2/(c*np.sqrt(4/dx**2 + M2))
crescim = []
for fa in [0.95, 1.05]:
    dt = fa*dtmax
    A    = np.zeros(N)
    Aold = np.zeros(N)
    A[N//2] = 1.0                        # condição inicial pontual
    Aold[N//2] = 1.0
    for it in range(int(0.6/dt)):
        lap = np.zeros(N)
        lap[1:-1] = (A[2:] - 2*A[1:-1] + A[:-2])/dx**2
        Anew = 2*A - Aold + (dt**2/a)*(lap - M2*A)
        Aold, A = A, Anew
    crescim.append(np.max(np.abs(A)))

# ---------------------------------------------------------------------
# 6. RESULTADOS
# ---------------------------------------------------------------------
print("erro (%) contra a KGE exata, r = 1500 m (linhas: modos; colunas: dx = 2, 1, 0.5, 0.25)")
print(np.round(100*erro[:, :, 0], 2))
print("erro (%) contra o Pekeris exato, r = 1500 m")
print(np.round(100*errop[:, :, 0], 2))
print("ordem (dx = 1 a 0.25):", np.round([np.polyfit(np.log(dxs[1:]), np.log(erro[n, 1:, 0]), 1)[0] for n in range(4)], 2))
print("max|A| com dt = 0.95 e 1.05 do limite:", ["%.1e" % v for v in crescim])

plt.show()