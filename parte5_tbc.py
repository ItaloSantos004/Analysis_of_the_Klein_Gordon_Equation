# =====================================================================
# PARTE V: condições de borda para a KGE em 1D
# Compara cinco tratamentos da borda direita:
#   Higdon 1 : condição de Higdon de ordem 1 (leapfrog)
#   Higdon 2 : condição de Higdon de ordem 2 (leapfrog)
#   Higdon A1, A2 : as mesmas, mas com a velocidade c* em todos os fatores (versão do artigo,
#                   Seção 4: ordem k do artigo = k+1 fatores)
#   PML      : camada perfeitamente casada (esquema de 1a ordem)
# Medida: erro no tempo e(t) = u_borda - u_ref no receptor, e o erro relativo
# ||u_borda - u_ref|| / ||u_ref||, onde u_ref vem de um domínio grande (sem reflexão).
# Modo 4 com c*, H* da regressão; fonte: seno com envelope gaussiano (f0 = 100 Hz).
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

# ---------------------------------------------------------------------
# 1. PARÂMETROS
# ---------------------------------------------------------------------
par = np.loadtxt("pekeris_parametros.txt")
a  = par[3, 1]                           # a = 1/c*^2  (modo 4)
M2 = -par[3, 2]                          # M*^2
c  = 1/np.sqrt(a)
c2 = c**2
fz = np.sqrt(M2/a)/(2*np.pi)             # onde a reta zera (Hz)

dx = 0.5
dt = 0.8*2/(c*np.sqrt(4/dx**2 + M2))     # 80% do limite de estabilidade
T  = 2.0
nt = int(T/dt)
tt = dt*np.arange(nt)

# fonte no tempo:  s(t) = sin(2 pi f0 t) * exp(-((t - t0)/sig0)^2)
f0   = 100.0                             # frequência da portadora (Hz)
sig0 = 1/(10*np.pi)                      # largura do envelope (s)
t0   = 0.15                              # centro do pulso (s)
ss  = np.sin(2*np.pi*f0*tt)*np.exp(-((tt - t0)/sig0)**2)
sh  = np.sin(2*np.pi*f0*(tt + dt/2))*np.exp(-((tt + dt/2 - t0)/sig0)**2)    # fonte no meio do passo (PML)

X   = 400.0                              # borda física direita (m)
Lp  = 150.0                              # espessura da camada (PML)
xr  = 300.0                              # receptor (m)
sm  = 2400.0                             # amortecimento máximo da camada (1/s)

# velocidades de fase escolhidas para Higdon: vp = c*/sqrt(1-(fz/f)^2)
fh  = [100.0, 65.0]
ck  = [c/np.sqrt(1 - (fz/ff)**2) for ff in fh]
ckA = [c, c]                             # artigo: todas as velocidades = c*

# ---------------------------------------------------------------------
# 2. SIMULAÇÕES
#    casos: referência (domínio grande) e quatro bordas, em dois esquemas
# ---------------------------------------------------------------------
casos = ["ref_lf", "higdon1", "higdon2", "higdonA1", "higdonA2", "ref_pml", "pml"]
rec   = {}

for caso in casos:
    if caso in ["ref_lf", "ref_pml"]:
        xd = 0.5*(c*T + xr) + 100.0      # borda longe: a reflexão dela só volta ao receptor depois de T
    elif caso == "pml":
        xd = X + Lp                      # camada ocupa [X, X+Lp]
    else:
        xd = X                           # Higdon: o domínio acaba em X
    x  = np.arange(-(0.5*c*T + 100.0), xd + dx/2, dx)
    N  = len(x)
    isrc = np.argmin(np.abs(x))
    irec = np.argmin(np.abs(x - xr))

    # perfil de amortecimento: zero até X, cresce com o quadrado
    sig = np.where(x > X, sm*((x - X)/Lp)**2, 0.0)
    if caso == "ref_pml":
        sig = np.zeros(N)
    r = np.zeros(nt)

    if caso in ["ref_lf", "higdon1", "higdon2", "higdonA1", "higdonA2"]:
        # ---------------- esquema leapfrog em A ----------------
        # a A_tt = A_xx - M^2 A + S
        if caso in ["higdon1", "higdonA1"]:
            p = 1
        elif caso in ["higdon2", "higdonA2"]:
            p = 2
        else:
            p = 0
        vel = ckA if caso.startswith("higdonA") else ck
        if p > 0:
            # operador de Higdon (c_k): caixa centrada em (i-1/2, n+1/2)
            # coef[iT, iS] multiplica u(i - iS, n + iT)
            C = np.array([[1.0]])
            for q in range(p):
                Ak = np.array([[-1/(2*dt) + vel[q]/(2*dx), -1/(2*dt) - vel[q]/(2*dx)],
                               [ 1/(2*dt) + vel[q]/(2*dx),  1/(2*dt) - vel[q]/(2*dx)]])
                C = convolve2d(C, Ak)
        A    = np.zeros(N)
        Aold = np.zeros(N)
        Aold2 = np.zeros(N)
        for n in range(nt):
            lap = np.zeros(N)
            lap[1:-1] = (A[2:] - 2*A[1:-1] + A[:-2])/dx**2
            S = np.zeros(N)
            S[isrc] = ss[n]/dx
            Anew = 2*A - Aold + (dt**2/a)*(lap - M2*A + S)
            if p > 0:
                hist = [Anew, A, Aold]                    # idade 0, 1, 2
                soma = 0.0
                for iT in range(p + 1):
                    for iS in range(p + 1):
                        if iT == p and iS == 0:
                            continue
                        soma += C[iT, iS]*hist[p - iT][N - 1 - iS]
                Anew[N - 1] = -soma/C[p, 0]
            Aold, A = A, Anew
            r[n] = A[irec]
    else:
        # ---------------- esquema de 1a ordem com PML ----------------
        # A_t = w ; psi_t + sig psi = w_x ; wa_t + sig wa = c2 psi_x ;
        # wb_t = -c2 M^2 A ; w = wa + wb ; fonte entra em wb
        A   = np.zeros(N)
        wa  = np.zeros(N)
        wb  = np.zeros(N)
        psi = np.zeros(N - 1)
        sgh = 0.5*(sig[1:] + sig[:-1])
        for n in range(nt):
            w   = wa + wb
            psi = (psi*(1 - sgh*dt/2) + dt*(w[1:] - w[:-1])/dx)/(1 + sgh*dt/2)
            A   = A + dt*w
            dps = np.zeros(N)
            dps[1:-1] = (psi[1:] - psi[:-1])/dx
            wa  = (wa*(1 - sig*dt/2) + dt*c2*dps)/(1 + sig*dt/2)
            wb  = wb - dt*c2*M2*A
            wb[isrc] += dt*c2*sh[n]/dx
            r[n] = A[irec]
    rec[caso] = r

# ---------------------------------------------------------------------
# 3. ERRO NO TEMPO:  e(t) = u(t) - u_ref(t)  no receptor
#    erro relativo = ||u - u_ref|| / ||u_ref||, contando só t <= tc
# ---------------------------------------------------------------------
metodos = [("higdon1", "ref_lf", "Higdon 1 (calibrado)"),
           ("higdon2", "ref_lf", "Higdon 2 (calibrado)"),
           ("higdonA1", "ref_lf", "Higdon ordem 0 (artigo)"),
           ("higdonA2", "ref_lf", "Higdon ordem 1 (artigo)"),
           ("pml", "ref_pml", "PML")]
tcs = [2.0]                    # instantes finais da comparação (s)

print("erro relativo final (%), t <= 2 s")
for caso, ref, nome in metodos:
    v = []
    for tc in tcs:
        m = tt <= tc
        v.append(100*np.linalg.norm((rec[caso] - rec[ref])[m])/np.linalg.norm(rec[ref][m]))
    print("%-24s" % nome, np.round(v, 5))

# ---------------------------------------------------------------------
# 4. FIGURA NO TEMPO: erro relativo acumulado até o instante t, em %
#    erro(t) = 100 * ||u - u_ref|| / ||u_ref||, contando o sinal de 0 até t
# ---------------------------------------------------------------------
plt.figure(figsize=(10, 4.2))
for caso, ref, nome in metodos:
    d = np.sqrt(np.cumsum((rec[caso] - rec[ref])**2)/(np.cumsum(rec[ref]**2) + 1e-30))*100
    m = tt >= 0.3
    plt.semilogy(tt[m], np.maximum(d[m], 1e-5), lw=2, label="%s: %.2g %%" % (nome, d[-1]))
plt.title("Erro da borda no tempo (modo 4)")
plt.xlabel("t (s)")
plt.ylabel("erro (%)")
plt.ylim(1e-4, 100)
plt.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
plt.grid(True, which="both")
plt.tight_layout()
plt.savefig("parte5_fig_erro_tempo.png", dpi=150)

plt.show()