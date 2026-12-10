# =====================================================================
# PARTE V (visual): cada modo se propagando e chegando na borda direita (x = 400 m)
# Uma linha para cada condição de contorno:
#   Higdon 1 e 2 (calibrados), Higdon ordem 0 e 1 (artigo) e PML
# azul     : campo A(x,t) calculado com a borda
# vermelho : 20 x (A - A_ref), isto é, a reflexão da borda, ampliada 20 vezes
#            (A_ref vem de um domínio grande, sem reflexão)
# Saída: parte5_onda_modo1.gif ... parte5_onda_modo4.gif e parte5_fig2_instantaneos.png
# =====================================================================
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.signal import convolve2d

par = np.loadtxt("pekeris_parametros.txt")
dx  = 0.5
X   = 400.0                              # borda física direita (m)
Lp  = 150.0                              # espessura da PML (m)
sm  = 2400.0                             # amortecimento máximo da PML (1/s)
T   = 1.0                                # tempo total (s)
passo = 20                               # um quadro a cada 20 passos
xs  = np.arange(-100.0, X + Lp + dx/2, dx)       # pontos mostrados
amp = 20.0                               # ampliação da reflexão

casos = ["ref_lf", "higdon1", "higdon2", "higdonA1", "higdonA2", "ref_pml", "pml"]
nomes = ["Higdon 1 (calibrado)", "Higdon 2 (calibrado)", "Higdon ordem 0 (artigo)",
         "Higdon ordem 1 (artigo)", "PML"]
cm = ["higdon1", "higdon2", "higdonA1", "higdonA2", "pml"]       # métodos mostrados
cr = ["ref_lf", "ref_lf", "ref_lf", "ref_lf", "ref_pml"]         # referência de cada um

for n in range(4):
    a  = par[n, 1]
    M2 = -par[n, 2]
    c  = 1/np.sqrt(a)
    c2 = c**2
    fz = np.sqrt(M2/a)/(2*np.pi)
    dt = 0.8*2/(c*np.sqrt(4/dx**2 + M2))
    nt = int(T/dt)
    tt = dt*np.arange(nt)
    # fonte no tempo:  s(t) = sin(2 pi f0 t) * exp(-((t - t0)/sig0)^2)
    f0   = 100.0                         # frequência da portadora (Hz)
    sig0 = 1/(10*np.pi)                  # largura do envelope (s)
    t0   = 0.15                          # centro do pulso (s)
    ss  = np.sin(2*np.pi*f0*tt)*np.exp(-((tt - t0)/sig0)**2)
    sh  = np.sin(2*np.pi*f0*(tt + dt/2))*np.exp(-((tt + dt/2 - t0)/sig0)**2)    # meio do passo (PML)
    ck  = [c/np.sqrt(1 - (fz/ff)**2) for ff in [100.0, 65.0]]    # Higdon calibrado
    ckA = [c, c]                                                  # Higdon do artigo
    ni  = nt//passo
    snap = {}
    tq = dt*(passo*np.arange(1, ni + 1))

    for caso in casos:
        if caso in ["ref_lf", "ref_pml"]:
            xd = 1400.0                  # borda longe: sem reflexão em T
        elif caso == "pml":
            xd = X + Lp
        else:
            xd = X
        x  = np.arange(-900.0, xd + dx/2, dx)
        N  = len(x)
        isrc = np.argmin(np.abs(x))
        sig = np.where(x > X, sm*((x - X)/Lp)**2, 0.0)
        if caso != "pml":
            sig = np.zeros(N)
        io = np.round((xs - x[0])/dx).astype(int)       # índices dos pontos mostrados
        ok = io < N
        S4 = np.full((ni, len(xs)), np.nan)

        if caso in ["ref_lf", "higdon1", "higdon2", "higdonA1", "higdonA2"]:
            p = 0
            if caso in ["higdon1", "higdonA1"]:
                p = 1
            if caso in ["higdon2", "higdonA2"]:
                p = 2
            vel = ckA if caso.startswith("higdonA") else ck
            if p > 0:
                C = np.array([[1.0]])
                for q in range(p):
                    Ak = np.array([[-1/(2*dt) + vel[q]/(2*dx), -1/(2*dt) - vel[q]/(2*dx)],
                                   [ 1/(2*dt) + vel[q]/(2*dx),  1/(2*dt) - vel[q]/(2*dx)]])
                    C = convolve2d(C, Ak)
            A    = np.zeros(N)
            Aold = np.zeros(N)
            for it in range(nt):
                lap = np.zeros(N)
                lap[1:-1] = (A[2:] - 2*A[1:-1] + A[:-2])/dx**2
                S = np.zeros(N)
                S[isrc] = ss[it]/dx
                Anew = 2*A - Aold + (dt**2/a)*(lap - M2*A + S)
                if p > 0:
                    hist = [Anew, A, Aold]
                    soma = 0.0
                    for iT in range(p + 1):
                        for iS in range(p + 1):
                            if iT == p and iS == 0:
                                continue
                            soma += C[iT, iS]*hist[p - iT][N - 1 - iS]
                    Anew[N - 1] = -soma/C[p, 0]
                Aold, A = A, Anew
                if (it + 1) % passo == 0 and (it + 1)//passo <= ni:
                    S4[(it + 1)//passo - 1, ok] = A[io[ok]]
        else:
            A   = np.zeros(N)
            wa  = np.zeros(N)
            wb  = np.zeros(N)
            psi = np.zeros(N - 1)
            sgh = 0.5*(sig[1:] + sig[:-1])
            for it in range(nt):
                w_  = wa + wb
                psi = (psi*(1 - sgh*dt/2) + dt*(w_[1:] - w_[:-1])/dx)/(1 + sgh*dt/2)
                A   = A + dt*w_
                dps = np.zeros(N)
                dps[1:-1] = (psi[1:] - psi[:-1])/dx
                wa  = (wa*(1 - sig*dt/2) + dt*c2*dps)/(1 + sig*dt/2)
                wb  = wb - dt*c2*M2*A
                wb[isrc] += dt*c2*sh[it]/dx
                if (it + 1) % passo == 0 and (it + 1)//passo <= ni:
                    S4[(it + 1)//passo - 1, ok] = A[io[ok]]
        snap[caso] = S4

    # -----------------------------------------------------------------
    # ANIMAÇÃO DO MODO n+1: uma linha por condição de contorno
    # -----------------------------------------------------------------
    ym = 1.2*np.nanmax(np.abs(snap["ref_lf"]))
    fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    l1 = []
    l2 = []
    for m in range(5):
        u  = snap[cm[m]]
        er = amp*(u - snap[cr[m]])
        er[:, xs > X] = np.nan                 # a reflexão só existe na região física (x <= 400 m)
        a1, = ax[m].plot(xs, u[0], "b", lw=1.2, label="campo A")
        a2, = ax[m].plot(xs, er[0], "r", lw=1.0, label="%d x reflexão" % amp)
        ax[m].axvline(X, color="k", ls=":")
        if cm[m] == "pml":
            ax[m].axvspan(X, X + Lp, color="gray", alpha=0.25)
        ax[m].set_ylim(-ym, ym)
        ax[m].set_xlim(xs[0], xs[-1])
        ax[m].set_ylabel(nomes[m], fontsize=8)
        ax[m].grid(True)
        l1.append(a1)
        l2.append(a2)
    ax[0].legend(loc="upper right", fontsize=8)
    ax[4].set_xlabel("x (m)     (linha pontilhada: borda em 400 m; cinza: PML)")
    ttl = fig.suptitle("modo %d,  t = %.3f s" % (n + 1, tq[0]))
    plt.tight_layout()

    def quadro(iq):
        for m in range(5):
            u  = snap[cm[m]]
            l1[m].set_ydata(u[iq])
            e = amp*(u[iq] - snap[cr[m]][iq])
            e[xs > X] = np.nan
            l2[m].set_ydata(e)
        ttl.set_text("modo %d,  t = %.3f s" % (n + 1, tq[iq]))
        return l1 + l2

    ani = FuncAnimation(fig, quadro, frames=ni, blit=False)
    ani.save("parte5_onda_modo%d.gif" % (n + 1), writer=PillowWriter(fps=15), dpi=65)
    plt.close(fig)

    # figura estática do modo 4: três instantes
    if n == 3:
        ti = [0.40, 0.55, 0.70]
        plt.figure(figsize=(13, 10))
        for m in range(5):
            u  = snap[cm[m]]
            er = amp*(u - snap[cr[m]])
            er[:, xs > X] = np.nan
            for k in range(3):
                iq = np.argmin(np.abs(tq - ti[k]))
                plt.subplot(5, 3, 3*m + k + 1)
                plt.plot(xs, u[iq], "b")
                plt.plot(xs, er[iq], "r")
                plt.axvline(X, color="k", ls=":")
                if cm[m] == "pml":
                    plt.axvspan(X, X + Lp, color="gray", alpha=0.25)
                plt.ylim(-ym, ym)
                plt.title("%s, t = %.2f s" % (nomes[m], tq[iq]), fontsize=8)
                plt.grid(True)
        plt.tight_layout()
        plt.savefig("parte5_fig2_instantaneos.png", dpi=100)
        plt.close()