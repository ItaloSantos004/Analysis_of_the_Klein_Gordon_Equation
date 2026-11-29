# =====================================================================
# PARTE II: guia realista de Pekeris (água sobre fundo penetrável)
# Este script:
#   1) resolve a equação de Pekeris e obtém k_j(f) exato de cada modo
#   2) faz testes de sanidade e mostra a forma dos modos
#   3) mostra que k^2 NÃO é reta em w^2 (curvatura)
#   4) calcula c* e H* por três convenções (tangente, regressão, v_fase/v_grupo)
#   5) compara o k exato com o aproximado (figuras como as do artigo)
# =====================================================================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# ---------------------------------------------------------------------
# 1. PARÂMETROS
# ---------------------------------------------------------------------
cw = 1500.0                  # velocidade na água (m/s)
cb = 2000.0                  # velocidade no fundo (m/s)
rw = 1.0                     # densidade da água
h  = 50.0                    # profundidade da água (m)
J  = 4                       # número de modos
j  = np.arange(1, J+1)       # modos 1, 2, 3, 4
beta = np.sqrt(1/cw**2 - 1/cb**2)

# densidade do fundo: caso real e dois casos-limite para teste
rbs = np.array([2.0, 1e-6, 1e6])     # real, fundo "mole", fundo "rígido"
ms  = rbs/rw                         # m = rho_b/rho_w

# frequências (Hz): passo de 0,25 Hz, inclui 80 e 120 Hz exatos
f  = np.arange(5, 150.001, 0.25)
w  = 2*np.pi*f                       # frequência angular
Om = w**2                            # Omega = w^2
V  = h*beta*w                        # frequência adimensional V
nf = len(f)

# ---------------------------------------------------------------------
# 2. FREQUÊNCIAS DE CORTE:  fc = (j - 1/2)/(2 h beta)
# ---------------------------------------------------------------------
fc = (j - 0.5)/(2*h*beta)
print("Frequências de corte (Hz):", np.round(fc, 1))

# ---------------------------------------------------------------------
# 3. RAÍZES DA EQUAÇÃO DE PEKERIS  (bisseção para todas as frequências)
#    F(u) = s*sin(u) + m*u*cos(u) = 0,   s = sqrt(V^2 - u^2)
#    u = kz*h, a raiz do modo j está em ((j-1/2)pi, j*pi)
# ---------------------------------------------------------------------
u = np.full((3, J, nf), np.nan)       # u[caso, modo, frequência]
for ic in range(3):                   # ic=0 é o caso real
    m = ms[ic]
    for n in range(J):
        jn  = j[n]
        lo  = np.full(nf, (jn - 0.5)*np.pi + 1e-12)   # extremo esquerdo
        hi  = np.minimum(jn*np.pi, V) - 1e-12         # extremo direito
        s0  = (-1.0)**(jn - 1)                        # sinal de F em lo
        for it in range(60):                          # bisseção
            mid = (lo + hi)/2
            Fm  = np.sqrt(np.maximum(V**2 - mid**2, 0))*np.sin(mid) \
                  + m*mid*np.cos(mid)
            ok  = Fm*s0 > 0
            lo  = np.where(ok, mid, lo)
            hi  = np.where(ok, hi, mid)
        existe = V > (jn - 0.5)*np.pi + 1e-9          # modo acima do corte?
        u[ic, n] = np.where(existe, (lo + hi)/2, np.nan)

# resultados do caso real
u0 = u[0]                                   # u_j(f)
s  = np.sqrt(V**2 - u0**2)                  # s = gamma*h
kz = u0/h                                   # número de onda vertical
k2 = Om/cw**2 - kz**2                       # k^2 de cada modo
k  = np.sqrt(k2)                            # k_j(f) exato

# ---------------------------------------------------------------------
# 4. TESTES DE SANIDADE
# ---------------------------------------------------------------------
m0  = ms[0]
res = np.abs(s*np.sin(u0) + m0*u0*np.cos(u0))
print("Resíduo da equação nas raízes:", np.nanmax(res))

i100 = np.argmin(np.abs(f - 100))           # índice de 100 Hz
# fundo mole (rho_b -> 0): u -> j*pi, ou seja, guia ideal da Parte I
print("Fundo mole:   max|u - j*pi|     =",
      np.max(np.abs(u[1, :, i100] - j*np.pi)))
# fundo rígido (rho_b -> infinito): u -> (j - 1/2)*pi
print("Fundo rígido: max|u - (j-1/2)pi| =",
      np.max(np.abs(u[2, :, i100] - (j - 0.5)*np.pi)))

# ---------------------------------------------------------------------
# 5. GRÁFICO DA EQUAÇÃO DE PEKERIS EM 100 Hz (onde estão as raízes)
# ---------------------------------------------------------------------
uu = np.linspace(0.01, V[i100], 800)
FF = np.sqrt(V[i100]**2 - uu**2)*np.sin(uu) + m0*uu*np.cos(uu)

plt.figure(figsize=(6, 4))
plt.plot(uu, FF)
plt.axhline(0, color="k", lw=0.8)
plt.plot(u0[:, i100], np.zeros(J), "ro")        # raízes
plt.title("Equação de Pekeris em 100 Hz: as raízes são os modos")
plt.xlabel("u = kz*h")
plt.ylabel("F(u)")
plt.grid(True)
plt.tight_layout()
plt.savefig("fig1_raizes_pekeris.png", dpi=150)

# ---------------------------------------------------------------------
# 6. FORMA DOS MODOS EM 100 Hz (oscila na água, decai no fundo)
# ---------------------------------------------------------------------
z   = np.linspace(0, 150, 1501)
dz  = z[1] - z[0]
rho = np.where(z <= h, rw, rbs[0])                  # densidade em cada z

plt.figure(figsize=(5, 6))
for n in range(J):
    kzn = kz[n, i100]
    gam = s[n, i100]/h
    phi = np.where(z <= h, np.sin(kzn*z),
                   np.sin(kzn*h)*np.exp(-gam*(z - h)))   # água / fundo
    phi = phi/np.sqrt(np.sum(phi**2/rho)*dz)             # normaliza (peso 1/rho)
    plt.plot(phi, z, label="modo %d" % j[n])
plt.axhline(h, color="k", ls="--")
plt.text(-0.2, h - 2, "fundo do mar", fontsize=8)
plt.gca().invert_yaxis()
plt.title("Forma vertical dos modos (100 Hz)")
plt.xlabel("amplitude")
plt.ylabel("profundidade z (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig2_formas_dos_modos.png", dpi=150)

# ---------------------------------------------------------------------
# 7. c* e H*: TRÊS CONVENÇÕES
#    Ideal: k^2 = Om/c^2 - (pi j/H)^2  (reta em Om)
#    Real:  k^2 é uma curva; trocamos por uma reta  k^2 = a*Om + b
#           c* = 1/sqrt(a),   H* = pi*j/sqrt(-b)
# ---------------------------------------------------------------------
i0 = i100                                   # frequência central: 100 Hz
w0 = w[i0]
k0 = k[:, i0]

# (a) tangente em 100 Hz, com g' = dk^2/dOm em forma fechada
uj = u0[:, i0]
sj = s[:, i0]
D  = m0*uj**2*(1 + m0*sj) + sj**2*(sj + m0)
g1 = 1/cw**2 - beta**2*m0*uj**2/D           # inclinação da tangente
cs_tan = 1/np.sqrt(g1)
M2     = Om[i0]*g1 - k0**2                  # M*^2 (intercepto = -M*^2)
Hs_tan = np.pi*j/np.sqrt(M2)

# (b) regressão linear de k^2 contra Om na banda 80-120 Hz (como no artigo)
banda  = (f >= 80) & (f <= 120)
a_reg  = np.zeros(J)
b_reg  = np.zeros(J)
for n in range(J):
    a_reg[n], b_reg[n] = np.polyfit(Om[banda], k2[n, banda], 1)
cs_reg = 1/np.sqrt(a_reg)
Hs_reg = np.pi*j/np.sqrt(-b_reg)

# (c) forma intrínseca com v_fase e v_grupo (dk/dw por diferença finita)
vp = w0/k0
vg = np.zeros(J)
for n in range(J):
    vg[n] = 1/np.gradient(k[n], w)[i0]
cs_int = np.sqrt(vp*vg)
Hs_int = np.pi*j/(k0*np.sqrt(vp/vg - 1))

# valores da Tabela 1 do artigo (mínimos quadrados)
cs_art = np.array([1501.5, 1505.1, 1509.8, 1518.9])
Hs_art = np.array([60.8, 59.5, 58.3, 58.1])

print("\n          c* (m/s)                          H* (m)")
print("modo  tang    regr    intr    artigo    tang   regr   intr  artigo")
for n in range(J):
    print("  %d  %7.1f %7.1f %7.1f %7.1f   %6.1f %6.1f %6.1f %6.1f" %
          (j[n], cs_tan[n], cs_reg[n], cs_int[n], cs_art[n],
           Hs_tan[n], Hs_reg[n], Hs_int[n], Hs_art[n]))
print("Real (água): c = %.0f m/s, H = %.0f m" % (cw, h))

# ---------------------------------------------------------------------
# 8. A CURVA K^2 NÃO É RETA: desvio da reta e curvatura g'' = d2(k^2)/dOm^2
# ---------------------------------------------------------------------
g2 = np.full((J, nf), np.nan)
for n in range(J):
    ok = ~np.isnan(k2[n])
    d1 = np.gradient(k2[n, ok], Om[ok])
    g2[n, ok] = np.gradient(d1, Om[ok])

plt.figure(figsize=(13, 4))
plt.subplot(1, 3, 1)
for n in range(J):
    plt.plot(f, k2[n], label="modo %d" % j[n])
plt.title("k^2 exato dos modos")
plt.xlabel("frequência (Hz)")
plt.ylabel("k^2 (1/m^2)")
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
for n in range(J):
    reta = a_reg[n]*Om + b_reg[n]
    plt.plot(f[banda], (k2[n] - reta)[banda], label="modo %d" % j[n])
plt.title("Desvio de k^2 em relação à reta (80-120 Hz)")
plt.xlabel("frequência (Hz)")
plt.ylabel("k^2 - reta (1/m^2)")
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
for n in range(J):
    plt.semilogy(f[banda], np.abs(g2[n, banda]), label="modo %d" % j[n])
plt.title("Curvatura |g''| (guia ideal: g'' = 0)")
plt.xlabel("frequência (Hz)")
plt.ylabel("|d2(k^2)/d(w^2)^2|")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig3_curva_nao_e_reta.png", dpi=150)

# ---------------------------------------------------------------------
# 9. FIGURA COMO A DO ARTIGO: k exato x aproximado, banda 80-120 Hz
#    (aproximado: k = sqrt(w^2/c*^2 - (pi j/H*)^2), reta de regressão)
# ---------------------------------------------------------------------
k_apr = np.sqrt(np.maximum(a_reg[:, None]*Om + b_reg[:, None], 0))   # J x nf
# guia ideal (isovelocidade, H = h, fundo mole): curvas pretas do artigo
k_id = np.sqrt(np.maximum(Om/cw**2 - (np.pi*j[:, None]/h)**2, 0))
k_id = np.where(k_id > 0, k_id, np.nan)

plt.figure(figsize=(10, 7))
for p, modos in enumerate([(0, 1), (2, 3)]):
    plt.subplot(2, 2, 1 + p)
    for n in modos:
        plt.plot(f[banda], k[n, banda], label="exato, modo %d" % j[n])
        plt.plot(f[banda], k_apr[n, banda], "--", label="c*, H*, modo %d" % j[n])
        plt.plot(f[banda], k_id[n, banda], "k", lw=0.8, label="ideal H=50, modo %d" % j[n])
    plt.title("Modos %d e %d: exato x aproximado" % (j[modos[0]], j[modos[1]]))
    plt.xlabel("frequência (Hz)")
    plt.ylabel("k (1/m)")
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.subplot(2, 2, 3 + p)
    for n in modos:
        err = 100*np.abs(k_apr[n, banda] - k[n, banda])/k[n, banda]
        plt.plot(f[banda], err, label="modo %d" % j[n])
    plt.title("Erro relativo de k (%)")
    plt.xlabel("frequência (Hz)")
    plt.ylabel("erro (%)")
    plt.legend()
    plt.grid(True)
plt.tight_layout()
plt.savefig("fig4_aproximacao_80_120.png", dpi=150)

# ---------------------------------------------------------------------
# 10. FIGURA COMO A DO ARTIGO: modos 3 e 4 em 70-130 Hz (falha no corte)
#     A reta (c*, H*) continua abaixo do corte real; a curva exata acaba.
# ---------------------------------------------------------------------
amp = (f >= 70) & (f <= 130)
arg = a_reg[:, None]*Om + b_reg[:, None]
k_apr2 = np.where(arg > 0, np.sqrt(np.abs(arg)), np.nan)

plt.figure(figsize=(7, 5))
for n in (2, 3):
    plt.plot(f[amp], k[n, amp], label="exato, modo %d" % j[n])
    plt.plot(f[amp], k_apr2[n, amp], "--", label="c*, H*, modo %d" % j[n])
    plt.plot(f[amp], k_id[n, amp], "k", lw=0.8, label="ideal H=50, modo %d" % j[n])
plt.axvline(fc[3], color="gray", ls=":")                  # corte real do modo 4
plt.text(fc[3] + 0.8, 0.20, "corte real\ndo modo 4\n(%.1f Hz)" % fc[3], fontsize=8)
plt.gca().add_patch(Ellipse((75, 0.22), 14, 0.09, fill=False,
                            edgecolor="m", lw=2))
plt.text(70.5, 0.30, "aqui o modo 4 real não existe,\nmas a reta (c*, H*) continua", color="m", fontsize=8)
plt.title("Modos 3 e 4 em 70-130 Hz")
plt.xlabel("frequência (Hz)")
plt.ylabel("k (1/m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig5_aproximacao_70_130.png", dpi=150)

# ---------------------------------------------------------------------
# 10b. ZOOM 65-90 Hz: modo 3 exato, modo 4 exato (até o corte) e reta c*, H*
# ---------------------------------------------------------------------
z = (f >= 65) & (f <= 90)
plt.figure(figsize=(7, 5))
for n in (2, 3):
    plt.plot(f[z], k[n, z], label="exato, modo %d" % j[n])
    plt.plot(f[z], k_apr2[n, z], "--", label="c*, H*, modo %d" % j[n])
plt.axvline(fc[3], color="gray", ls=":")
plt.title("Zoom 65-90 Hz: corte do modo 4")
plt.xlabel("frequência (Hz)")
plt.ylabel("k (1/m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("fig6_zoom_corte.png", dpi=150)

# ---------------------------------------------------------------------
# 11. SALVA OS RESULTADOS PARA A PARTE III
# ---------------------------------------------------------------------
np.savez("pekeris_resultados.npz", f=f, k=k, k2=k2, u=u0,
         cs_reg=cs_reg, Hs_reg=Hs_reg, a_reg=a_reg, b_reg=b_reg,
         cs_tan=cs_tan, Hs_tan=Hs_tan)

plt.show()