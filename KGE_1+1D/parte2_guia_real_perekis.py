import numpy as np
import matplotlib.pyplot as plt

#parametros
cw = 1500.0 #agua
rw = 1.0    
h  = 50.0 
cb = 2000.0 #fundo 
rb = 2.0                 
m0 = rb/rw   

J  = 4 #num modos
j  = np.arange(1, J+1) 
beta = np.sqrt(1/cw**2 - 1/cb**2)

f  = np.arange(5, 150.001, 0.25) #frequencia
w  = 2*np.pi*f   
Om = w**2    
V  = h*beta*w 
nf = len(f)

fc = (j - 0.5)/(2*h*beta) #freq de corte
print("Frequências de corte (Hz):", np.round(fc, 1))

#raizes da eq Pekeris por bisseção
u0 = np.full((J, nf), np.nan) 
for n in range(J):
    jn  = j[n]
    lo  = np.full(nf, (jn - 0.5)*np.pi + 1e-12)  
    hi  = np.minimum(jn*np.pi, V) - 1e-12 
    s0  = (-1.0)**(jn - 1)    
    for it in range(60):  
        mid = (lo + hi)/2
        Fm  = np.sqrt(np.maximum(V**2 - mid**2, 0))*np.sin(mid) \
              + m0*mid*np.cos(mid)
        ok  = Fm*s0 > 0
        lo  = np.where(ok, mid, lo)
        hi  = np.where(ok, hi, mid)
    existe = V > (jn - 0.5)*np.pi + 1e-9 
    u0[n] = np.where(existe, (lo + hi)/2, np.nan)

#resultados
s  = np.sqrt(V**2 - u0**2)
kz = u0/h 
k2 = Om/cw**2 - kz**2 
k  = np.sqrt(k2) #num onda exato

i100 = np.argmin(np.abs(f - 100)) #f 100Hz


fr_raizes = [50, 70, 100, 120] #raizes aparecendo 
#visualização1
plt.figure(figsize=(10, 7))
for p in range(4):
    Vp = h*beta*2*np.pi*fr_raizes[p]
    uu = np.linspace(0.01, Vp - 1e-9, 4000)
    FF = np.sqrt(Vp**2 - uu**2)*np.sin(uu) + m0*uu*np.cos(uu)
    troca  = np.where(FF[:-1]*FF[1:] < 0)[0] 
    raizes = uu[troca] - FF[troca]*(uu[troca+1] - uu[troca]) \
             /(FF[troca+1] - FF[troca]) 
    plt.subplot(2, 2, p+1)
    plt.plot(uu, FF)
    plt.axhline(0, color="k", lw=0.8)
    plt.plot(raizes, np.zeros(len(raizes)), "ro") 
    for jj in range(1, 7):   
        plt.axvline((jj - 0.5)*np.pi, color="gray", lw=0.5, ls=":")
    plt.title("f = %d Hz: %d modos" % (fr_raizes[p], len(raizes)))
    plt.xlabel("u = kz*h")
    plt.ylabel("F(u)")
    plt.grid(True)
plt.tight_layout()
plt.savefig("parte2_raizes_pekeris.png", dpi=150)

#modos
z   = np.linspace(0, 150, 1501)
dz  = z[1] - z[0]
rho = np.where(z <= h, rw, rb) 
#visualizacao2
plt.figure(figsize=(5, 6))
for n in range(J):
    kzn = kz[n, i100]
    gam = s[n, i100]/h
    phi = np.where(z <= h, np.sin(kzn*z),
                   np.sin(kzn*h)*np.exp(-gam*(z - h)))  
    phi = phi/np.sqrt(np.sum(phi**2/rho)*dz) 
    plt.plot(phi, z, label="modo %d" % j[n])
plt.axhline(h, color="k", ls="--")
plt.gca().invert_yaxis()
plt.title("Modos (100 Hz)")
plt.xlabel("amplitude")
plt.ylabel("z (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("parte2_modos_pekeris.png", dpi=150)

#calculando c*, H*
banda  = (f >= 80) & (f <= 120)
a_reg  = np.zeros(J)
b_reg  = np.zeros(J)
for n in range(J):
    a_reg[n], b_reg[n] = np.polyfit(Om[banda], k2[n, banda], 1)
cs_reg = 1/np.sqrt(a_reg)
Hs_reg = np.pi*j/np.sqrt(-b_reg)

cs_art = np.array([1501.5, 1505.1, 1509.8, 1518.9]) #artigo
Hs_art = np.array([60.8, 59.5, 58.3, 58.1])

print("\nmodo   c* (m/s)  artigo     H* (m)  artigo")
for n in range(J):
    print("  %d   %8.1f %7.1f   %7.1f %7.1f" %
          (j[n], cs_reg[n], cs_art[n], Hs_reg[n], Hs_art[n]))
print("Real (água): c = %.0f m/s, H = %.0f m" % (cw, h))

#visualizacao 3 k2 x Hz
plt.figure(figsize=(7, 5))
for n in range(J):
    k2_id = Om/cw**2 - (np.pi*j[n]/h)**2   
    plt.plot(f, k2[n], color="C%d" % n, label="modo %d" % j[n])
    plt.plot(f[k2_id > 0], k2_id[k2_id > 0], "--", color="C%d" % n, lw=1)
plt.title("k^2 x Hz")
plt.xlabel("frequência (Hz)")
plt.ylabel("k^2 (1/m^2)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("parte2_k2xHz.png", dpi=150)

#valores aproximados e ideal
arg_apr = a_reg[:, None]*Om + b_reg[:, None]
k_apr   = np.where(arg_apr > 0, np.sqrt(np.abs(arg_apr)), np.nan)
arg_id  = Om/cw**2 - (np.pi*j[:, None]/h)**2
k_id    = np.where(arg_id > 0, np.sqrt(np.abs(arg_id)), np.nan)

#visualizacao da banda e as aproximaçoes
bandas = [(80, 120, "parte2_aproximacao_80_120.png"),
          (70, 130, "parte2__aproximacao_70_130.png")]

for fmin, fmax, nome in bandas:
    jan = (f >= fmin) & (f <= fmax)
    plt.figure(figsize=(10, 12))
    for n in range(J):
        plt.subplot(4, 2, 2*n + 1)
        plt.plot(f[jan], k[n, jan], label="pekeris")
        plt.plot(f[jan], k_apr[n, jan], "--", label="aproximado (c*, H*)")
        plt.plot(f[jan], k_id[n, jan], "k", lw=0.8, label="ideal")
        if fmin < fc[n] < fmax:
            plt.axvline(fc[n], color="gray", ls=":", label="fc pekeris")
        plt.title("Num onda modo %d" % j[n])
        plt.xlabel("frequência (Hz)")
        plt.ylabel("k (1/m)")
        plt.legend(fontsize=8)
        plt.grid(True)

        plt.subplot(4, 2, 2*n + 2)
        err = 100*np.abs(k_apr[n, jan] - k[n, jan])/k[n, jan]
        plt.plot(f[jan], err, color="C3")
        if fmin < fc[n] < fmax:
            plt.axvline(fc[n], color="gray", ls=":")
        plt.title("Erro modo %d" % j[n])
        plt.xlabel("frequência (Hz)")
        plt.ylabel("erro (%)")
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(nome, dpi=150)

#zoom no corte
f_zero = np.sqrt(-b_reg/a_reg)/(2*np.pi) #fc aproximação  

plt.figure(figsize=(10, 12))
for n in range(J):
    f_ini = min(fc[n], f_zero[n]) - 2
    f_fim = fc[n] + 12
    jan = (f >= f_ini) & (f <= f_fim)

    plt.subplot(4, 2, 2*n + 1)
    plt.plot(f[jan], k[n, jan], label="pekeris")
    plt.plot(f[jan], k_apr[n, jan], "--", label="aproximado (c*, H*)")
    plt.plot(f[jan], k_id[n, jan], "k", lw=0.8, label="ideal")
    plt.axvline(fc[n], color="gray", ls=":", label="fc pekeris")
    plt.axvline(f_zero[n], color="r", ls=":", label="fc aprox")
    plt.xlim(f_ini, f_fim)
    plt.title("Zoom modo %d" % j[n])
    plt.xlabel("frequência (Hz)")
    plt.ylabel("k (1/m)")
    plt.legend(fontsize=8)
    plt.grid(True)

    plt.subplot(4, 2, 2*n + 2)
    err = 100*np.abs(k_apr[n, jan] - k[n, jan])/k[n, jan]
    plt.plot(f[jan], err, color="C3")
    plt.axvline(fc[n], color="gray", ls=":")
    plt.axvline(f_zero[n], color="r", ls=":")
    plt.xlim(f_ini, f_fim)
    plt.title("Erro modo %d" % j[n])
    plt.xlabel("frequência (Hz)")
    plt.ylabel("erro (%)")
    plt.grid(True)
plt.tight_layout()
plt.savefig("parte2_zoom_cortes.png", dpi=150)

#salvando os resultados
tab = np.column_stack([f, k.T, k2.T])
cab = "f(Hz)  " + "  ".join("k%d(1/m)" % q for q in j) + "  " \
      + "  ".join("k2_%d(1/m^2)" % q for q in j)
np.savetxt("pekeris_k.txt", tab, header=cab, fmt="%.8e")

par = np.column_stack([j, a_reg, b_reg, cs_reg, Hs_reg])
np.savetxt("pekeris_parametros.txt", par,
           header="modo  a(s^2/m^2)  b(1/m^2)  c*(m/s)  H*(m)",
           fmt=["%d", "%.8e", "%.8e", "%.4f", "%.4f"])

plt.show()