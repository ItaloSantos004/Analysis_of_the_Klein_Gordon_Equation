import numpy as np
import matplotlib.pyplot as plt

#parametros
c  = 1500.0 #velocidade
H  = 50.0 #profundidade
J  = 4 #num modos
j  = np.arange(1, J+1) 
M  = np.pi*j/H #massa


fc = j*c/(2*H) #frequencia de corte
print("Frequências de corte (Hz):", fc)

#numero da onda
f = np.linspace(1, 150, 1500) #Hz
w = 2*np.pi*f #angular

plt.figure(figsize=(6, 4))
for n in range(J):
    k2 = w**2/c**2 - M[n]**2  
    k  = np.where(k2 > 0, np.sqrt(np.abs(k2)), np.nan) #so onde propaga
    plt.plot(f, k, label="modo %d" % j[n])
plt.plot(f, w/c, "k--", label="w/c")
plt.title("Num ondas")
plt.xlabel("frequência (Hz)")
plt.ylabel("k (1/m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("parte1_num_onda.png", dpi=150)

#forma dos modos
z   = np.linspace(0, H, 500)
psi = np.sqrt(2/H)*np.sin(np.outer(j, np.pi*z/H))

plt.figure(figsize=(5, 5))
for n in range(J):
    plt.plot(psi[n], z, label="modo %d" % j[n])
plt.gca().invert_yaxis()
plt.title("Modos")
plt.xlabel("amplitude")
plt.ylabel("z (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("parte1_modos.png", dpi=150)

plt.show()