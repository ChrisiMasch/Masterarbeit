# Schlanke Job-Version: nur die Funktionen, die für die Ergebnistabellen gebraucht werden.
# Keine Plots, keine Kontrollen, keine Lindblad-Rechnungen.  Start z. B. mit:  python -u job_torus.py
import time
import numpy as np
from scipy.linalg import schur
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ---------- Parameter (NUR HIER ändern) ----------
J = 1.0
bruch = 0.5            # JT/3 = bruch·π.   0.15 < Chern < 0.3333,  0.3333 < anomal < 0.6666,  0.6666 < Chern
A = 1.7                  # Modulationsstärke
dphi = -2*np.pi/3          # Phasenversatz der Bindungen (Vorzeichen = Reihenfolge = Drehsinn)
Nt = 600                  # Zeitschritte pro Periode (für die Zeitentwicklung)
jede = 10                 # Matrixelemente nur an jedem 'jede'-ten Zeitschritt auswerten (Nt/jede ≥ 2·Nm+1 = 41)
Nk = 12                    # k-Punkte pro Richtung -> 2·Nk² Zustände
wc_faktor = 0.95             # Abschneidefrequenz des Bades: wc = wc_faktor·ω
kT_bad = 0.02
fuellungen = [0.5]         # Teilchen pro Zustand (0.5 = halbe Füllung)

JT3 = np.pi*bruch
T = 3*JT3/J
omega = 2*np.pi/T

# ---------- Gitter ----------
a1 = np.array([0, 1.0])
a2 = np.array([-np.sqrt(3)/2, -0.5])
a3 = np.array([ np.sqrt(3)/2, -0.5])
b1 = a1 - a2
b2 = a1 - a3
G = 2*np.pi*np.linalg.inv(np.array([b1, b2])).T
G1, G2 = G


def g_bath(E, kappa, wc, beta): #=Ohmsches Bad
    E = np.asarray(E, dtype=float)
    g = np.full(E.shape, 2*np.pi*kappa/beta)                 # Grenzwert E -> 0
    nz = np.abs(E) > 1e-12
    with np.errstate(over='ignore'):                         # große negative E: g -> 0
        g[nz] = 2*np.pi*kappa*E[nz]*np.exp(-np.abs(E[nz])/wc) / (-np.expm1(-beta*E[nz]))
    return g


def schritt2(h, dt):
    """exp(-i H dt) für H = [[0, h], [h*, 0]], für alle k gleichzeitig."""
    r = np.abs(h)
    s = np.sin(r*dt)/np.where(r > 1e-14, r, 1)
    S = np.zeros(h.shape + (2, 2), complex)
    S[..., 0, 0] = S[..., 1, 1] = np.cos(r*dt)
    S[..., 0, 1] = -1j*s*h
    S[..., 1, 0] = -1j*s*np.conj(h)
    return S


def zustaende_zeit(T, A, dphi, Nk, Nt=300, statisch=False, jede=1):
    """Periodische Anteile u[n, i, j, Platz, Band] zur Zeit t_n und Quasienergien eps[i, j, Band].
       Zeitentwicklung mit Nt Schritten, gespeichert wird nur jeder 'jede'-te Zeitpunkt (t_n = n·jede·T/Nt)."""
    omega = 2*np.pi/T
    norm = 3*np.i0(A)
    phis = np.array([0.0, dphi, 2*dphi]) - np.pi/3
    ks = 2*np.pi*np.arange(Nk)/Nk
    KX, KY = np.meshgrid(ks, ks, indexing='ij')
    kc = (KX[..., None]*G1 + KY[..., None]*G2)/(2*np.pi)
    p_bind = [J*np.exp(1j*kc @ d) for d in (a1, a2, a3)]
    dt = T/Nt
    n_speicher = np.arange(0, Nt, jede)
    U_t = np.zeros((len(n_speicher),) + KX.shape + (2, 2), complex)
    Ut = np.broadcast_to(np.eye(2, dtype=complex), KX.shape + (2, 2)).copy()
    for n in range(Nt):
        if n % jede == 0:
            U_t[n//jede] = Ut
        fs = np.full(3, 1/3) if statisch else np.exp(A*np.cos(omega*(n + 0.5)*dt + phis))/norm
        Ut = schritt2(sum(fs[b]*p_bind[b] for b in range(3)), dt) @ Ut
    lam, phi0 = np.linalg.eig(Ut)
    eps = -np.angle(lam)/T
    r = np.argsort(eps, axis=-1)
    eps = np.take_along_axis(eps, r, axis=-1)
    phi0 = np.take_along_axis(phi0, r[..., None, :], axis=-1)
    phi0 = phi0/np.linalg.norm(phi0, axis=-2, keepdims=True)
    ts = dt*n_speicher
    u = (U_t @ phi0[None]) * np.exp(1j*eps[None]*ts[:, None, None, None])[..., None, :]
    return ts, u, eps


def torus(M):
    """Torus aus M×M Zellen. Gibt Anzahl Plätze, Index-Funktion, Positionen, Partner je Bindungsrichtung."""
    K = 2*M*M
    idx = lambda i, j, z: (i % M) + (j % M)*M + z*M*M
    pos = np.zeros((K, 2))
    for i in range(M):
        for j in range(M):
            pos[idx(i, j, 0)] = i*b1 + j*b2
            pos[idx(i, j, 1)] = i*b1 + j*b2 + a1
    bindungen = [(0, 0), (-1, 0), (0, -1)]          # a1, a2, a3: A(i,j) -> B(i+di, j+dj), periodisch
    partner = np.zeros((3, K), dtype=int)
    for s, (di, dj) in enumerate(bindungen):
        for i in range(M):
            for j in range(M):
                a, b = idx(i, j, 0), idx(i + di, j + dj, 1)
                partner[s, a] = b
                partner[s, b] = a
    return K, idx, pos, partner


def P_von_t(T, A, dphi, M=10, Nt=300, jede=1):
    """Mikrobewegung P(t_n) = U(t_n) e^{+i H_F t_n} für t_n = n·jede·T/Nt (nur jeder 'jede'-te Schritt).
       Zweig von H_F: Quasienergien in (−π/T, π/T]  (wie überall im Code: 'unten' = ε < 0)."""
    omega = 2*np.pi/T
    norm = 3*np.i0(A)
    phis = np.array([0.0, dphi, 2*dphi]) - np.pi/3
    K, idx, pos, partner = torus(M)

    def bindung(s, c, psi):                          # exp(−i c J H_s), exakt auf jedem Paar
        return np.cos(c*J)*psi - 1j*np.sin(c*J)*psi[partner[s]]

    dt = T/Nt
    n_speicher = np.arange(0, Nt, jede)
    Us = np.zeros((len(n_speicher), K, K), complex)
    U = np.eye(K, dtype=complex)
    for n in range(Nt):
        if n % jede == 0:
            Us[n//jede] = U                          # U(t_n)
        c = np.exp(A*np.cos(omega*(n + 0.5)*dt + phis))/norm*dt
        U = bindung(0, c[0]/2, U); U = bindung(1, c[1]/2, U); U = bindung(2, c[2], U)
        U = bindung(1, c[1]/2, U); U = bindung(0, c[0]/2, U)
    D, Z = schur(U, output='complex')                # U(T) = Z D Z†
    eps = -np.angle(np.diag(D))/T                    # Eigenwerte von H_F in (−π/T, π/T]
    ts = dt*n_speicher
    P = (Us @ Z[None]*np.exp(1j*np.outer(ts, eps))[:, None, :]) @ Z.conj().T[None]   # U(t) Z e^{iεt} Z†
    # Kontrolle: P(T) = U(T) e^{iH_F T} muss die Eins sein
    fehler = np.abs(U @ Z @ np.diag(np.exp(1j*eps*T)) @ Z.conj().T - np.eye(K)).max()
    return ts, P, pos, idx, M, fehler


def kopplungs_profil(T, A, dphi, M=10, Nt=300, r_max=4.6, jede=1):
    """ψ_i(t) = P(t)|i> für je einen A- und einen B-Startplatz, auf allen Plätzen bis Abstand r_max.
       Wegen Translationsinvarianz reicht das: jeder andere Platz hat dasselbe Profil, nur verschoben."""
    ts, P, pos, idx, M, fehler = P_von_t(T, A, dphi, M, Nt, jede)
    print(f"  Kontrolle |P(T) − 1| = {fehler:.1e}", flush=True)
    L1, L2 = M*b1, M*b2
    profile = []
    for z in (0, 1):                                 # z = 0: A-Platz, z = 1: B-Platz
        start = idx(M//2, M//2, z)
        tau_z = pos[start] - pos[idx(M//2, M//2, 0)] # Lage in der Zelle: 0 (A) oder a1 (B)
        disp = pos - pos[start]
        kand = np.stack([disp + u*L1 + v*L2 for u in (-1, 0, 1) for v in (-1, 0, 1)])
        disp = kand[np.argmin(np.linalg.norm(kand, axis=2), axis=0), np.arange(len(pos))]  # Minimalbild
        abstand = np.linalg.norm(disp, axis=1)
        sel = abstand <= r_max
        s_j = (np.arange(len(pos)) >= M*M).astype(int)            # Untergitter jedes Platzes
        profile.append(dict(r=(tau_z + disp)[sel],                # Position relativ zum Zellursprung von i
                            s=s_j[sel], abstand=abstand[sel],
                            psi=P[:, sel, start]))                # ψ_j(t), Form (Nt, n_j)
    return profile


BAUSTEINE = {"Dichte": 0.0, "NN": 1.0, "NNN": np.sqrt(3), "quer": 2.0}


def o_matrix(prof, variante):
    """o_jl(t) = ψ_j(t) ψ*_l(t) bzw. der gewählte Teil davon. Form (Nt, n, n).  (gleiche Version wie beim Zylinder)
       variante:
         "voll"        alles (innerhalb r_max)
         "r<=2"        nur Plätze im eigenen Sechseck (Abstand ≤ 2 vom Startplatz)
         "Kohärenz"    alles außer der Diagonale
         Kombination mit "+" aus den Bausteinen "Dichte" (j = l), "NN" (Abstand 1), "NNN" (√3), "quer" (2),
           jeweils optional mit Endung "_reell" (nur Re o) oder "_strom" (nur i·Im o),
           z. B. "NN", "Dichte+NN+quer", "NN_strom+quer"."""
    psi, ab, r = prof["psi"], prof["abstand"], prof["r"]
    o = psi[:, :, None]*np.conj(psi[:, None, :])
    n = len(ab)
    if variante == "voll":
        return o
    if variante == "r<=2":
        m = ab <= 2 + 1e-6
        return o*(m[:, None] & m[None, :])[None]
    if variante == "Kohärenz":
        return o*(1 - np.eye(n))[None]
    dist = np.linalg.norm(r[:, None, :] - r[None, :, :], axis=2)
    ergebnis = np.zeros_like(o)
    for teil in variante.split("+"):
        teil = teil.strip()
        name, _, art = teil.partition("_")
        if name not in BAUSTEINE or art not in ("", "reell", "strom"):
            raise ValueError(f"unbekannte Variante '{variante}' (Teil '{teil}'). Erlaubt: 'voll', 'r<=2', 'Kohärenz' "
                             f"oder Kombinationen aus {list(BAUSTEINE)} mit '+', optional mit '_reell'/'_strom'.")
        m = np.isclose(dist, BAUSTEINE[name])[None]
        teil_o = o if art == "" else (o.real if art == "reell" else 1j*o.imag)
        ergebnis = ergebnis + teil_o*m
    return ergebnis


def bad_mitbewegt(T, A, dphi, variante="ideal_exakt", eta=0.1, kappa=1.0, wc=None, kT=0.02, Nk=12, Nt=300,
                  Nm=20, M_torus=10, r_max=4.6, profile=None, mit_R=False, jede=1):
    """Wie bad_dichte, aber das Bad koppelt an O_i(t) = P(t) n_i P†(t) (bzw. eine Variante davon).
       Gibt zurück: Besetzung p (Nk, Nk, 2) [unten, oben], eps (Nk, Nk, 2), profile (zum Wiederverwenden)."""
    beta = 1/kT
    omega = 2*np.pi/T
    if wc is None:
        wc = wc_faktor*omega                 # wc_faktor von ganz oben
    ts, u, eps = zustaende_zeit(T, A, dphi, Nk, Nt, jede=jede)   # u(k,t) = P(t) φ(k), nur jeder 'jede'-te Zeitpunkt
    Nts = len(ts)
    if Nts < 2*Nm + 1:
        raise ValueError(f"nur {Nts} Zeitpunkte (Nt/jede), für Nm = {Nm} braucht es mindestens {2*Nm + 1}")

    #ortsraum = variante in ("voll", "r<=2", "Dichte", "Kohärenz")
    ortsraum = variante not in ("n_i", "ideal_exakt")                 # neu
    if variante == "ideal_exakt":
        # Matrixelement mit P†(t)(P n P†)P(t) = n:  statt u(k,t) überall u(k,0) = φ(k)  ->  nur m = 0
        u = np.broadcast_to(u[:1], u.shape).copy()
    if ortsraum:
        if profile is None:
            profile = kopplungs_profil(T, A, dphi, M=M_torus, Nt=Nt, r_max=r_max, jede=jede)
        if profile[0]["psi"].shape[0] != Nts:
            raise ValueError("Profil und Zustände haben verschieden viele Zeitpunkte (gleiches Nt und jede nehmen)")
        os_ = [o_matrix(p, variante) for p in profile]
        ks = 2*np.pi*np.arange(Nk)/Nk
        KX, KY = np.meshgrid(ks, ks, indexing='ij')
        kc = (KX[..., None]*G1 + KY[..., None]*G2)/(2*np.pi)
        tau = [np.zeros(2), a1]

    h = Nk//2
    q_liste = [(n1, n2) for n1 in range(-h, h+1) for n2 in range(-h, h+1) if (n1, n2) != (0, 0)]
    D = 2*Nk*Nk
    R = np.zeros((D, D))                                      # R[ziel, start] = Rate start -> ziel
    ms = np.arange(-Nm, Nm+1)
    i_idx, j_idx = np.meshgrid(np.arange(Nk), np.arange(Nk), indexing='ij')
    for (n1, n2) in q_liste:
        iz, jz = (i_idx + n1) % Nk, (j_idx + n2) % Nk
        w1, w2 = (i_idx + n1) // Nk, (j_idx + n2) // Nk
        if not ortsraum:
            # ---------- Matrixelement wie in bad_dichte: Σ_s u*_s(k+q) u_s(k) ----------
            phaseB = np.exp(1j*(w1[..., None]*G1 + w2[..., None]*G2) @ a1)
            uz = u[:, iz, jz]
            Mel = (np.conj(uz[..., 0, :])[..., :, None]*u[..., 0, :][..., None, :]
                   + phaseB[None, ..., None, None]*np.conj(uz[..., 1, :])[..., :, None]*u[..., 1, :][..., None, :])
        else:
            # ---------- Matrixelement mit Profil ----------
            # <k+q,α|V_q(t)|k,β> = Σ_{s_i} e^{iq·τ_{s_i}} Σ_{j,l} o_jl(t)
            #                      · e^{-i(k+q)·r_j} u*_{s_j α}(k+q,t) · e^{ik·r_l} u_{s_l β}(k,t)
            qv = (n1*G1 + n2*G2)/Nk
            Gw = w1[..., None]*G1 + w2[..., None]*G2          # k+q = (k+q zurückgefaltet) + Gw
            kq = kc + qv                                      # k+q, nicht zurückgefaltet
            uq = u[:, iz, jz].copy()                          # u(k+q) = e^{-iGw·τ_s} u(zurückgefaltet)
            uq[..., 1, :] *= np.exp(-1j*(Gw @ a1))[None, ..., None]
            Mel = 0
            for s_i in (0, 1):
                pr, o = profile[s_i], os_[s_i]
                Aj = np.exp(1j*kq @ pr["r"].T)[None, ..., None]*uq[:, :, :, pr["s"], :]   # (Nt,Nk,Nk,n,2)
                Bl = np.exp(1j*kc @ pr["r"].T)[None, ..., None]*u[:, :, :, pr["s"], :]
                oB = np.einsum('tjl,tably->tabjy', o, Bl, optimize=True)                  # Σ_l o_jl B_l
                Mel = Mel + np.exp(1j*qv @ tau[s_i])*np.einsum('tabjx,tabjy->tabxy', np.conj(Aj), oB,
                                                                optimize=True)
        # ---------- Fourier-Kanäle, Raten (wie bad_dichte) ----------
        X2 = np.abs(np.fft.ifft(Mel, axis=0)[ms % Nts])**2
        E = eps[None, :, :, None, :] - eps[iz, jz][None, :, :, :, None] + ms[:, None, None, None, None]*omega
        rate = eta**2*np.sum(X2*g_bath(E, kappa, wc, beta), axis=0)        # hier wirklich wc, nicht global
        start = ((i_idx*Nk + j_idx)*2)[..., None, None] + np.arange(2)[None, None, None, :]
        ziel = ((iz*Nk + jz)*2)[..., None, None] + np.arange(2)[None, None, :, None]
        np.add.at(R, (np.broadcast_to(ziel, rate.shape).ravel(), np.broadcast_to(start, rate.shape).ravel()),
                  rate.ravel())
    np.fill_diagonal(R, 0)
    L = R - np.diag(R.sum(axis=0))
    w, v = np.linalg.eig(L)
    p = np.real(v[:, np.argmin(np.abs(w))])
    erg = ((p/p.sum()).reshape(Nk, Nk, 2), eps, profile)
    return erg + (R,) if mit_R else erg


def bad_prof(T, A, dphi, form="bindung", art="real", fA=None, fB=None, f_bind=None,
             eta=0.1, kappa=1.0, wc=None, kT=0.02, Nk=12, Nt=300, Nm=20, statisch=False, mit_R=False, jede=1):
    """Ratengleichung mit Badkopplung S_q(t).
       form="dichte":  S = Σ_i e^{iq·r_i} f_{A/B}(t) n_i
       form="bindung": S = Σ_s f_s(t) Σ_Bindungen e^{iq·r_Mitte} K_s
           art="real":  K = a†_B a_A + a†_A a_B          (α = 0)
           art="strom": K = i(a†_B a_A − a†_A a_B)       (α = 90°)
           art=Zahl α:  K = cos α (reell) + sin α (Strom)"""
    beta = 1/kT
    omega = 2*np.pi/T
    if wc is None:
        wc = wc_faktor*omega                 # wc_faktor von ganz oben

    # ---- Schritt 1: Floquet-Zustände u(k,t) und Quasienergien ε(k) ----
    #      Hier entstehen die 90° vom Tunneln (in u), automatisch aus der Zeitentwicklung
    ts, u, eps = zustaende_zeit(T, A, dphi, Nk, Nt, statisch, jede)   # nur jeder 'jede'-te Zeitpunkt
    Nts = len(ts)
    if Nts < 2*Nm + 1:
        raise ValueError(f"nur {Nts} Zeitpunkte (Nt/jede), für Nm = {Nm} braucht es mindestens {2*Nm + 1}")

    # ---- Schritt 2: Zeitprofil der Kopplung ----
    if form == "dichte":
        gA = np.ones(Nts) if fA is None else np.asarray(fA(ts), float)*np.ones(Nts)
        gB = np.ones(Nts) if fB is None else np.asarray(fB(ts), float)*np.ones(Nts)
    else:
        if f_bind is None:                                   # Standard: Pulsprofil f_s(t) = J_s(t)/J
            phis = np.array([0.0, dphi, 2*dphi]) - np.pi/3
            fs = np.exp(A*np.cos(omega*ts[:, None] + phis[None]))/(3*np.i0(A))
        else:
            fs = np.asarray(f_bind(ts), float)
        ks = 2*np.pi*np.arange(Nk)/Nk
        KX, KY = np.meshgrid(ks, ks, indexing='ij')
        kc = (KX[..., None]*G1 + KY[..., None]*G2)/(2*np.pi)
        avec = [a1, a2, a3]

    h = Nk//2
    q_liste = [(n1, n2) for n1 in range(-h, h+1) for n2 in range(-h, h+1) if (n1, n2) != (0, 0)]
    D = 2*Nk*Nk
    R = np.zeros((D, D))                                     # R[ziel, start] = Rate
    ms = np.arange(-Nm, Nm+1)
    i_idx, j_idx = np.meshgrid(np.arange(Nk), np.arange(Nk), indexing='ij')

    for (n1, n2) in q_liste:                                 # jede Badmode q
        iz, jz = (i_idx + n1) % Nk, (j_idx + n2) % Nk
        w1, w2 = (i_idx + n1) // Nk, (j_idx + n2) // Nk

        # ---- Schritt 3: Matrixelement Mel(t) = ⟨u_f(k+q,t)| S_q(t) |u_i(k,t)⟩ ----
        if form == "dichte":
            phaseB = np.exp(1j*(w1[..., None]*G1 + w2[..., None]*G2) @ a1)
            uz = u[:, iz, jz]
            Mel = (gA[:, None, None, None, None]*np.conj(uz[..., 0, :])[..., :, None]*u[..., 0, :][..., None, :]
                   + gB[:, None, None, None, None]*phaseB[None, ..., None, None]
                   * np.conj(uz[..., 1, :])[..., :, None]*u[..., 1, :][..., None, :])
        else:
            qv = (n1*G1 + n2*G2)/Nk
            Gw = w1[..., None]*G1 + w2[..., None]*G2
            kq = kc + qv
            uq = u[:, iz, jz].copy()
            uq[..., 1, :] *= np.exp(-1j*(Gw @ a1))[None, ..., None]
            Mel = 0
            for s in range(3):                               # drei Bindungsrichtungen
                ph = np.exp(1j*qv @ avec[s]/2)               # Badwelle in der Bindungsmitte
                BA = (np.exp(-1j*kq @ avec[s])*ph)[None, ..., None, None] \
                     * np.conj(uq[..., 1, :])[..., :, None]*u[..., 0, :][..., None, :]   # a†_B a_A
                AB = (np.exp(1j*kc @ avec[s])*ph)[None, ..., None, None] \
                     * np.conj(uq[..., 0, :])[..., :, None]*u[..., 1, :][..., None, :]   # a†_A a_B
                # ======== HIER WIRD α GEWÄHLT ========
                if art == "real":
                    K = BA + AB                                        # α = 0
                elif art == "strom":
                    K = 1j*(BA - AB)                                   # α = 90°  -> Stromkopplung
                else:
                    K = np.cos(art)*(BA + AB) + np.sin(art)*1j*(BA - AB)   # beliebiges α
                # =====================================
                Mel = Mel + fs[:, s][:, None, None, None, None]*K   # mal Zeitprofil f_s(t)

        # ---- Schritt 4: Seitenbänder X^(m) und Raten  R = Σ_m |X^(m)|² g(E) ----
        X2 = np.abs(np.fft.ifft(Mel, axis=0)[ms % Nts])**2                           # |X^(m)|²  (System, enthält α)
        E = eps[None, :, :, None, :] - eps[iz, jz][None, :, :, :, None] + ms[:, None, None, None, None]*omega
        rate = eta**2*np.sum(X2*g_bath(E, kappa, wc, beta), axis=0)                  # mal g(E)  (nur Bad)
        start = ((i_idx*Nk + j_idx)*2)[..., None, None] + np.arange(2)[None, None, None, :]
        ziel = ((iz*Nk + jz)*2)[..., None, None] + np.arange(2)[None, None, :, None]
        np.add.at(R, (np.broadcast_to(ziel, rate.shape).ravel(), np.broadcast_to(start, rate.shape).ravel()),
                  rate.ravel())

    # ---- Schritt 5: stationäre Besetzung der Pauli-Gleichung ----
    np.fill_diagonal(R, 0)
    L = R - np.diag(R.sum(axis=0))
    w, v = np.linalg.eig(L)
    p = np.real(v[:, np.argmin(np.abs(w))])
    erg = ((p/p.sum()).reshape(Nk, Nk, 2), eps)          # p[..., 0] = unten, p[..., 1] = oben
    return erg + (R,) if mit_R else erg


def fermi_stationaer(R, N, n0=None, tol=1e-12, max_iter=200):
    """Stationäre Besetzung n (Länge D) der Ratengleichung mit Pauli-Blockade, Σ n = N.
       R: Ratenmatrix R[ziel, start] (Form (D, D)) aus einer Bad-Funktion mit mit_R=True.
       Vorgehen: erst steife Zeitentwicklung in die Nähe des stationären Zustands, dann Newton zum Polieren."""
    Rt = np.array(R, float)
    np.fill_diagonal(Rt, 0)
    D = Rt.shape[0]
    if not 0 < N < D:
        raise ValueError(f"Teilchenzahl N = {N} muss zwischen 0 und D = {D} liegen")

    def F(n):                                       # dn/dt
        return (1 - n)*(Rt @ n) - n*(Rt.T @ (1 - n))

    def Jac(n):                                     # ∂F_a/∂n_c
        Jm = (1 - n)[:, None]*Rt + n[:, None]*Rt.T
        Jm[np.diag_indices(D)] -= Rt @ n + Rt.T @ (1 - n)
        return Jm

    n = np.full(D, N/D) if n0 is None else np.array(n0, float)
    # 1) Zeitentwicklung (die Teilchenzahl bleibt dabei automatisch erhalten)
    t_end = 200.0/max(Rt.sum(axis=0).mean(), 1e-300)
    sol = solve_ivp(lambda t, x: F(x), (0, t_end), n, method='BDF', jac=lambda t, x: Jac(x),
                    rtol=1e-8, atol=1e-12)
    n = np.clip(sol.y[:, -1], 0, 1)
    # 2) Newton mit der Nebenbedingung Σ n = N (eine Gleichung wird durch sie ersetzt)
    for _ in range(max_iter):
        f = F(n); Jm = Jac(n)
        f[-1] = n.sum() - N; Jm[-1] = 1.0
        dn = np.linalg.solve(Jm, -f)
        schritt = 1.0
        while np.any(n + schritt*dn < 0) or np.any(n + schritt*dn > 1):
            schritt /= 2                            # in [0, 1] bleiben
        n = n + schritt*dn
        if np.abs(dn).max() < tol:
            break
    rest = np.abs(F(n)).max()/max(np.abs(Rt).max(), 1e-300)
    if rest > 1e-8:
        print(f"  Warnung: fermi_stationaer nicht ganz konvergiert (|dn/dt|/R_max = {rest:.1e})")
    return n


def auswertung_torus(p):
    """1 Teilchen: p (Nk, Nk, 2) -> Anteil im unteren / oberen Band."""
    return dict(p_unten=p[..., 0].sum(), p_oben=p[..., 1].sum())


def auswertung_fermi_torus(n):
    """Viele Fermionen: n (Nk, Nk, 2) -> Füllung der beiden Bänder (1 = voll, 0 = leer) und Teilchenzahlen."""
    return dict(fuellung_unten=n[..., 0].mean(), fuellung_oben=n[..., 1].mean(),
                N_unten=n[..., 0].sum(), N_oben=n[..., 1].sum())


# =====================================================================================================
# ---------- Torus (reiner Bulk): alles rechnen und in EINE .npz-Datei speichern ----------
# =====================================================================================================
# ---------- Parameter ----------
A_wert = A                         # Parameter von ganz oben
T_ = T
omega_ = 2*np.pi/T_
Nk_ = Nk                           # von ganz oben
Nt_ = Nt                           # von ganz oben
jede_ = jede                       # von ganz oben
speichere_R = False                # True: alle Ratenmatrizen mitspeichern
datei = f"bad_torus_A{A_wert:g}_JT3_{JT3/np.pi:.2f}pi_kT{kT_bad:g}_wc{wc_faktor:g}w_Nk{Nk_}.npz"

# ---------- Quasienergien einmal rechnen (zum Speichern) ----------
ts, _, eps = zustaende_zeit(T_, A_wert, dphi, Nk_, Nt_, jede=jede_)
fA_ = lambda t: 1 + 0.8*np.cos(omega_*t)
fB_ = lambda t: 1 - 0.8*np.cos(omega_*t)


# ---------- Fälle: (Schlüssel, Name, Funktion(prof) -> (p, R, prof)) ----------
def prof_fall(**kw):
    def rechne(prof):
        p, _, R = bad_prof(T_, A_wert, dphi, kT=kT_bad, Nk=Nk_, Nt=Nt_, jede=jede_, mit_R=True, **kw)
        return p, R, prof
    return rechne


def mitbewegt_fall(var):
    def rechne(prof):
        p, _, prof_neu, R = bad_mitbewegt(T_, A_wert, dphi, variante=var, kT=kT_bad, Nk=Nk_, Nt=Nt_, jede=jede_,
                                          profile=prof, mit_R=True)
        return p, R, (prof if prof_neu is None else prof_neu)   # "ideal_exakt" rechnet kein Profil
    return rechne


varianten = ["ideal_exakt", "voll", "r<=2",
             "Dichte", "NN", "NNN", "quer",
             "NN+NNN", "NN+quer", "NNN+quer",
             "Dichte+NN", "Dichte+NNN", "Dichte+quer",
             "Dichte+NN+NNN", "Dichte+NN+quer", "Dichte+NNN+quer"]

faelle = [
    ("dichte_ruhend",    "Dichte, ruhend (f_A = f_B = 1)",             prof_fall(form="dichte")),
    ("dichte_moduliert", "Form 1: f_A, f_B = 1 ± 0.8 cos(ωt) -Dichte", prof_fall(form="dichte", fA=fA_, fB=fB_)),
    ("bindung_reell",    "Form 2: Bindung reell, f_s = J_s(t)/J -NN",  prof_fall(form="bindung", art="real")),
    ("bindung_strom",    "Form 2: Bindung Strom, f_s = J_s(t)/J -NN",  prof_fall(form="bindung", art="strom")),
] + [(f"mitbewegt_{v}", f"mitbewegt {v}", mitbewegt_fall(v)) for v in varianten]

# ---------- Ergebnis-Arrays (NaN = nicht gerechnet / Fehler) ----------
nF, nN = len(faelle), len(fuellungen)
D_zust = eps.size                                        # = 2·Nk²
spalten_1T = ["p_unten", "p_oben"]
spalten_FD = ["fuellung_unten", "fuellung_oben", "N_unten", "N_oben"]

p1      = np.full((nF,) + eps.shape, np.nan)             # 1 Teilchen: Besetzung p[k1, k2, Band]
p1_tab  = np.full((nF, len(spalten_1T)), np.nan)         # 1 Teilchen: Auswertung
nf      = np.full((nF, nN) + eps.shape, np.nan)          # Fermionen: Besetzung n[k1, k2, Band]
nf_tab  = np.full((nF, nN, len(spalten_FD)), np.nan)     # Fermionen: Auswertung
zeit    = np.full(nF, np.nan)                            # Rechenzeit in s
fehler  = np.full(nF, "", dtype=object)                  # Fehlermeldung, falls ein Fall abbricht
R_alle  = np.full((nF, D_zust, D_zust), np.nan) if speichere_R else None


def speichern():
    inhalt = dict(
        # Ergebnisse
        p1=p1, p1_tab=p1_tab, nf=nf, nf_tab=nf_tab, rechenzeit=zeit,
        fehler=np.array(fehler, dtype=str),
        # Beschriftung der Achsen
        fall_schluessel=np.array([f[0] for f in faelle]), fall_namen=np.array([f[1] for f in faelle]),
        fuellungen=np.array(fuellungen), spalten_1T=np.array(spalten_1T), spalten_FD=np.array(spalten_FD),
        # Quasienergien
        eps=eps, ts=ts,
        # Parameter
        JT3=JT3, A=A_wert, kT=kT_bad, T=T_, omega=omega_, dphi=dphi, J=J, Nk=Nk_, Nt=Nt_, jede=jede_,
        eta=0.1, kappa=1.0, wc=wc_faktor*omega_, wc_faktor=wc_faktor, Nm=20, r_max=4.6, M_torus=10,
        fA_B_amplitude=0.8,
    )
    if speichere_R:
        inhalt["R"] = R_alle
    np.savez(datei, **inhalt)


# ---------- Rechnen ----------
print(f"\nTorus: JT/3 = {JT3/np.pi:.2f}π, A = {A_wert}, kT = {kT_bad}, wc = {wc_faktor:g}ω, Nk = {Nk_}, Nt = {Nt_}, jede = {jede_}")
print(f"  {'':42s}  {'p_unten':>8s}  {'p_oben':>8s}  |  "
      + "  ".join(f"FD{fu:g}: unten/oben" for fu in fuellungen))
prof = None                        # Profil wird beim ersten Ortsraum-Fall berechnet, danach wiederverwendet
for jf, (schluessel, name, rechne) in enumerate(faelle):
    t0 = time.time()
    try:
        p, R, prof = rechne(prof)
        # 1 Teilchen
        a = auswertung_torus(p)
        p1[jf] = p
        p1_tab[jf] = [a[s] for s in spalten_1T]
        # viele Fermionen
        texte = []
        for jn, fu in enumerate(fuellungen):
            n = fermi_stationaer(R, fu*D_zust).reshape(eps.shape)
            b = auswertung_fermi_torus(n)
            nf[jf, jn] = n
            nf_tab[jf, jn] = [b[s] for s in spalten_FD]
            texte.append(f"{b['fuellung_unten']:.3f}/{b['fuellung_oben']:.3f}")
        if speichere_R:
            R_alle[jf] = R
    except Exception as e:
        fehler[jf] = repr(e)
        print(f"  {name:42s}  FEHLER: {e!r}", flush=True)
        continue
    finally:
        zeit[jf] = time.time() - t0
        speichern()                # nach jedem Fall sichern
    print(f"  {name:42s}  {a['p_unten']:8.3f}  {a['p_oben']:8.3f}  |  " + "  ".join(texte)
          + f"   ({zeit[jf]:.0f} s)", flush=True)
print(f"  -> gespeichert in {datei}")

#%%
import numpy as np
datei = "bad_torus_A3_JT3_0.50pi_kT0.02_wc0.95w_Nk12.npz"

erg = np.load(datei)
print(f"\nTorus: A = {erg['A']:g}, JT/3 = {erg['JT3']/np.pi:.2f}π, kT = {erg['kT']:g}, wc = {erg['wc_faktor']:g}ω, "
      f"Nk = {erg['Nk']}:  {erg['eps'].size} Zustände, Füllung {erg['fuellungen'][0]:g} bei vielen Fermionen")
print(f"{'':42s}  {'Fermionen: Füllung unten':>24s}  {'1 Teilchen: p_unten':>19s}")
for jf, name in enumerate(erg["fall_namen"]):
    print(f"{name:42s}  {erg['nf_tab'][jf, 0, 0]:24.3f}  {erg['p1_tab'][jf, 0]:19.3f}")
# %%
